#!/usr/bin/env python3
"""
Step 2: LoRA SFT for Idiolect-ASR (Qwen3-ASR-0.6B default, --model supports 1.7B too).

Freezes `audio_tower`, precomputes audio feature tensors once, and trains LoRA on the
Qwen3 LLM decoder with exact ChatML + `system_prompt` (`mode=clean|structured | vocab=...`).

Usage:
  ./experiments/qwen3-asr-refine/.venv/bin/python training/idiolect-asr/2_train_sft.py --scale v0.1
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import librosa
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import soundfile as sf
from mlx.utils import tree_flatten, tree_map
from mlx_audio.stt import load as load_stt
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import linear_to_lora_layers

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import DEFAULT_MODEL_ID, LORA_CONFIG_DEFAULT

DATA_DIR = SCRIPT_DIR / "data"
CKPT_DIR = SCRIPT_DIR / "checkpoints"


def augment_waveform(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Realistic mic robustness augmentation: speed perturbation + ambient noise + slight consonant muffling."""
    out = audio.astype(np.float32, copy=True)

    # 1. Speed perturbation (0.88x ~ 1.18x) simulates rushed/slow talkers & vocal tract shift
    if rng.random() < 0.70:
        speed = float(rng.uniform(0.88, 1.18))
        n_out = max(160, int(len(out) / speed))
        out = np.interp(np.linspace(0, len(out) - 1, n_out), np.arange(len(out)), out).astype(np.float32)

    # 2. Slight muffled low-pass filter (~25%) simulates slurred/imprecise consonants or off-axis mic
    if rng.random() < 0.25:
        k = np.array([0.2, 0.3, 0.3, 0.2], dtype=np.float32)
        out = np.convolve(out, k, mode="same").astype(np.float32)

    # 3. Ambient room/fan noise + subtle broadband hiss (SNR 14 ~ 28 dB)
    if rng.random() < 0.75:
        snr_db = float(rng.uniform(14.0, 28.0))
        white = rng.standard_normal(len(out)).astype(np.float32)
        pink = np.convolve(white, np.array([0.5, 0.3, 0.15, 0.05], dtype=np.float32), mode="same")
        sig_rms = float(np.sqrt(np.mean(out ** 2) + 1e-9))
        noise_rms = float(np.sqrt(np.mean(pink ** 2) + 1e-9))
        out = out + pink * ((sig_rms / (10.0 ** (snr_db / 20.0))) / noise_rms)

    # 4. Random mic gain (0.5x ~ 1.2x)
    gain = float(rng.uniform(0.50, 1.20))
    return np.clip(out * gain, -0.98, 0.98).astype(np.float32)


def encode_sample(model, item: dict, eos_id: int, aug_rng: np.random.Generator | None = None) -> dict:
    audio, sr = sf.read(item["audio_path"], dtype="float32")
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    if aug_rng is not None and aug_rng.random() < 0.50:
        audio = augment_waveform(audio, aug_rng)

    input_features, feature_attention_mask, num_audio_tokens = model._preprocess_audio(audio)
    audio_features = model.get_audio_features(input_features, feature_attention_mask)
    mx.eval(audio_features)

    sys_prompt = item.get("system_prompt") or None
    prompt_ids_mx = model._build_prompt(int(num_audio_tokens), language=item["language"], system_prompt=sys_prompt)
    prompt_ids = [int(x) for x in np.array(prompt_ids_mx).flatten().tolist()]
    target_ids = model._tokenizer.encode(item["clean_text"], add_special_tokens=False) + [eos_id]

    full_ids = prompt_ids + target_ids
    audio_token_id = model.config.audio_token_id
    audio_positions = [i for i, tid in enumerate(full_ids) if tid == audio_token_id]

    return {
        "id": item["id"],
        "full_ids": mx.array([full_ids], dtype=mx.int32),
        "audio_features": audio_features,
        "audio_positions": audio_positions,
        "prompt_len": len(prompt_ids),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="v0.1")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5.0e-5)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true", help="Apply speed/noise/muffle augmentation to 50% of train audio")
    parser.add_argument("--warm-start-scale", default="", help="Optional prior scale (e.g. v0.6) to fuse into base weights before attaching new LoRA")
    args = parser.parse_args()

    manifest_path = DATA_DIR / f"manifest_{args.scale}.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run 1_build_dataset.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[SFT] Loading {args.model}...")
    t0 = time.perf_counter()
    model = load_stt(args.model)
    print(f"[SFT] Loaded in {time.perf_counter() - t0:.1f}s")

    im_end_id = model._tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end_id) if im_end_id is not None else sorted(model._eos_token_ids())[0]

    print(f"[SFT] Precomputing frozen audio_tower features for {len(manifest['train'])} train + {len(manifest['eval'])} eval (augment={args.augment})...")
    t_pre = time.perf_counter()
    aug_rng = np.random.default_rng(args.seed) if args.augment else None
    train_cached = []
    for i, item in enumerate(manifest["train"], 1):
        train_cached.append(encode_sample(model, item, eos_id, aug_rng=aug_rng))
        if i % 250 == 0:
            print(f"      precomputed {i}/{len(manifest['train'])} ({time.perf_counter() - t_pre:.1f}s)")
    eval_cached = [encode_sample(model, item, eos_id, aug_rng=None) for item in manifest["eval"]]
    print(f"[SFT] Precompute complete in {time.perf_counter() - t_pre:.1f}s")

    # Optional Warm-Start: fuse a previous SFT LoRA (e.g. v0.6) into base weights before new LoRA
    if args.warm_start_scale:
        ws_meta_path = CKPT_DIR / f"sft_meta_{args.warm_start_scale}.json"
        ws_meta = json.loads(ws_meta_path.read_text(encoding="utf-8"))
        ws_cfg = dict(ws_meta["lora_config"])
        ws_cfg["dropout"] = 0.0
        linear_to_lora_layers(model.model, num_layers=len(model.model.layers), config=ws_cfg)
        model.model.load_weights(ws_meta["adapter_path"], strict=False)
        mx.eval(model.parameters())
        fused = 0
        for name, module in model.model.named_modules():
            if isinstance(module, LoRALinear):
                parts = name.split(".")
                parent = model.model
                for p in parts[:-1]:
                    parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
                setattr(parent, parts[-1], module.fuse())
                fused += 1
        mx.eval(model.parameters())
        print(f"[SFT] Warm-started from '{args.warm_start_scale}': fused {fused} LoRA layers into base decoder.")

    # Freeze entire model, attach LoRA ONLY to Qwen3 LLM decoder
    model.freeze()
    lora_cfg = dict(LORA_CONFIG_DEFAULT)
    lora_cfg["rank"] = args.rank
    linear_to_lora_layers(model.model, num_layers=len(model.model.layers), config=lora_cfg)

    n_train = sum(p.size for _, p in tree_flatten(model.model.trainable_parameters()))
    n_total = sum(p.size for _, p in tree_flatten(model.parameters()))
    print(f"[SFT] Trainable LoRA params: {n_train:,} / {n_total:,} ({100.0 * n_train / n_total:.2f}%)")

    def loss_fn(decoder, ex: dict) -> mx.array:
        full_ids = ex["full_ids"]
        embeds = decoder.embed_tokens(full_ids)
        af = ex["audio_features"].astype(embeds.dtype)
        a_pos = ex["audio_positions"]
        if a_pos:
            start = a_pos[0]
            n_rep = min(len(a_pos), af.shape[0])
            end = start + n_rep
            embeds = mx.concatenate([embeds[:, :start, :], af[:n_rep, :][None, :, :], embeds[:, end:, :]], axis=1)
        hidden = decoder(inputs_embeds=embeds, cache=None)
        logits = model.lm_head(hidden) if model.lm_head is not None else decoder.embed_tokens.as_linear(hidden)
        p_len = ex["prompt_len"]
        return nn.losses.cross_entropy(logits[0, p_len - 1 : -1, :], full_ids[0, p_len:], reduction="mean")

    loss_and_grad = nn.value_and_grad(model.model, loss_fn)
    total_steps = math.ceil((len(train_cached) * args.epochs) / args.grad_accum)
    warmup = max(5, int(total_steps * 0.05))
    lr_sched = optim.join_schedules(
        [optim.linear_schedule(args.lr * 0.1, args.lr, warmup), optim.cosine_decay(args.lr, max(1, total_steps - warmup), end=args.lr * 0.1)],
        [warmup],
    )
    optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01)

    def eval_val_loss() -> float:
        losses = [float(loss_fn(model.model, ex).item()) for ex in eval_cached]
        return sum(losses) / max(1, len(losses))

    init_val = eval_val_loss()
    best_val = float("inf")
    print(f"[SFT] Initial val_loss={init_val:.4f}")

    rng = np.random.default_rng(args.seed)
    t_train = time.perf_counter()
    adapter_path = CKPT_DIR / f"sft_lora_{args.scale}.safetensors"
    meta_path = CKPT_DIR / f"sft_meta_{args.scale}.json"

    for ep in range(1, args.epochs + 1):
        order = rng.permutation(len(train_cached))
        ep_losses = []
        accum_grads = None
        accum_count = 0

        for step_i, idx in enumerate(order, 1):
            ex = train_cached[int(idx)]
            loss, grads = loss_and_grad(model.model, ex)
            mx.eval(loss, grads)
            ep_losses.append(float(loss.item()))

            accum_grads = grads if accum_grads is None else tree_map(lambda a, b: a + b, accum_grads, grads)
            accum_count += 1
            if accum_count == args.grad_accum:
                optimizer.update(model.model, tree_map(lambda g: g / args.grad_accum, accum_grads))
                mx.eval(model.model.trainable_parameters(), optimizer.state)
                accum_grads = None
                accum_count = 0

            if step_i % 200 == 0:
                recent = sum(ep_losses[-200:]) / len(ep_losses[-200:])
                print(f"      Epoch {ep} [{step_i}/{len(order)}] recent_loss={recent:.4f} elapsed={time.perf_counter()-t_train:.1f}s")
            if step_i % 6000 == 0:
                weights = dict(tree_flatten(model.model.trainable_parameters()))
                mx.save_safetensors(str(CKPT_DIR / f"sft_lora_{args.scale}_step{step_i}.safetensors"), weights)
                print(f"      -> Saved periodic checkpoint at step {step_i}")

        if accum_grads is not None:
            optimizer.update(model.model, tree_map(lambda g: g / accum_count, accum_grads))
            mx.eval(model.model.trainable_parameters(), optimizer.state)

        tr_loss = sum(ep_losses) / max(1, len(ep_losses))
        val_loss = eval_val_loss()
        print(f"  Epoch {ep}/{args.epochs} | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f} | elapsed={time.perf_counter()-t_train:.1f}s")

        if val_loss <= best_val:
            best_val = val_loss
            weights = dict(tree_flatten(model.model.trainable_parameters()))
            mx.save_safetensors(str(adapter_path), weights)
            print(f"      -> Saved new best SFT checkpoint (val_loss={best_val:.4f}) -> {adapter_path.name}")

    if not adapter_path.exists():
        weights = dict(tree_flatten(model.model.trainable_parameters()))
        mx.save_safetensors(str(adapter_path), weights)
        print(f"      -> Saved final SFT checkpoint -> {adapter_path.name}")

    meta = {
        "model": args.model,
        "scale": args.scale,
        "warm_start_scale": args.warm_start_scale or None,
        "lora_config": lora_cfg,
        "epochs": args.epochs,
        "init_val_loss": round(init_val, 4),
        "best_val_loss": round(best_val, 4),
        "train_time_s": round(time.perf_counter() - t_train, 1),
        "peak_memory_gb": round(mx.get_peak_memory() / 1e9, 2),
        "adapter_path": str(adapter_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[SFT] Complete! Meta saved to {meta_path}")


if __name__ == "__main__":
    main()
