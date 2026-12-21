#!/usr/bin/env python3
"""
Step 3: Lightweight 2nd-stage DPO alignment on top of the SFT LoRA checkpoint.

Uses preference pairs (audio -> chosen=clean_gold vs rejected=raw_verbatim_with_fillers)
with precomputed reference log-probs from the SFT checkpoint (single model in RAM!).
Suppresses filler retention, over-deletion, and hallucination.

Usage:
  ./experiments/qwen3-asr-refine/.venv/bin/python training/idiolect-asr/3_train_dpo.py --scale v0.1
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
from mlx_lm.tuner.utils import linear_to_lora_layers

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import DEFAULT_MODEL_ID, LORA_CONFIG_DEFAULT

DATA_DIR = SCRIPT_DIR / "data"
CKPT_DIR = SCRIPT_DIR / "checkpoints"


def seq_logprob(model, decoder, full_ids: mx.array, audio_features: mx.array, audio_positions: list[int], prompt_len: int) -> mx.array:
    embeds = decoder.embed_tokens(full_ids)
    af = audio_features.astype(embeds.dtype)
    if audio_positions:
        start = audio_positions[0]
        n_rep = min(len(audio_positions), af.shape[0])
        end = start + n_rep
        embeds = mx.concatenate([embeds[:, :start, :], af[:n_rep, :][None, :, :], embeds[:, end:, :]], axis=1)
    hidden = decoder(inputs_embeds=embeds, cache=None)
    logits = model.lm_head(hidden) if model.lm_head is not None else decoder.embed_tokens.as_linear(hidden)
    shift_logits = logits[0, prompt_len - 1 : -1, :]
    shift_targets = full_ids[0, prompt_len:]
    log_probs = shift_logits - mx.logsumexp(shift_logits, axis=-1, keepdims=True)
    token_lp = mx.take_along_axis(log_probs, shift_targets[:, None], axis=-1).squeeze(-1)
    return mx.mean(token_lp)  # length-normalized average log-prob (SimPO/avg-DPO stability)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="v0.1")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=2.0e-5)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-pairs", type=int, default=800)
    parser.add_argument("--grad-accum", type=int, default=8)
    args = parser.parse_args()

    manifest = json.loads((DATA_DIR / f"manifest_{args.scale}.json").read_text(encoding="utf-8"))
    sft_meta = json.loads((CKPT_DIR / f"sft_meta_{args.scale}.json").read_text(encoding="utf-8"))
    sft_adapter = Path(sft_meta["adapter_path"])

    model = load_stt(args.model)
    model.freeze()
    lora_cfg = sft_meta["lora_config"]
    lora_cfg["dropout"] = 0.0
    linear_to_lora_layers(model.model, num_layers=len(model.model.layers), config=lora_cfg)
    model.model.load_weights(str(sft_adapter), strict=False)
    mx.eval(model.parameters())

    im_end_id = model._tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end_id) if im_end_id is not None else sorted(model._eos_token_ids())[0]

    # Collect preference pairs: items with distinct rejected_text (raw disfluent verbatim)
    raw_pairs = [
        x for x in manifest["train"]
        if x.get("rejected_text") and x["rejected_text"].strip() != x["clean_text"].strip()
    ][: args.max_pairs]
    print(f"[DPO] Precomputing audio features & reference SFT log-probs for {len(raw_pairs)} preference pairs...")

    t0 = time.perf_counter()
    dpo_items = []
    for item in raw_pairs:
        audio, sr = sf.read(item["audio_path"], dtype="float32")
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        input_features, mask, n_audio = model._preprocess_audio(audio)
        af = model.get_audio_features(input_features, mask)
        mx.eval(af)

        sys_p = item.get("system_prompt") or None
        p_ids_mx = model._build_prompt(int(n_audio), language=item["language"], system_prompt=sys_p)
        p_ids = [int(x) for x in np.array(p_ids_mx).flatten().tolist()]
        a_pos = [i for i, tid in enumerate(p_ids) if tid == model.config.audio_token_id]

        chosen_ids = mx.array([p_ids + model._tokenizer.encode(item["clean_text"], add_special_tokens=False) + [eos_id]], dtype=mx.int32)
        rejected_ids = mx.array([p_ids + model._tokenizer.encode(item["rejected_text"], add_special_tokens=False) + [eos_id]], dtype=mx.int32)

        ref_c = float(seq_logprob(model, model.model, chosen_ids, af, a_pos, len(p_ids)).item())
        ref_r = float(seq_logprob(model, model.model, rejected_ids, af, a_pos, len(p_ids)).item())

        dpo_items.append({
            "af": af,
            "a_pos": a_pos,
            "p_len": len(p_ids),
            "chosen_ids": chosen_ids,
            "rejected_ids": rejected_ids,
            "ref_margin": ref_c - ref_r,
        })
    print(f"[DPO] Precomputed {len(dpo_items)} pairs in {time.perf_counter() - t0:.1f}s")

    def dpo_loss_fn(decoder, ex: dict) -> mx.array:
        pi_c = seq_logprob(model, decoder, ex["chosen_ids"], ex["af"], ex["a_pos"], ex["p_len"])
        pi_r = seq_logprob(model, decoder, ex["rejected_ids"], ex["af"], ex["a_pos"], ex["p_len"])
        advantage = (pi_c - pi_r) - ex["ref_margin"]
        # Standard DPO loss + small NLL anchor (0.1) on chosen to preserve fluency
        dpo_term = -nn.log_sigmoid(args.beta * advantage)
        return dpo_term - 0.1 * pi_c

    loss_and_grad = nn.value_and_grad(model.model, dpo_loss_fn)
    total_steps = math.ceil((len(dpo_items) * args.epochs) / args.grad_accum)
    optimizer = optim.AdamW(learning_rate=optim.cosine_decay(args.lr, max(1, total_steps), end=args.lr * 0.1), weight_decay=0.01)

    rng = np.random.default_rng(42)
    t_train = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        order = rng.permutation(len(dpo_items))
        ep_losses = []
        accum_grads = None
        accum_count = 0
        for idx in order:
            ex = dpo_items[int(idx)]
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
        if accum_grads is not None:
            optimizer.update(model.model, tree_map(lambda g: g / accum_count, accum_grads))
            mx.eval(model.model.trainable_parameters(), optimizer.state)
        print(f"  DPO Epoch {ep}/{args.epochs} | avg_loss={sum(ep_losses)/len(ep_losses):.4f} | elapsed={time.perf_counter()-t_train:.1f}s")

    out_path = CKPT_DIR / f"dpo_lora_{args.scale}.safetensors"
    mx.save_safetensors(str(out_path), dict(tree_flatten(model.model.trainable_parameters())))
    print(f"[DPO] Saved aligned LoRA -> {out_path}")


if __name__ == "__main__":
    main()
