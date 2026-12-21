#!/usr/bin/env python3
"""
Harness-in-the-Loop On-Policy DPO for Idiolect-ASR (`v0.8.1` + live `Two-Tower v0.3`).

Instead of synthetic offline `vocab=` lists, this script runs the ACTUAL `Two-Tower v0.3`
harness over training audio features to produce realistic runtime `vocab=` candidates
(real top-K hits & real acoustic false-positive distractors), rolls out the current
`v0.8.1` policy on-policy, and aligns the decoder via DPO:
  - Track A (Harness Positive Copy): real Two-Tower hits -> copy gold term cleanly
  - Track B (Harness False-Positive Rejection): real Two-Tower acoustic distractors on
    non-tech speech -> ignore misleading hints and preserve clean transcript
  - Track C (Pure Clean Anchor): no-vocab filler/stutter removal stability
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import tempfile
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

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "packages" / "idiolect"))
sys.path.insert(0, str(SCRIPT_DIR))

from common import DEFAULT_MODEL_ID, error_rate
from idiolect.audio_rag_pipeline import AudioRAGPipeline
from idiolect.two_tower import AudioTextTwoTower

DATA_DIR = SCRIPT_DIR / "data"
CKPT_DIR = SCRIPT_DIR / "checkpoints"

_VOCAB_SOURCES = frozenset({
    "koen_vocab_en_train",
    "koen_vocab_ko_train",
    "koen_multi_train",
    "hard_negative_rag_train",
    "en_vocab_train",
    "ja_vocab_en_train",
    "zh_vocab_train",
})

_GENERAL_SOURCES = frozenset({
    "ksponspeech_ko",
    "ksponspeech_ko_v06",
    "ko_fleurs_v06",
    "zeroth_ko_v06",
    "disfluency_en",
    "disfluency_en_v06",
    "en_fleurs_real",
    "ja_cv_real",
    "zh_aishell_real",
})


def fuse_lora_layers(decoder) -> int:
    fused = 0
    for name, module in decoder.named_modules():
        if isinstance(module, LoRALinear):
            parts = name.split(".")
            parent = decoder
            for p in parts[:-1]:
                parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
            setattr(parent, parts[-1], module.fuse())
            fused += 1
    return fused


def seq_logprob(
    model,
    decoder,
    full_ids: mx.array,
    audio_features: mx.array,
    audio_positions: list[int],
    prompt_len: int,
) -> mx.array:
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
    return mx.mean(token_lp)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="v0.8.1")
    ap.add_argument("--model", default=DEFAULT_MODEL_ID)
    ap.add_argument("--two-tower", type=Path, default=CKPT_DIR / "qwen_two_tower_v0.3.npz")
    ap.add_argument("--n-vocab", type=int, default=480, help="Track A: live Two-Tower vocab copy candidates")
    ap.add_argument("--n-distractor", type=int, default=480, help="Track B: live Two-Tower false-positive rejection candidates")
    ap.add_argument("--n-clean", type=int, default=240, help="Track C: pure mode=clean anchor candidates")
    ap.add_argument("--beta", type=float, default=0.25)
    ap.add_argument("--nll-weight", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    manifest = json.loads((DATA_DIR / f"manifest_{args.scale}.json").read_text(encoding="utf-8"))
    sft_meta = json.loads((CKPT_DIR / f"sft_meta_{args.scale}.json").read_text(encoding="utf-8"))

    print(f"[Harness-DPO] Loading base {args.model}...")
    model = load_stt(args.model)

    # 1. Restore warm-start base (e.g. v0.6) if present
    ws_scale = sft_meta.get("warm_start_scale")
    if ws_scale:
        ws_meta = json.loads((CKPT_DIR / f"sft_meta_{ws_scale}.json").read_text(encoding="utf-8"))
        ws_cfg = dict(ws_meta["lora_config"])
        ws_cfg["dropout"] = 0.0
        linear_to_lora_layers(model.model, num_layers=len(model.model.layers), config=ws_cfg)
        model.model.load_weights(ws_meta["adapter_path"], strict=False)
        mx.eval(model.parameters())
        n_ws = fuse_lora_layers(model.model)
        mx.eval(model.parameters())
        print(f"[Harness-DPO] Restored warm-start base '{ws_scale}' ({n_ws} layers fused).")

    # 2. Load SFT LoRA (v0.8.1) as trainable starting policy
    model.freeze()
    lora_cfg = dict(sft_meta["lora_config"])
    lora_cfg["dropout"] = 0.0
    linear_to_lora_layers(model.model, num_layers=len(model.model.layers), config=lora_cfg)
    model.model.load_weights(sft_meta["adapter_path"], strict=False)
    mx.eval(model.parameters())
    print(f"[Harness-DPO] Loaded SFT policy '{args.scale}' from {Path(sft_meta['adapter_path']).name}")

    # 3. Load live Two-Tower v0.3 harness & build realistic runtime vocab pool (~600 terms)
    tt = AudioTextTwoTower(args.two_tower)
    pipe = AudioRAGPipeline(Path(tempfile.mkdtemp(prefix="harness_dpo_")))
    pipe.two_tower = tt

    # Deduplicate base items by audio_path so we don't roll out duplicates
    seen_audio: set[str] = set()
    uniq_vocab_items, uniq_gen_items = [], []
    term_pool_set: list[str] = []
    for item in manifest["train"]:
        for v in item.get("vocab", []):
            v = v.strip()
            if 2 <= len(v) <= 24:
                term_pool_set.append(v)
        ap_str = item["audio_path"]
        if ap_str in seen_audio or not Path(ap_str).exists():
            continue
        seen_audio.add(ap_str)
        src = item.get("source", "")
        if src in _VOCAB_SOURCES:
            uniq_vocab_items.append(item)
        elif src in _GENERAL_SOURCES:
            uniq_gen_items.append(item)

    rng = np.random.default_rng(args.seed)
    uniq_terms = list(dict.fromkeys(term_pool_set))
    rng.shuffle(uniq_terms)
    harness_pool = uniq_terms[:600]
    print(
        f"[Harness-DPO] Live Two-Tower v0.3 pool: {len(harness_pool)} terms | "
        f"vocab_src={len(uniq_vocab_items)}, general_src={len(uniq_gen_items)}"
    )

    rng.shuffle(uniq_vocab_items)
    rng.shuffle(uniq_gen_items)
    track_a = uniq_vocab_items[: args.n_vocab]
    track_b = uniq_gen_items[: args.n_distractor]
    track_c = uniq_gen_items[args.n_distractor : args.n_distractor + args.n_clean]

    im_end_id = model._tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end_id) if im_end_id is not None else sorted(model._eos_token_ids())[0]

    def encode_af(audio_path: str):
        audio, sr = sf.read(audio_path, dtype="float32")
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
        inp, mask, n_audio = model._preprocess_audio(audio)
        af = model.get_audio_features(inp, mask)
        mx.eval(af)
        af_np = np.array(af, dtype=np.float32)
        if af_np.ndim == 3:
            af_np = af_np[0]
        return af, af_np, int(n_audio)

    def make_dpo_entry(af, n_audio: int, lang: str, sys_p: str, chosen: str, rejected: str, tag: str) -> dict | None:
        chosen = chosen.strip()
        rejected = rejected.strip()
        if not chosen or not rejected or chosen == rejected:
            return None
        p_ids_mx = model._build_prompt(n_audio, language=lang, system_prompt=sys_p)
        p_ids = [int(x) for x in np.array(p_ids_mx).flatten().tolist()]
        a_pos = [i for i, tid in enumerate(p_ids) if tid == model.config.audio_token_id]
        c_toks = model._tokenizer.encode(chosen, add_special_tokens=False)
        r_toks = model._tokenizer.encode(rejected, add_special_tokens=False)
        if not c_toks or not r_toks or len(r_toks) > 220:
            return None
        c_ids = mx.array([p_ids + c_toks + [eos_id]], dtype=mx.int32)
        r_ids = mx.array([p_ids + r_toks + [eos_id]], dtype=mx.int32)
        ref_c = float(seq_logprob(model, model.model, c_ids, af, a_pos, len(p_ids)).item())
        ref_r = float(seq_logprob(model, model.model, r_ids, af, a_pos, len(p_ids)).item())
        return {
            "tag": tag,
            "af_np16": np.array(af, dtype=np.float16),
            "a_pos": a_pos,
            "p_len": len(p_ids),
            "chosen_ids": [int(x) for x in np.array(c_ids).flatten().tolist()],
            "rejected_ids": [int(x) for x in np.array(r_ids).flatten().tolist()],
            "ref_margin": ref_c - ref_r,
        }

    dpo_items: list[dict] = []
    stats = {"track_a_onpolicy": 0, "track_a_raw": 0, "track_b_onpolicy": 0, "track_b_raw": 0, "track_c_onpolicy": 0, "track_c_raw": 0}
    t0 = time.perf_counter()

    # --- Track A: Live Two-Tower Harness Positive Copy ---
    print(f"[Harness-DPO] Rolling out Track A ({len(track_a)} vocab items with live Two-Tower v0.3)...")
    for idx, item in enumerate(track_a, 1):
        af, af_np, n_audio = encode_af(item["audio_path"])
        clean_text = item["clean_text"].strip()
        raw_text = (item.get("raw_text") or "").strip()
        lang = item["language"]

        gold_terms = [v for v in item.get("vocab", []) if v.lower() in clean_text.lower()]
        # Run ACTUAL Two-Tower v0.3 over (harness_pool + gold_terms)
        search_pool = list(dict.fromkeys(gold_terms + harness_pool))
        tt_hits = pipe.two_tower_hits(af_np, search_pool, use_zscore_guard=False, top_k=4)
        # Ensure gold is in the prompt alongside REAL Two-Tower top acoustic distractors
        hint_list = list(tt_hits)
        for g in gold_terms[:1]:
            if not any(h.lower() == g.lower() for h in hint_list):
                hint_list = [g] + hint_list[:3]
        rng.shuffle(hint_list)
        sys_p = "mode=clean | vocab=" + ", ".join(hint_list[:4])

        pred = model.generate(item["audio_path"], language=lang, system_prompt=sys_p, temperature=0.0, max_tokens=160, verbose=False).text.strip()
        err = error_rate(clean_text, pred, lang)
        missed_gold = any(g.lower() not in pred.lower() for g in gold_terms)

        if (missed_gold or err >= 0.08) and pred and pred != clean_text:
            ent = make_dpo_entry(af, n_audio, lang, sys_p, clean_text, pred, "track_a_onpolicy")
            if ent:
                dpo_items.append(ent)
                stats["track_a_onpolicy"] += 1
        elif raw_text and raw_text != clean_text:
            ent = make_dpo_entry(af, n_audio, lang, sys_p, clean_text, raw_text, "track_a_raw")
            if ent:
                dpo_items.append(ent)
                stats["track_a_raw"] += 1

        if idx % 120 == 0:
            mx.clear_cache()
            print(f"      Track A [{idx}/{len(track_a)}] pairs={len(dpo_items)} ({time.perf_counter()-t0:.1f}s)")

    # --- Track B: Live Two-Tower Acoustic False-Positive Rejection ---
    print(f"[Harness-DPO] Rolling out Track B ({len(track_b)} general items with live Two-Tower acoustic distractors)...")
    for idx, item in enumerate(track_b, 1):
        af, af_np, n_audio = encode_af(item["audio_path"])
        clean_text = item["clean_text"].strip()
        raw_text = (item.get("raw_text") or "").strip()
        lang = item["language"]

        # Retrieve REAL acoustic false-positive distractors from Two-Tower v0.3
        tt_hits = pipe.two_tower_hits(af_np, harness_pool, use_zscore_guard=False, top_k=4)
        dists = [h for h in tt_hits if h.lower() not in clean_text.lower()][:3]
        if not dists:
            continue
        sys_p = "mode=clean | vocab=" + ", ".join(dists)

        pred = model.generate(item["audio_path"], language=lang, system_prompt=sys_p, temperature=0.0, max_tokens=160, verbose=False).text.strip()
        err = error_rate(clean_text, pred, lang)
        injected = any(d.lower() in pred.lower() for d in dists)

        if (injected or err >= 0.10) and pred and pred != clean_text:
            ent = make_dpo_entry(af, n_audio, lang, sys_p, clean_text, pred, "track_b_onpolicy")
            if ent:
                dpo_items.append(ent)
                stats["track_b_onpolicy"] += 1
        elif raw_text and raw_text != clean_text:
            ent = make_dpo_entry(af, n_audio, lang, sys_p, clean_text, raw_text, "track_b_raw")
            if ent:
                dpo_items.append(ent)
                stats["track_b_raw"] += 1

        if idx % 120 == 0:
            mx.clear_cache()
            print(f"      Track B [{idx}/{len(track_b)}] pairs={len(dpo_items)} ({time.perf_counter()-t0:.1f}s)")

    # --- Track C: Pure mode=clean Anchor ---
    print(f"[Harness-DPO] Rolling out Track C ({len(track_c)} pure clean anchor items)...")
    for idx, item in enumerate(track_c, 1):
        af, _, n_audio = encode_af(item["audio_path"])
        clean_text = item["clean_text"].strip()
        raw_text = (item.get("raw_text") or "").strip()
        lang = item["language"]
        sys_p = "mode=clean"

        pred = model.generate(item["audio_path"], language=lang, system_prompt=sys_p, temperature=0.0, max_tokens=160, verbose=False).text.strip()
        err = error_rate(clean_text, pred, lang)
        if err >= 0.10 and pred and pred != clean_text:
            ent = make_dpo_entry(af, n_audio, lang, sys_p, clean_text, pred, "track_c_onpolicy")
            if ent:
                dpo_items.append(ent)
                stats["track_c_onpolicy"] += 1
        elif raw_text and raw_text != clean_text:
            ent = make_dpo_entry(af, n_audio, lang, sys_p, clean_text, raw_text, "track_c_raw")
            if ent:
                dpo_items.append(ent)
                stats["track_c_raw"] += 1

    print(f"[Harness-DPO] Mined {len(dpo_items)} live harness preference pairs in {time.perf_counter()-t0:.1f}s | stats={stats}")
    if len(dpo_items) < 20:
        raise RuntimeError(f"Too few DPO pairs mined ({len(dpo_items)})")

    # Free rollout KV caches & Metal buffers before starting DPO backward pass
    del tt, pipe
    gc.collect()
    mx.clear_cache()

    # 4. Run DPO optimization on v0.8.1 LoRA
    def dpo_loss_fn(decoder, ex: dict) -> mx.array:
        af_mx = mx.array(ex["af_np16"], dtype=mx.bfloat16)
        c_mx = mx.array([ex["chosen_ids"]], dtype=mx.int32)
        r_mx = mx.array([ex["rejected_ids"]], dtype=mx.int32)
        pi_c = seq_logprob(model, decoder, c_mx, af_mx, ex["a_pos"], ex["p_len"])
        pi_r = seq_logprob(model, decoder, r_mx, af_mx, ex["a_pos"], ex["p_len"])
        advantage = (pi_c - pi_r) - ex["ref_margin"]
        return -nn.log_sigmoid(args.beta * advantage) - args.nll_weight * pi_c

    loss_and_grad = nn.value_and_grad(model.model, dpo_loss_fn)
    total_steps = math.ceil((len(dpo_items) * args.epochs) / args.grad_accum)
    optimizer = optim.AdamW(
        learning_rate=optim.cosine_decay(args.lr, max(1, total_steps), end=args.lr * 0.1),
        weight_decay=0.01,
    )

    t_train = time.perf_counter()
    for ep in range(1, args.epochs + 1):
        order = rng.permutation(len(dpo_items))
        ep_losses = []
        accum_grads = None
        accum_count = 0
        for step_i, idx in enumerate(order, 1):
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
                mx.clear_cache()
            if step_i % 50 == 0:
                recent = sum(ep_losses[-50:]) / len(ep_losses[-50:])
                print(f"      DPO Ep {ep} [{step_i}/{len(order)}] recent_loss={recent:.4f} peak_gb={mx.get_peak_memory()/1e9:.2f} elapsed={time.perf_counter()-t_train:.1f}s")
        if accum_grads is not None:
            optimizer.update(model.model, tree_map(lambda g: g / accum_count, accum_grads))
            mx.eval(model.model.trainable_parameters(), optimizer.state)
        print(f"  DPO Epoch {ep}/{args.epochs} | avg_loss={sum(ep_losses)/len(ep_losses):.4f} | elapsed={time.perf_counter()-t_train:.1f}s")

    out_path = CKPT_DIR / f"dpo_lora_{args.scale}.safetensors"
    mx.save_safetensors(str(out_path), dict(tree_flatten(model.model.trainable_parameters())))
    print(f"[Harness-DPO] Saved Harness-aligned DPO LoRA -> {out_path}")


if __name__ == "__main__":
    main()
