#!/usr/bin/env python3
"""
Acoustic Delta Memory Prototype:
  Zero-Weight-Update, Few-Shot (1~5 utterances) Pronunciation Canonicalization.

Core Idea:
  Instead of fine-tuning ASR weights on 5 utterances (which overfits),
  keep Cohere Nano 100% FROZEN and learn ONLY the local frame-level deviation
  delta = h_std - h_user between the user's pronunciation and standard pronunciation:

  1. Extract Delta (~0.2s per corrected utterance):
       Solve: min_delta  CE(decoder(gold | enc_h + delta), gold) + reg * ||delta||^2
     - Frames where pronunciation already matched standard get delta ~= 0.
     - Frames where pronunciation deviated get exact shift delta toward standard space.
     - Store only active frames as (key = normalize(enc_h[t]), delta = delta[t]).

  2. Apply at Inference on UNSEEN utterances (<0.2ms, NumPy):
       For each frame h_t of a new utterance:
         sim = cos(normalize(h_t), keys)
         w   = relu(sim - threshold) ** sharpness
         h_t' = h_t + sum(w_i * delta_i) / (sum(w_i) + eps)
     - Normal/unrelated frames have w = 0 -> 100% untouched Stock Cohere Nano!
     - Deviant pronunciation patterns get nudged cleanly toward standard space,
       even in completely different sentences!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import soundfile as sf
from mlx_audio.stt import load as load_stt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "idiolect-asr"))
from common import error_rate

MANIFEST_PATH = ROOT / "training" / "idiolect-asr" / "data" / "manifest_v0.6.json"
MODEL_DIR = str(Path.home() / "Library/Application Support/Idiolect/Models/cohere-transcribe-2.0-nano-8bit")
LANG_CODE = {"Korean": "ko", "English": "en", "Japanese": "ja", "Chinese": "zh"}


class AcousticDeltaMemory:
    """Stores (normalized user frame key, standard-direction delta vector) pairs."""

    def __init__(self, threshold: float = 0.82, sharpness: float = 2.0, alpha: float = 1.0, max_entries: int = 2000):
        self.threshold = threshold
        self.sharpness = sharpness
        self.alpha = alpha
        self.max_entries = max_entries
        self.keys: np.ndarray | None = None    # [N, D] L2-normalized
        self.deltas: np.ndarray | None = None  # [N, D] residual shifts

    def add_frames(self, enc_h_np: np.ndarray, delta_np: np.ndarray, min_norm_ratio: float = 0.25) -> int:
        """Store only frames with significant pronunciation deviation."""
        h = enc_h_np.astype(np.float32)  # [T, D]
        d = delta_np.astype(np.float32)  # [T, D]
        d_norms = np.linalg.norm(d, axis=-1)
        max_n = float(np.max(d_norms)) if d_norms.size > 0 else 0.0
        if max_n < 1e-4:
            return 0
        active = d_norms >= (max_n * min_norm_ratio)
        if not np.any(active):
            return 0

        k_new = h[active]
        k_new = k_new / (np.linalg.norm(k_new, axis=-1, keepdims=True) + 1e-8)
        d_new = d[active]

        if self.keys is None:
            self.keys = k_new
            self.deltas = d_new
        else:
            self.keys = np.concatenate([self.keys, k_new], axis=0)[-self.max_entries :]
            self.deltas = np.concatenate([self.deltas, d_new], axis=0)[-self.max_entries :]
        return int(k_new.shape[0])

    def apply(self, enc_h_np: np.ndarray) -> tuple[np.ndarray, float]:
        """Nudge deviant frames toward standard space. Returns (corrected_h, pct_frames_touched)."""
        if self.keys is None or self.deltas is None or self.keys.shape[0] == 0:
            return enc_h_np, 0.0
        h = enc_h_np.astype(np.float32)
        h_norm = h / (np.linalg.norm(h, axis=-1, keepdims=True) + 1e-8)
        sims = h_norm @ self.keys.T  # [T, N]
        w = np.maximum(0.0, sims - self.threshold)
        if not np.any(w > 0):
            return h, 0.0
        w = np.power(w, self.sharpness)
        w_sum = np.sum(w, axis=-1, keepdims=True)  # [T, 1]
        # Smooth saturation: stronger match -> fuller delta, weak match -> tiny nudge
        scale = np.minimum(1.0, w_sum / (0.05 + 1e-8))
        shift = (w @ self.deltas) / (w_sum + 1e-8)
        touched = float(np.mean(w_sum[:, 0] > 0))
        return (h + self.alpha * scale * shift).astype(np.float32), touched


def encode_cohere(model, audio_path: str) -> mx.array:
    audio, _ = sf.read(audio_path, dtype="float32")
    feats, lengths = model._frontend([audio])
    enc_out = model.encode(feats, lengths, timestamps=False)
    enc_raw = enc_out[0] if isinstance(enc_out, tuple) else enc_out
    enc_h = model.model["decoder"].proj(enc_raw).astype(mx.float32)
    mx.eval(enc_h)
    return enc_h  # [1, T, 1024]


def decode_from_enc(model, enc_h: mx.array, lang_code: str) -> str:
    dec = model.model["decoder"]
    eos_id = int(model.config.eos_token_id)
    valid = mx.ones((1, enc_h.shape[1]), dtype=mx.bool_)
    prefix = mx.array([list(model.prompt_tokens(lang_code, "clean"))], dtype=mx.int32)
    cache = model.make_cache()
    h = dec(prefix, enc_h, valid, cache)
    logits = dec.embed_tokens.as_linear(h[:, -1:, :]) if model.config.tie_word_embeddings else model.proj_out(h[:, -1:, :])
    tok = int(mx.argmax(logits[0, 0]).item())
    gen = []
    for _ in range(160):
        if tok == eos_id:
            break
        gen.append(tok)
        h = dec(mx.array([[tok]], dtype=mx.int32), enc_h, valid, cache)
        logits = dec.embed_tokens.as_linear(h[:, -1:, :]) if model.config.tie_word_embeddings else model.proj_out(h[:, -1:, :])
        tok = int(mx.argmax(logits[0, 0]).item())
    return model._tokenizer.decode(gen).strip()


def extract_delta_for_correction(
    model,
    enc_h: mx.array,
    gold_text: str,
    lang_code: str,
    steps: int = 20,
    lr: float = 0.20,
    l2_reg: float = 0.08,
) -> tuple[np.ndarray, float]:
    """
    Freeze 100% of Cohere Nano and solve for the minimal frame-level residual delta
    that maps the user's audio features into standard pronunciation space.
    """
    t0 = time.perf_counter()
    dec = model.model["decoder"]
    tok = model._tokenizer
    eos_id = int(model.config.eos_token_id)
    prefix = list(model.prompt_tokens(lang_code, "clean"))
    target_ids = list(tok.encode(gold_text, add_special_tokens=False).ids) + [eos_id]
    full_ids = mx.array([prefix + target_ids], dtype=mx.int32)
    p_len = len(prefix)
    valid = mx.ones((1, enc_h.shape[1]), dtype=mx.bool_)

    delta = mx.zeros_like(enc_h)

    def obj(d: mx.array) -> mx.array:
        mem = enc_h + d
        cache = model.make_cache()
        h = dec(full_ids[:, :-1], mem, valid, cache)
        logits = dec.embed_tokens.as_linear(h) if model.config.tie_word_embeddings else model.proj_out(h)
        ce = nn.losses.cross_entropy(logits[0, p_len - 1 :, :], full_ids[0, p_len:], reduction="mean")
        reg = l2_reg * mx.mean(d * d)
        return ce + reg

    val_and_grad = mx.value_and_grad(obj)
    opt = optim.Adam(learning_rate=lr)
    state = {"d": delta}
    for _ in range(steps):
        loss, g = val_and_grad(state["d"])
        opt.update(state, {"d": g})
        mx.eval(loss, state["d"], opt.state)

    return np.array(state["d"][0].astype(mx.float32)), (time.perf_counter() - t0) * 1000.0


def main():
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    model = load_stt(MODEL_DIR)
    model.freeze()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    # Use noisy/fast Korean eval + zeroth anchor to test:
    #   (A) Few-shot adaptation on fast/slurred speech
    #   (B) Zero regression on clean standard speech (zeroth)
    noisy = [x for x in manifest["eval"] if x["source"] == "ko_noisy_fast_eval"]
    zeroth = [x for x in manifest["eval"] if x["source"] == "zeroth_ko_anchor"]

    print(f"[DeltaExp] Loaded {len(noisy)} noisy/fast eval + {len(zeroth)} zeroth anchor items.", flush=True)
    mem = AcousticDeltaMemory(threshold=0.82, sharpness=2.0, alpha=1.0)

    # Split noisy_fast: first half = few-shot correction set, second half = held-out UNSEEN test
    adapt_set = noisy[: max(1, len(noisy) // 2)]
    test_set = noisy[max(1, len(noisy) // 2) :]

    print(f"\n=== 1. Extracting Acoustic Deltas from {len(adapt_set)} corrected utterances ===", flush=True)
    for ex in adapt_set:
        enc_h = encode_cohere(model, ex["audio_path"])
        base_pred = decode_from_enc(model, enc_h, "ko")
        base_err = error_rate(ex["clean_text"], base_pred, "Korean")
        delta_np, ms = extract_delta_for_correction(model, enc_h, ex["clean_text"], "ko")
        n_stored = mem.add_frames(np.array(enc_h[0]), delta_np)
        fixed_pred = decode_from_enc(model, enc_h + mx.array(delta_np[None, :, :]), "ko")
        fixed_err = error_rate(ex["clean_text"], fixed_pred, "Korean")
        print(
            f"  [{ex['id']}] base_err={base_err:.3f} -> delta_err={fixed_err:.3f} | stored={n_stored:2d} frames ({ms:.0f}ms)",
            flush=True,
        )

    def eval_split(name: str, items: list[dict]):
        base_errs, adapt_errs, touches = [], [], []
        for ex in items:
            enc_h = encode_cohere(model, ex["audio_path"])
            p_base = decode_from_enc(model, enc_h, "ko")
            h_corr, touched = mem.apply(np.array(enc_h[0]))
            p_adapt = decode_from_enc(model, mx.array(h_corr[None, :, :]), "ko")
            e_base = error_rate(ex["clean_text"], p_base, "Korean")
            e_adapt = error_rate(ex["clean_text"], p_adapt, "Korean")
            base_errs.append(e_base)
            adapt_errs.append(e_adapt)
            touches.append(touched)
            if abs(e_adapt - e_base) > 0.01:
                print(f"    [{name}] {e_base:.3f}->{e_adapt:.3f} (touch={100*touched:.0f}%) | BASE={p_base} | ADAPT={p_adapt} | GOLD={ex['clean_text']}", flush=True)
        print(
            f"  => {name:22s} | BASE={sum(base_errs)/len(base_errs):.4f} -> ADAPT={sum(adapt_errs)/len(adapt_errs):.4f} | avg_frames_touched={100*sum(touches)/len(touches):.1f}%",
            flush=True,
        )

    print("\n=== 2. Held-Out Unseen Generalization & Zero-Forgetting Check ===", flush=True)
    eval_split("noisy_fast (UNSEEN)", test_set)
    eval_split("zeroth (CLEAN ANCHOR)", zeroth)


if __name__ == "__main__":
    main()
