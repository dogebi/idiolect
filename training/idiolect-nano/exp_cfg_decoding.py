#!/usr/bin/env python3
"""
Side-by-side Benchmark of TWO Logit-Level CFG Decoding Strategies on Frozen Cohere Nano:
  Baseline: Greedy decoding (current)
  Idea 2  : Beam-4 + Uncertain-Token Contrastive CFG (Audio vs Null-Audio LM Prior)
            - When a token is slurred/uncertain (top1_prob < 0.65), CFG blends acoustic
              logits with internal language-model context so '어댑터 같은 것도' beats
              '어댑터 것들 것도'. Zero training, zero hallucination.
  Idea 1  : In-Context Speaker CFG (Few-Shot Speaker Demo Memory + Logit CFG)
            - Feeds 2-3 speaker correction demos into encoder_attn memory alongside audio
              and applies true Logit-Space CFG:
                logits_cfg = logits(audio, null) + w * (logits(audio, demo) - logits(audio, null))
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
import soundfile as sf
from mlx_audio.stt import load as load_stt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "idiolect-asr"))
from common import error_rate

MANIFEST_PATH = ROOT / "training" / "idiolect-asr" / "data" / "manifest_v0.6.json"
MODEL_DIR = str(Path.home() / "Library/Application Support/Idiolect/Models/cohere-transcribe-2.0-nano-8bit")


def encode_cohere(model, audio_path: str) -> mx.array:
    audio, _ = sf.read(audio_path, dtype="float32")
    feats, lengths = model._frontend([audio])
    enc_out = model.encode(feats, lengths, timestamps=False)
    enc_raw = enc_out[0] if isinstance(enc_out, tuple) else enc_out
    enc_h = model.model["decoder"].proj(enc_raw).astype(mx.float32)
    mx.eval(enc_h)
    return enc_h  # [1, T, 1024]


def step_logits(model, ids: mx.array, memory: mx.array, valid: mx.array, cache) -> mx.array:
    dec = model.model["decoder"]
    h = dec(ids, memory, valid, cache)
    logits = dec.embed_tokens.as_linear(h[:, -1:, :]) if model.config.tie_word_embeddings else model.proj_out(h[:, -1:, :])
    return logits[0, 0].astype(mx.float32)


def greedy_decode(model, enc_h: mx.array, lang_code: str = "ko") -> tuple[str, float]:
    t0 = time.perf_counter()
    eos_id = int(model.config.eos_token_id)
    valid = mx.ones((1, enc_h.shape[1]), dtype=mx.bool_)
    prefix = mx.array([list(model.prompt_tokens(lang_code, "clean"))], dtype=mx.int32)
    cache = model.make_cache()
    logits = step_logits(model, prefix, enc_h, valid, cache)
    tok = int(mx.argmax(logits).item())
    gen = []
    for _ in range(140):
        if tok == eos_id:
            break
        gen.append(tok)
        logits = step_logits(model, mx.array([[tok]], dtype=mx.int32), enc_h, valid, cache)
        tok = int(mx.argmax(logits).item())
    return model._tokenizer.decode(gen).strip(), (time.perf_counter() - t0) * 1000.0


def _clone_cache(cache):
    """Lightweight clone of Cohere Nano KV cache (4 tiny layers)."""
    out = []
    for c in cache:
        if isinstance(c, dict):
            out.append({k: (dict(v) if isinstance(v, dict) else v) for k, v in c.items()})
        elif isinstance(c, tuple):
            out.append(tuple(c))
        elif isinstance(c, list):
            out.append(list(c))
        else:
            cls = type(c)
            nc = cls.__new__(cls)
            nc.__dict__.update(c.__dict__)
            out.append(nc)
    return out


def beam_cfg_decode(
    model,
    enc_h: mx.array,
    lang_code: str = "ko",
    beam_size: int = 4,
    lm_cfg_alpha: float = 0.0,
    uncertain_thresh: float = 0.65,
) -> tuple[str, float]:
    """
    Idea 2: Beam-4 + optional Uncertain-Token Contrastive LM-CFG.
    When lm_cfg_alpha > 0 and top1_prob < uncertain_thresh:
      logits = logits_audio + lm_cfg_alpha * logits_null_audio (contextual fluency boost!)
    """
    t0 = time.perf_counter()
    eos_id = int(model.config.eos_token_id)
    valid = mx.ones((1, enc_h.shape[1]), dtype=mx.bool_)
    prefix = mx.array([list(model.prompt_tokens(lang_code, "clean"))], dtype=mx.int32)

    null_mem = mx.zeros((1, 4, enc_h.shape[2]), dtype=mx.float32)
    null_valid = mx.ones((1, 4), dtype=mx.bool_)

    cache0 = model.make_cache()
    logits0 = step_logits(model, prefix, enc_h, valid, cache0)
    logp0 = logits0 - mx.logsumexp(logits0)

    # Top-K initial beams: (score, tokens, cache, done)
    top_ids = np.argsort(np.array(logp0))[-beam_size:][::-1]
    beams = []
    for tid in top_ids:
        tid_i = int(tid)
        sc = float(logp0[tid_i].item())
        beams.append((sc, [] if tid_i == eos_id else [tid_i], _clone_cache(cache0), tid_i == eos_id))

    for _ in range(120):
        if all(b[3] for b in beams):
            break
        candidates = []
        for sc, toks, cache, done in beams:
            if done:
                candidates.append((sc, toks, cache, True))
                continue
            last_id = mx.array([[toks[-1]]], dtype=mx.int32)
            c_copy = _clone_cache(cache)
            logits = step_logits(model, last_id, enc_h, valid, c_copy)
            probs = mx.softmax(logits)
            top1_p = float(mx.max(probs).item())

            if lm_cfg_alpha != 0.0 and top1_p < uncertain_thresh:
                # Evaluate unconditional LM prior on current prefix + toks (fast: 4-layer decoder!)
                seq_ids = mx.concatenate([prefix, mx.array([toks], dtype=mx.int32)], axis=1)
                lm_logits = step_logits(model, seq_ids, null_mem, null_valid, model.make_cache())
                logits = logits + lm_cfg_alpha * lm_logits

            logp = logits - mx.logsumexp(logits)
            logp_np = np.array(logp)
            top_next = np.argpartition(logp_np, -beam_size)[-beam_size:]
            for nt in top_next:
                nt_i = int(nt)
                n_sc = sc + float(logp_np[nt_i])
                if nt_i == eos_id:
                    candidates.append((n_sc, toks, c_copy, True))
                else:
                    candidates.append((n_sc, toks + [nt_i], c_copy, False))

        # Length-normalized pruning
        candidates.sort(key=lambda b: b[0] / ((len(b[1]) + 5) ** 0.7), reverse=True)
        beams = candidates[:beam_size]

    best = max(beams, key=lambda b: b[0] / ((len(b[1]) + 5) ** 0.7))
    return model._tokenizer.decode(best[1]).strip(), (time.perf_counter() - t0) * 1000.0


def in_context_cfg_decode(
    model,
    enc_h: mx.array,
    demo_mem: mx.array,
    lang_code: str = "ko",
    cfg_w: float = 1.5,
) -> tuple[str, float]:
    """
    Idea 1: In-Context Speaker CFG in Logit Space.
      logits_final = logits(audio, null) + w * (logits(audio, speaker_demo) - logits(audio, null))
    """
    t0 = time.perf_counter()
    eos_id = int(model.config.eos_token_id)
    mem_cond = mx.concatenate([enc_h, demo_mem], axis=1)
    v_null = mx.ones((1, enc_h.shape[1]), dtype=mx.bool_)
    v_cond = mx.ones((1, mem_cond.shape[1]), dtype=mx.bool_)
    prefix = mx.array([list(model.prompt_tokens(lang_code, "clean"))], dtype=mx.int32)

    c_null = model.make_cache()
    c_cond = model.make_cache()
    l_null = step_logits(model, prefix, enc_h, v_null, c_null)
    l_cond = step_logits(model, prefix, mem_cond, v_cond, c_cond)
    logits = l_null + cfg_w * (l_cond - l_null)
    tok = int(mx.argmax(logits).item())
    gen = []
    for _ in range(140):
        if tok == eos_id:
            break
        gen.append(tok)
        tid = mx.array([[tok]], dtype=mx.int32)
        l_null = step_logits(model, tid, enc_h, v_null, c_null)
        l_cond = step_logits(model, tid, mem_cond, v_cond, c_cond)
        logits = l_null + cfg_w * (l_cond - l_null)
        tok = int(mx.argmax(logits).item())
    return model._tokenizer.decode(gen).strip(), (time.perf_counter() - t0) * 1000.0


def main():
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    model = load_stt(MODEL_DIR)
    model.freeze()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    suites = {
        "ksponspeech_ko": [x for x in manifest["eval"] if x["source"] == "ksponspeech_ko"],
        "ko_noisy_fast_eval": [x for x in manifest["eval"] if x["source"] == "ko_noisy_fast_eval"],
        "zeroth_ko_anchor": [x for x in manifest["eval"] if x["source"] == "zeroth_ko_anchor"],
    }

    # Build a compact speaker-demo memory from 2 noisy_fast samples (pooled audio + gold text emb)
    dec = model.model["decoder"]
    tok = model._tokenizer
    demo_chunks = []
    for ex in suites["ko_noisy_fast_eval"][:2]:
        e_d = encode_cohere(model, ex["audio_path"])
        t_ids = list(tok.encode(ex["clean_text"], add_special_tokens=False).ids)[:12]
        t_emb = dec.embed_tokens(mx.array(t_ids, dtype=mx.int32)).astype(mx.float32)[None, :, :]
        # Mean-pool audio summary + text tokens
        a_sum = mx.mean(e_d, axis=1, keepdims=True)
        demo_chunks.append(mx.concatenate([a_sum, t_emb], axis=1))
    demo_mem = mx.concatenate(demo_chunks, axis=1)  # [1, L_demo, 1024]
    mx.eval(demo_mem)

    for sname, items in suites.items():
        # For noisy_fast, evaluate on held-out items [2:] so demo items aren't leaked
        ev_items = items[2:] if sname == "ko_noisy_fast_eval" else items
        encs = [(ex, encode_cohere(model, ex["audio_path"])) for ex in ev_items]

        configs = [
            ("Greedy (baseline)", lambda e: greedy_decode(model, e, "ko")),
            ("Idea2: Beam-4", lambda e: beam_cfg_decode(model, e, "ko", beam_size=4, lm_cfg_alpha=0.0)),
            ("Idea2: Beam-4 + LM-CFG(+0.25)", lambda e: beam_cfg_decode(model, e, "ko", beam_size=4, lm_cfg_alpha=0.25)),
            ("Idea2: Beam-4 + Audio-CFG(-0.20)", lambda e: beam_cfg_decode(model, e, "ko", beam_size=4, lm_cfg_alpha=-0.20)),
            ("Idea1: In-Context CFG (w=1.5)", lambda e: in_context_cfg_decode(model, e, demo_mem, "ko", cfg_w=1.5)),
        ]
        print(f"\n=== SUITE: {sname} (n={len(ev_items)}) ===", flush=True)
        for cname, fn in configs:
            errs, mss = [], []
            for ex, enc_h in encs:
                pred, ms = fn(enc_h)
                errs.append(error_rate(ex["clean_text"], pred, "Korean"))
                mss.append(ms)
            print(f"  {cname:34s} | ERR={sum(errs)/len(errs):.4f} | dec={sum(mss)/len(mss):5.1f}ms", flush=True)


if __name__ == "__main__":
    main()
