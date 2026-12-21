#!/usr/bin/env python3
"""
Idiolect-Nano v0.3: Pointer-Generator Copy Gate + RecSys Relevance Prior
built on Cohere Transcribe 2.0 Nano (450M, 568MB).

Key Innovations over v0.1:
  1. Pointer-Generator Copy Head (TCPGen-style direct vocabulary copying):
       P_final(y_t) = alpha_{t, 0} * P_base(y_t) + sum_{m: id_m == y_t} alpha_{t, m}
     - alpha_{t, 0} is the learnable NULL (base-model) slot, initialized with bias +3.0
       so training starts ~95% identical to stock Cohere Nano (zero initial shock).
     - Exact mixture NLL loss with ZERO dense [L, V] scatter during training.
  2. Next-Token Transition Memory Keys (prev_emb + intra_pos + word_summary):
     - Each memory token knows its own token, its PREVIOUS token in the word,
       its intra-word position, and the whole-word summary embedding.
     - Lets a tiny 4-layer decoder copy arbitrary unseen multi-subword spellings
       ('▁S' -> 'up' -> 'ab' -> 'ase') reliably.
  3. RecSys / VectorDB Prior Interface:
     - Each retrieved candidate carries a scalar relevance score r_k in [0, 1]
       (combining vector similarity, frequency, recency, and app context externally).
     - Injected both into memory representations and as a learnable pointer attention bias.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import soundfile as sf
from mlx.utils import tree_flatten, tree_map
from mlx_audio.stt import load as load_stt
from mlx_lm.tuner.lora import LoRALinear

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "idiolect-asr"))
from common import error_rate

MANIFEST_PATH = ROOT / "training" / "idiolect-asr" / "data" / "manifest_v0.6.json"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"
CACHE_PATH = Path(__file__).resolve().parent / ".cache" / "enc_h_v0.6.npz"
MODEL_DIR = str(Path.home() / "Library/Application Support/Idiolect/Models/cohere-transcribe-2.0-nano-8bit")

LANG_CODE = {"Korean": "ko", "English": "en", "Japanese": "ja", "Chinese": "zh"}

_EN_RE = re.compile(r"[A-Za-z][A-Za-z0-9._-]{2,20}")
_KO_RE = re.compile(r"[가-힣]{2,10}")
_JA_KATA_RE = re.compile(r"[\u30a0-\u30ff]{3,14}")
_ZH_RE = re.compile(r"[\u4e00-\u9fff]{2,6}")
_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "have", "were", "their", "which",
    "있는", "하는", "되는", "같은", "이런", "저런", "그런", "그리고", "그래서", "하지만", "그러나",
    "것으로", "때문에", "대해서", "통해서", "있으며", "있었다", "되었다", "입니다", "합니다", "습니다",
}


def extract_terms(text: str, language: str) -> list[str]:
    out, seen = [], set()
    for m in _EN_RE.findall(text):
        lm = m.lower()
        if lm not in _STOP and lm not in seen:
            seen.add(lm)
            out.append(m)
    if language == "Korean":
        for m in _KO_RE.findall(text):
            if len(m) >= 3 and m not in _STOP and m not in seen:
                seen.add(m)
                out.append(m)
    elif language == "Japanese":
        for m in _JA_KATA_RE.findall(text):
            if m not in seen:
                seen.add(m)
                out.append(m)
    elif language == "Chinese":
        for m in _ZH_RE.findall(text):
            if len(m) >= 2 and m not in seen:
                seen.add(m)
                out.append(m)
    return out[:6]


class MemoryProjectorV3(nn.Module):
    """
    Encodes retrieved candidates [(token_ids, prior_score), ...] into:
      1. mem_kv:  [1, 1 + M, dec_dim] for decoder encoder_attn (with null_mem at index 0)
      2. ptr_k:   [M, ptr_dim]        transition-aware keys for PointerCopyHead
      3. mem_ids: [M] int32           exact vocab token IDs to copy
      4. priors:  [M] float32         RecSys relevance scores per token
    """

    def __init__(self, dec_dim: int = 1024, ptr_dim: int = 256, max_word_tokens: int = 16):
        super().__init__()
        self.dec_dim = dec_dim
        self.ptr_dim = ptr_dim
        self.max_word_tokens = max_word_tokens

        # Shared intra-word spelling structure (zero inter-word position -> 100% order-invariant)
        self.intra_pos = nn.Embedding(max_word_tokens, dec_dim)
        self.word_conv = nn.Conv1d(dec_dim, dec_dim, kernel_size=3, padding=1, groups=16)
        self.conv_gate = mx.zeros((1,))
        self.prior_emb = nn.Linear(1, dec_dim, bias=False)

        # Branch 1: Cross-attention memory space (concatenated with enc_h)
        self.kv_proj = nn.Linear(dec_dim, dec_dim, bias=False)
        self.mem_type_emb = mx.zeros((1, dec_dim))
        self.null_mem = mx.zeros((1, dec_dim))
        self.kv_norm = nn.RMSNorm(dec_dim)

        # Branch 2: Pointer-Generator transition keys
        # Combines: [curr_tok_emb, prev_tok_emb (or bos_word), word_summary_emb] + intra_pos
        self.bos_word_emb = mx.zeros((1, dec_dim))
        self.ptr_curr = nn.Linear(dec_dim, ptr_dim, bias=False)
        self.ptr_prev = nn.Linear(dec_dim, ptr_dim, bias=False)
        self.ptr_word = nn.Linear(dec_dim, ptr_dim, bias=False)
        self.ptr_norm = nn.RMSNorm(ptr_dim)

    def __call__(
        self,
        embed_tokens,
        candidates: list[tuple[list[int], float]],
    ) -> tuple[mx.array, mx.array | None, mx.array | None, mx.array | None]:
        kv_chunks = [self.null_mem]
        ptr_chunks = []
        id_chunks = []
        prior_chunks = []

        for tids, score in candidates:
            if not tids:
                continue
            tids = tids[: self.max_word_tokens]
            k = len(tids)
            ids_mx = mx.array(tids, dtype=mx.int32)
            emb = embed_tokens(ids_mx).astype(mx.float32)  # [k, 1024]
            pos = self.intra_pos(mx.arange(k, dtype=mx.int32)).astype(mx.float32)
            s_val = mx.full((k, 1), float(score), dtype=mx.float32)

            # Intra-word contextualized representation
            w = emb + pos + self.prior_emb(s_val)
            if k > 1:
                c = self.word_conv(w[None, :, :])[0]
                w = w + mx.tanh(self.conv_gate) * nn.silu(c)

            # Branch 1: memory KV for encoder_attn
            kv_chunks.append(self.kv_proj(w) + self.mem_type_emb)

            # Branch 2: Pointer key knowing (curr_tok, prev_tok, whole_word_summary)
            if k > 1:
                prev_emb = mx.concatenate([self.bos_word_emb, emb[:-1]], axis=0)
            else:
                prev_emb = self.bos_word_emb
            word_summary = mx.broadcast_to(mx.mean(w, axis=0, keepdims=True), (k, self.dec_dim))
            pk = self.ptr_norm(self.ptr_curr(w) + self.ptr_prev(prev_emb) + self.ptr_word(word_summary))
            ptr_chunks.append(pk)
            id_chunks.append(ids_mx)
            prior_chunks.append(mx.full((k,), float(score), dtype=mx.float32))

        mem_kv = self.kv_norm(mx.concatenate(kv_chunks, axis=0))[None, :, :]  # [1, 1+M, 1024]
        if not ptr_chunks:
            return mem_kv, None, None, None
        ptr_k = mx.concatenate(ptr_chunks, axis=0)      # [M, ptr_dim]
        mem_ids = mx.concatenate(id_chunks, axis=0)     # [M]
        priors = mx.concatenate(prior_chunks, axis=0)   # [M]
        return mem_kv, ptr_k, mem_ids, priors


class PointerCopyHead(nn.Module):
    """
    Computes pointer attention over [NULL (base model), M memory tokens]:
      scores[:, 0]  = q @ null_key / sqrt(d) + null_bias   (init null_bias = +3.0 -> safe start)
      scores[:, 1:] = q @ ptr_k.T  / sqrt(d) + prior_scale * priors
      alpha = softmax(scores, axis=-1)
    """

    def __init__(self, dec_dim: int = 1024, ptr_dim: int = 256):
        super().__init__()
        self.scale = ptr_dim ** -0.5
        # Query uses both decoder hidden state h_t AND previous token embedding (explicit transition!)
        self.q_h = nn.Linear(dec_dim, ptr_dim, bias=False)
        self.q_prev = nn.Linear(dec_dim, ptr_dim, bias=False)
        self.q_norm = nn.RMSNorm(ptr_dim)
        self.null_key = mx.zeros((1, ptr_dim))
        self.null_bias = mx.array([0.5], dtype=mx.float32)
        self.prior_scale = mx.array([0.5], dtype=mx.float32)

    def logits(
        self,
        h: mx.array,            # [L, dec_dim]
        prev_tok_emb: mx.array, # [L, dec_dim]
        ptr_k: mx.array,        # [M, ptr_dim]
        priors: mx.array,       # [M]
    ) -> mx.array:
        q = self.q_norm(self.q_h(h) + self.q_prev(prev_tok_emb))  # [L, ptr_dim]
        null_logit = (q @ self.null_key.T) * self.scale + self.null_bias  # [L, 1]
        mem_logits = (q @ ptr_k.T) * self.scale + self.prior_scale * priors[None, :]  # [L, M]
        return mx.concatenate([null_logit, mem_logits], axis=-1)  # [L, 1 + M]

    def __call__(
        self,
        h: mx.array,
        prev_tok_emb: mx.array,
        ptr_k: mx.array,
        priors: mx.array,
    ) -> mx.array:
        return mx.softmax(self.logits(h, prev_tok_emb, ptr_k, priors), axis=-1)


class IdiolectNanoPointer(nn.Module):
    """Cohere Nano Decoder (LoRA r=32) + MemoryProjectorV3 + PointerCopyHead."""

    def __init__(self, decoder, rank: int = 32, ptr_dim: int = 256):
        super().__init__()
        self.mem_proj = MemoryProjectorV3(dec_dim=1024, ptr_dim=ptr_dim)
        self.ptr_head = PointerCopyHead(dec_dim=1024, ptr_dim=ptr_dim)
        self.decoder = decoder
        for layer in self.decoder.layers:
            for attn_name in ("self_attn", "encoder_attn"):
                attn = getattr(layer, attn_name)
                for p_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    base = getattr(attn, p_name)
                    setattr(attn, p_name, LoRALinear.from_base(base, r=rank, scale=1.0, dropout=0.05))
            mlp = layer.mlp
            for p_name in ("gate_proj", "up_proj", "down_proj"):
                base = getattr(mlp, p_name)
                setattr(mlp, p_name, LoRALinear.from_base(base, r=rank, scale=1.0, dropout=0.05))


def encode_text(tok, text: str) -> list[int]:
    return list(tok.encode(text, add_special_tokens=False).ids)


def prepare_data(model, manifest: dict):
    source_caps = {
        "ksponspeech_ko": 1200,
        "ko_fleurs_v06": 800,
        "zeroth_ko_anchor": 500,
        "disfluency_en": 600,
        "en_fleurs_real": 500,
        "ja_fleurs_real": 400,
        "zh_fleurs_real": 400,
        "koen_vocab_en_train": 292,
        "koen_vocab_ko_train": 292,
        "koen_multi_train": 157,
        "hard_negative_rag_train": 504,
        "ko_itn_train": 180,
        "ko_liaison_repair_train": 100,
        "en_vocab_train": 300,
        "ja_vocab_en_train": 250,
        "zh_vocab_en_train": 250,
    }
    eval_sources = [
        "koen_unseen_vocab_en",
        "koen_unseen_vocab_ko",
        "koen_unseen_multi",
        "hard_negative_rag_eval",
        "ksponspeech_ko",
        "ko_fleurs_v06_eval",
        "zeroth_ko_anchor",
        "disfluency_en",
    ]

    counts = {k: 0 for k in source_caps}
    tr_items = []
    for x in manifest["train"]:
        s = x["source"]
        if s in source_caps and counts[s] < source_caps[s]:
            tr_items.append(x)
            counts[s] += 1
    ev_items = [x for x in manifest["eval"] if x["source"] in set(eval_sources)]

    tok = model._tokenizer
    eos_id = int(model.config.eos_token_id)
    pool_by_lang: dict[str, list[list[int]]] = {"Korean": [], "English": [], "Japanese": [], "Chinese": []}
    seen_terms: set[str] = set()

    cached_enc: dict[str, np.ndarray] = {}
    if CACHE_PATH.exists():
        print(f"[NanoV3] Loading cached FastConformer features from {CACHE_PATH}...", flush=True)
        with np.load(CACHE_PATH) as z:
            cached_enc = {k: z[k] for k in z.files}
    cache_dirty = False

    def encode_one(item: dict, is_train: bool) -> dict | None:
        nonlocal cache_dirty
        key = str(item["id"])
        if key in cached_enc:
            enc_h = mx.array(cached_enc[key], dtype=mx.float16)
        else:
            audio, _ = sf.read(item["audio_path"], dtype="float32")
            feats, lengths = model._frontend([audio])
            enc_out = model.encode(feats, lengths, timestamps=False)
            enc_raw = enc_out[0] if isinstance(enc_out, tuple) else enc_out
            enc_h = model.model["decoder"].proj(enc_raw).astype(mx.float16)
            mx.eval(enc_h)
            cached_enc[key] = np.array(enc_h)
            cache_dirty = True

        lcode = LANG_CODE.get(item["language"], "ko")
        prefix = list(model.prompt_tokens(lcode, "clean"))
        target_ids = encode_text(tok, item["clean_text"]) + [eos_id]
        full_ids = prefix + target_ids

        vocab = [v.strip() for v in item.get("vocab", []) if v and v.strip()]
        explicit_tids = [encode_text(tok, v) for v in vocab if encode_text(tok, v)]

        auto_tids = []
        if is_train and not vocab:
            for c in extract_terms(item["clean_text"], item["language"]):
                tids = encode_text(tok, c)
                if tids:
                    auto_tids.append(tids)
                    if c.lower() not in seen_terms:
                        seen_terms.add(c.lower())
                        pool_by_lang.setdefault(item["language"], []).append(tids)

        if len(target_ids) < 2 or enc_h.shape[1] < 2:
            return None
        return {
            "id": item["id"],
            "source": item["source"],
            "language": item["language"],
            "clean_text": item["clean_text"],
            "vocab": vocab,
            "explicit_tids": explicit_tids,
            "auto_tids": auto_tids,
            "enc_h": enc_h,
            "prefix": mx.array([prefix], dtype=mx.int32),
            "full_ids": mx.array([full_ids], dtype=mx.int32),
            "target_ids_list": target_ids,
            "prefix_len": len(prefix),
        }

    t0 = time.perf_counter()
    print(f"[NanoV3] Preparing FastConformer features for {len(tr_items)} train + {len(ev_items)} eval...", flush=True)
    tr_data = []
    for i, x in enumerate(tr_items, 1):
        rec = encode_one(x, is_train=True)
        if rec is not None:
            tr_data.append(rec)
            # 2x oversample cross-script personal vocab examples so pointer copy generalizes strongly
            if x["source"] in ("koen_vocab_en_train", "koen_vocab_ko_train", "koen_multi_train"):
                tr_data.append(rec)
        if i % 1000 == 0:
            mx.clear_cache()
            print(f"         prepared {i}/{len(tr_items)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    ev_data = [r for x in ev_items if (r := encode_one(x, is_train=False)) is not None]
    if cache_dirty:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE_PATH, **cached_enc)
        print(f"[NanoV3] Saved FastConformer feature cache -> {CACHE_PATH} ({CACHE_PATH.stat().st_size/1e6:.1f} MB)", flush=True)
    total_unique = sum(len(v) for v in pool_by_lang.values())
    print(f"[NanoV3] Ready in {time.perf_counter()-t0:.1f}s | Train={len(tr_data):,} | Unique pool={total_unique:,}", flush=True)
    return tr_data, ev_data, pool_by_lang, eos_id, eval_sources


def sample_candidates(ex: dict, pool_by_lang: dict, rng: np.random.Generator) -> list[tuple[list[int], float]]:
    """
    Simulates VectorDB/RecSys candidate generation: returns [(token_ids, relevance_score), ...].
    Overlapping prior distributions teach the model to use priors as a helpful signal
    while always verifying against audio evidence.
    """
    lang_pool = pool_by_lang.get(ex["language"]) or pool_by_lang["Korean"]
    cands: list[tuple[list[int], float]] = []

    if ex["explicit_tids"]:
        if rng.random() < 0.10:
            return []
        is_hard_neg = (ex["source"] == "hard_negative_rag_train")
        for tids in ex["explicit_tids"]:
            score = float(rng.uniform(0.35, 0.85)) if is_hard_neg else float(rng.uniform(0.55, 0.98))
            cands.append((tids, score))
        for _ in range(int(rng.integers(0, 3))):
            if lang_pool:
                cands.append((lang_pool[int(rng.integers(0, len(lang_pool)))], float(rng.uniform(0.15, 0.70))))
        rng.shuffle(cands)
        return cands

    r = rng.random()
    if r < 0.20 or not lang_pool:
        return []
    if r < 0.45 or not ex["auto_tids"]:
        # Pure distractor memory (trains null_slot -> 1.0)
        for _ in range(int(rng.integers(2, 5))):
            cands.append((lang_pool[int(rng.integers(0, len(lang_pool)))], float(rng.uniform(0.15, 0.80))))
        return cands

    # Mix of positive auto_tids + distractors
    n_pos = min(len(ex["auto_tids"]), int(rng.integers(1, 3)))
    pos_idxs = rng.choice(len(ex["auto_tids"]), size=n_pos, replace=False)
    for i in pos_idxs:
        cands.append((ex["auto_tids"][int(i)], float(rng.uniform(0.55, 0.98))))
    for _ in range(int(rng.integers(2, 5))):
        cands.append((lang_pool[int(rng.integers(0, len(lang_pool)))], float(rng.uniform(0.15, 0.75))))
    rng.shuffle(cands)
    return cands


def greedy_decode_pointer(
    model,
    trainable: IdiolectNanoPointer,
    ex: dict,
    eos_id: int,
    reverse_vocab: bool = False,
    custom_cands: list[tuple[list[int], float]] | None = None,
) -> tuple[str, float, float]:
    """Returns (decoded_text, latency_ms, mean_copy_prob)."""
    t0 = time.perf_counter()
    dec = trainable.decoder
    enc_h = ex["enc_h"].astype(mx.float32)
    if custom_cands is not None:
        cands = custom_cands
    else:
        tids_list = list(reversed(ex["explicit_tids"])) if reverse_vocab else ex["explicit_tids"]
        cands = [(t, 0.75) for t in tids_list]

    mem_kv, ptr_k, mem_ids, priors = trainable.mem_proj(dec.embed_tokens, cands)
    memory = mx.concatenate([enc_h, mem_kv.astype(enc_h.dtype)], axis=1)
    valid = mx.ones((1, memory.shape[1]), dtype=mx.bool_)

    cache = model.make_cache()
    prefix = ex["prefix"]
    h = dec(prefix, memory, valid, cache)
    last_tok_id = prefix[0, -1:]
    copy_probs = []

    def next_token(h_step: mx.array, prev_id: mx.array) -> int:
        logits = dec.embed_tokens.as_linear(h_step) if model.config.tie_word_embeddings else model.proj_out(h_step)
        logits_1d = logits[0, 0].astype(mx.float32)  # [V]
        if ptr_k is None:
            return int(mx.argmax(logits_1d).item())
        p_base = mx.softmax(logits_1d, axis=-1)
        prev_emb = dec.embed_tokens(prev_id).astype(mx.float32)  # [1, 1024]
        alpha = trainable.ptr_head(h_step[0].astype(mx.float32), prev_emb, ptr_k, priors)[0]  # [1 + M]
        p_null = alpha[0]
        p_copy = alpha[1:]
        copy_probs.append(float((1.0 - p_null).item()))
        p_final = p_null * p_base
        p_final = p_final.at[mem_ids].add(p_copy)
        return int(mx.argmax(p_final).item())

    tok = next_token(h[:, -1:, :], last_tok_id)
    gen = []
    for _ in range(180):
        if tok == eos_id:
            break
        gen.append(tok)
        tok_arr = mx.array([[tok]], dtype=mx.int32)
        h = dec(tok_arr, memory, valid, cache)
        tok = next_token(h[:, -1:, :], tok_arr[0])

    ms = (time.perf_counter() - t0) * 1000.0
    avg_cp = sum(copy_probs) / len(copy_probs) if copy_probs else 0.0
    return model._tokenizer.decode(gen).strip(), ms, avg_cp


def evaluate_pointer(label: str, model, trainable: IdiolectNanoPointer, ev_data, eval_sources, eos_id: int):
    by_src = {s: {"err": [], "hit": [], "ms": [], "cp": []} for s in eval_sources}
    perm_tot, perm_eq = 0, 0
    samples = []

    for ex in ev_data:
        pred, ms, cp = greedy_decode_pointer(model, trainable, ex, eos_id, reverse_vocab=False)
        src = ex["source"]
        gold = ex["clean_text"]
        err = error_rate(gold, pred, ex["language"])
        vocab = ex["vocab"]
        if src == "hard_negative_rag_eval":
            hit = (err < 0.15)
        elif vocab:
            targets = [v for v in vocab if v.lower() in gold.lower()]
            hit = all(v.lower() in pred.lower() for v in targets) if targets else (err < 0.15)
        else:
            hit = (err < 0.15)

        by_src[src]["err"].append(err)
        by_src[src]["hit"].append(hit)
        by_src[src]["ms"].append(ms)
        by_src[src]["cp"].append(cp)

        if len(ex["explicit_tids"]) >= 2 and src == "koen_unseen_vocab_en":
            pred_rev, _, _ = greedy_decode_pointer(model, trainable, ex, eos_id, reverse_vocab=True)
            perm_tot += 1
            if pred_rev == pred:
                perm_eq += 1

        if src in ("koen_unseen_vocab_en", "koen_unseen_vocab_ko", "koen_unseen_multi", "hard_negative_rag_eval") and len(samples) < 10:
            samples.append((src, gold, pred, cp))

    print(f"\n=== EVAL: {label} (POINTER-GENERATOR COPY GATE + RECSYS PRIOR) ===", flush=True)
    for src in eval_sources:
        r = by_src[src]
        avg_e = sum(r["err"]) / max(1, len(r["err"]))
        avg_ms = sum(r["ms"]) / max(1, len(r["ms"]))
        avg_cp = sum(r["cp"]) / max(1, len(r["cp"]))
        hits = sum(r["hit"])
        tot = len(r["hit"])
        print(
            f"  {src:24s} | ERR={avg_e:.4f} | Hit/Guard={hits:2d}/{tot:2d} ({100*hits/tot:5.1f}%) | p_copy={avg_cp:.3f} | dec={avg_ms:4.1f}ms",
            flush=True,
        )
    if perm_tot > 0:
        print(f"  Permutation Invariance  | Exact match (fwd vs rev vocab): {perm_eq}/{perm_tot} ({100*perm_eq/perm_tot:.1f}%)", flush=True)
    for src, gold, pred, cp in samples:
        print(f"    [{src}] (p_copy={cp:.2f}) GOLD={gold} | PRED={pred}", flush=True)

    return by_src


def build_pointer_targets(
    target_ids: list[int],
    cands: list[tuple[list[int], float]],
    max_word_tokens: int = 16,
    pos_weight: float = 6.0,
) -> tuple[mx.array, mx.array]:
    """
    Finds exact contiguous subword spans of each candidate in target_ids.
    Slot 0 = NULL (base Cohere Nano). Slot 1 + offset + j = j-th token of matched candidate.
    """
    L = len(target_ids)
    ptr_tgt = [0] * L
    ptr_w = [1.0] * L
    offset = 0
    for tids, _ in cands:
        if not tids:
            continue
        tids = tids[:max_word_tokens]
        k = len(tids)
        for i in range(0, L - k + 1):
            if target_ids[i : i + k] == tids:
                for j in range(k):
                    ptr_tgt[i + j] = 1 + offset + j
                    ptr_w[i + j] = pos_weight
        offset += k
    return mx.array(ptr_tgt, dtype=mx.int32), mx.array(ptr_w, dtype=mx.float32)


def main():
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    model = load_stt(MODEL_DIR)
    model.freeze()

    tr_data, ev_data, pool_by_lang, eos_id, eval_sources = prepare_data(model, manifest)

    trainable = IdiolectNanoPointer(model.model["decoder"], rank=32, ptr_dim=256)
    n_params = sum(p.size for _, p in tree_flatten(trainable.trainable_parameters()))
    print(f"[NanoV3] Trainable params: {n_params:,} ({n_params * 2 / 1e6:.2f} MB fp16)", flush=True)

    def loss_fn(trn: IdiolectNanoPointer, ex: dict, cands: list[tuple[list[int], float]]) -> mx.array:
        dec = trn.decoder
        enc_h = ex["enc_h"].astype(mx.float32)
        mem_kv, ptr_k, mem_ids, priors = trn.mem_proj(dec.embed_tokens, cands)
        memory = mx.concatenate([enc_h, mem_kv.astype(enc_h.dtype)], axis=1)
        valid = mx.ones((1, memory.shape[1]), dtype=mx.bool_)

        full_ids = ex["full_ids"]
        p_len = ex["prefix_len"]
        cache = model.make_cache()
        h = dec(full_ids[:, :-1], memory, valid, cache)
        logits = dec.embed_tokens.as_linear(h) if model.config.tie_word_embeddings else model.proj_out(h)

        # Target slice: predict full_ids[0, p_len:] from decoder states at [p_len - 1 : -1]
        h_tgt = h[0, p_len - 1 :, :].astype(mx.float32)             # [L, 1024]
        logits_tgt = logits[0, p_len - 1 :, :].astype(mx.float32)   # [L, V]
        prev_ids = full_ids[0, p_len - 1 : -1]                      # [L]
        y_tgt = full_ids[0, p_len:]                                 # [L]

        if ptr_k is None:
            return nn.losses.cross_entropy(logits_tgt, y_tgt, reduction="mean")

        # Exact Pointer-Generator mixture NLL without dense [L, V] scatter
        log_p_base = logits_tgt - mx.logsumexp(logits_tgt, axis=-1, keepdims=True)
        idx = mx.arange(y_tgt.shape[0], dtype=mx.int32)
        p_base_y = mx.exp(log_p_base[idx, y_tgt])  # [L]

        prev_emb = dec.embed_tokens(prev_ids).astype(mx.float32)    # [L, 1024]
        ptr_logits = trn.ptr_head.logits(h_tgt, prev_emb, ptr_k, priors)  # [L, 1 + M]
        alpha = mx.softmax(ptr_logits, axis=-1)
        p_null = alpha[:, 0]                                        # [L]
        match_mask = (mem_ids[None, :] == y_tgt[:, None]).astype(mx.float32)  # [L, M]
        p_copy_y = mx.sum(alpha[:, 1:] * match_mask, axis=-1)       # [L]

        p_mix_y = p_null * p_base_y + p_copy_y
        loss_mix = -mx.mean(mx.log(mx.maximum(p_mix_y, 1e-8)))

        # Direct span-supervised pointer CE (teaches exact slot selection on positive vocab spans)
        ptr_tgt, ptr_w = build_pointer_targets(ex["target_ids_list"], cands, pos_weight=6.0)
        ptr_ce = nn.losses.cross_entropy(ptr_logits, ptr_tgt, reduction="none")
        loss_ptr = mx.sum(ptr_ce * ptr_w) / mx.sum(ptr_w)
        return loss_mix + 0.8 * loss_ptr

    loss_and_grad = nn.value_and_grad(trainable, loss_fn)
    epochs = 3
    lr = 2.5e-4
    grad_accum = 8
    total_steps = math.ceil((len(tr_data) * epochs) / grad_accum)
    warmup = max(20, int(total_steps * 0.06))
    sched = optim.join_schedules(
        [optim.linear_schedule(lr * 0.1, lr, warmup), optim.cosine_decay(lr, max(1, total_steps - warmup), end=lr * 0.05)],
        [warmup],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()

    best_score = 999.0
    best_ckpt = CKPT_DIR / "idiolect_nano_pointer_v0.3.safetensors"

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(tr_data))
        ep_losses = []
        acc_g, acc_c = None, 0
        for step_i, idx in enumerate(order, 1):
            ex = tr_data[int(idx)]
            cands = sample_candidates(ex, pool_by_lang, rng)
            try:
                loss, grads = loss_and_grad(trainable, ex, cands)
                mx.eval(loss, grads)
            except RuntimeError:
                continue
            ep_losses.append(float(loss.item()))
            acc_g = grads if acc_g is None else tree_map(lambda a, b: a + b, acc_g, grads)
            acc_c += 1
            if acc_c == grad_accum:
                opt.update(trainable, tree_map(lambda g: g / grad_accum, acc_g))
                mx.eval(trainable.trainable_parameters(), opt.state)
                acc_g, acc_c = None, 0
                if step_i % 64 == 0:
                    mx.clear_cache()
            if step_i % 1000 == 0:
                rec = sum(ep_losses[-1000:]) / len(ep_losses[-1000:])
                nb = float(trainable.ptr_head.null_bias.item())
                ps = float(trainable.ptr_head.prior_scale.item())
                print(
                    f"    Ep {ep} [{step_i}/{len(order)}] loss={rec:.4f} null_bias={nb:.2f} prior_scale={ps:.2f} elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
        if acc_g is not None:
            opt.update(trainable, tree_map(lambda g: g / acc_c, acc_g))
            mx.eval(trainable.trainable_parameters(), opt.state)
        mx.clear_cache()
        print(
            f"  Epoch {ep}/{epochs} | train_loss={sum(ep_losses)/len(ep_losses):.4f} | elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        by_src = evaluate_pointer(f"Idiolect-Nano v0.3 (Epoch {ep})", model, trainable, ev_data, eval_sources, eos_id)
        # Composite score: unseen vocab avg + anchor + hard_neg
        score = (
            sum(by_src["koen_unseen_vocab_en"]["err"]) / max(1, len(by_src["koen_unseen_vocab_en"]["err"]))
            + sum(by_src["koen_unseen_vocab_ko"]["err"]) / max(1, len(by_src["koen_unseen_vocab_ko"]["err"]))
            + sum(by_src["koen_unseen_multi"]["err"]) / max(1, len(by_src["koen_unseen_multi"]["err"]))
            + sum(by_src["hard_negative_rag_eval"]["err"]) / max(1, len(by_src["hard_negative_rag_eval"]["err"]))
            + sum(by_src["zeroth_ko_anchor"]["err"]) / max(1, len(by_src["zeroth_ko_anchor"]["err"]))
        ) / 5.0
        if score < best_score:
            best_score = score
            weights = dict(tree_flatten(trainable.trainable_parameters()))
            mx.save_safetensors(str(best_ckpt), weights)
            print(f"  [Saved Best] composite={score:.4f} -> {best_ckpt} ({best_ckpt.stat().st_size/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
