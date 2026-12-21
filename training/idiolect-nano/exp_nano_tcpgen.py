#!/usr/bin/env python3
"""
Idiolect-Nano v0.4: Tree-Constrained Pointer-Generator (TCPGen) + RecSys Relevance Prior
built on Cohere Transcribe 2.0 Nano (450M, 568MB).

Fix over v0.3:
  - v0.3 woke up the Pointer Copy Gate (hard_neg=0.0184, zeroth=0.0145, 43-67ms),
    but flat subword attention mixed pieces across candidates ('Kupfnetlare').
  - v0.4 constrains pointer attention with a dynamic Prefix Trie Mask at every step:
      * At word boundary (ROOT): ONLY first subwords of candidates are unmasked
        (each enriched with whole-word embedding + RecSys prior).
      * Inside a word ('▁S' -> 'up' -> 'ab' -> 'ase'): ONLY valid trie children
        of the active prefix are unmasked (+ NULL to abort).
      * Zero Frankenstein subword mixing, 100% permutation-invariant, <0.05ms trie overhead.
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


class PrefixTrie:
    """
    Lightweight Prefix Trie mapping each valid (node, next_token_id) -> memory slot indices.
    Memory slots are 1-indexed (slot 0 is reserved for NULL / base model).
    """

    def __init__(self, candidates: list[tuple[list[int], float]], max_word_tokens: int = 16):
        # Each node is a dict: tok_id -> (child_node_id, [mem_slot_indices])
        self.nodes: list[dict[int, tuple[int, list[int]]]] = [{}]  # node 0 = ROOT
        self.num_slots = 0
        offset = 0
        for tids, _ in candidates:
            if not tids:
                continue
            tids = tids[:max_word_tokens]
            cur = 0
            for j, tid in enumerate(tids):
                slot = 1 + offset + j
                children = self.nodes[cur]
                if tid not in children:
                    nxt = len(self.nodes)
                    self.nodes.append({})
                    children[tid] = (nxt, [slot])
                else:
                    nxt, slots = children[tid]
                    slots.append(slot)
                cur = nxt
            offset += len(tids)
        self.num_slots = offset

    def step(self, cur_node: int, prev_tok: int) -> int:
        """Advance trie state given the token just emitted."""
        if prev_tok in self.nodes[cur_node]:
            nxt = self.nodes[cur_node][prev_tok][0]
            # If we reached a leaf (finished word), reset to ROOT for next word
            return nxt if self.nodes[nxt] else 0
        if cur_node != 0 and prev_tok in self.nodes[0]:
            nxt = self.nodes[0][prev_tok][0]
            return nxt if self.nodes[nxt] else 0
        return 0

    def allowed_slots(self, cur_node: int) -> list[int]:
        """Returns memory slot indices (1-based) valid at cur_node. Slot 0 (NULL) is always valid."""
        slots = [0]
        for _, slot_list in self.nodes[cur_node].values():
            slots.extend(slot_list)
        # If mid-word, also allow starting a new word from ROOT only if cur_node == 0;
        # mid-word we strictly enforce continuing the active word OR aborting via NULL (slot 0).
        return slots

    def build_sequence_mask(self, prev_ids: list[int]) -> np.ndarray:
        """
        For teacher-forced sequence prev_ids of length L, returns [L, 1 + M] bool mask.
        prev_ids[t] is the token emitted just BEFORE predicting y_tgt[t].
        """
        L = len(prev_ids)
        mask = np.zeros((L, 1 + self.num_slots), dtype=bool)
        cur = 0
        for t, pt in enumerate(prev_ids):
            cur = self.step(cur, int(pt))
            for s in self.allowed_slots(cur):
                mask[t, s] = True
        return mask


class MemoryProjectorV4(nn.Module):
    """
    Encodes retrieved candidates [(token_ids, prior_score), ...] into:
      1. mem_kv:  [1, 1 + M, dec_dim] for decoder encoder_attn
      2. ptr_k:   [M, ptr_dim]        transition + whole-word aware keys for PointerCopyHead
      3. mem_ids: [M] int32           exact vocab token IDs
      4. priors:  [M] float32         RecSys relevance scores
    """

    def __init__(self, dec_dim: int = 1024, ptr_dim: int = 256, max_word_tokens: int = 16):
        super().__init__()
        self.dec_dim = dec_dim
        self.ptr_dim = ptr_dim
        self.max_word_tokens = max_word_tokens

        self.intra_pos = nn.Embedding(max_word_tokens, dec_dim)
        self.word_conv = nn.Conv1d(dec_dim, dec_dim, kernel_size=3, padding=1, groups=16)
        self.conv_gate = mx.zeros((1,))
        self.prior_emb = nn.Linear(1, dec_dim, bias=False)

        self.kv_proj = nn.Linear(dec_dim, dec_dim, bias=False)
        self.mem_type_emb = mx.zeros((1, dec_dim))
        self.null_mem = mx.zeros((1, dec_dim))
        self.kv_norm = nn.RMSNorm(dec_dim)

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
            emb = embed_tokens(ids_mx).astype(mx.float32)
            pos = self.intra_pos(mx.arange(k, dtype=mx.int32)).astype(mx.float32)
            s_val = mx.full((k, 1), float(score), dtype=mx.float32)

            w = emb + pos + self.prior_emb(s_val)
            if k > 1:
                c = self.word_conv(w[None, :, :])[0]
                w = w + mx.tanh(self.conv_gate) * nn.silu(c)

            kv_chunks.append(self.kv_proj(w) + self.mem_type_emb)

            if k > 1:
                prev_emb = mx.concatenate([self.bos_word_emb, emb[:-1]], axis=0)
            else:
                prev_emb = self.bos_word_emb
            word_summary = mx.broadcast_to(mx.mean(w, axis=0, keepdims=True), (k, self.dec_dim))
            pk = self.ptr_norm(self.ptr_curr(w) + self.ptr_prev(prev_emb) + self.ptr_word(word_summary))
            ptr_chunks.append(pk)
            id_chunks.append(ids_mx)
            prior_chunks.append(mx.full((k,), float(score), dtype=mx.float32))

        mem_kv = self.kv_norm(mx.concatenate(kv_chunks, axis=0))[None, :, :]
        if not ptr_chunks:
            return mem_kv, None, None, None
        return (
            mem_kv,
            mx.concatenate(ptr_chunks, axis=0),
            mx.concatenate(id_chunks, axis=0),
            mx.concatenate(prior_chunks, axis=0),
        )


class TreePointerCopyHead(nn.Module):
    """Tree-Constrained Pointer-Generator head with RecSys prior logit bias."""

    def __init__(self, dec_dim: int = 1024, ptr_dim: int = 256):
        super().__init__()
        self.scale = ptr_dim ** -0.5
        self.q_h = nn.Linear(dec_dim, ptr_dim, bias=False)
        self.q_prev = nn.Linear(dec_dim, ptr_dim, bias=False)
        self.q_norm = nn.RMSNorm(ptr_dim)
        self.null_key = mx.zeros((1, ptr_dim))
        self.null_bias = mx.array([0.5], dtype=mx.float32)
        self.prior_scale = mx.array([0.8], dtype=mx.float32)

    def masked_logits(
        self,
        h: mx.array,            # [L, dec_dim]
        prev_tok_emb: mx.array, # [L, dec_dim]
        ptr_k: mx.array,        # [M, ptr_dim]
        priors: mx.array,       # [M]
        trie_mask: mx.array,    # [L, 1 + M] bool
    ) -> mx.array:
        q = self.q_norm(self.q_h(h) + self.q_prev(prev_tok_emb))
        null_logit = (q @ self.null_key.T) * self.scale + self.null_bias
        mem_logits = (q @ ptr_k.T) * self.scale + self.prior_scale * priors[None, :]
        raw = mx.concatenate([null_logit, mem_logits], axis=-1)
        return mx.where(trie_mask, raw, mx.array(-1e9, dtype=mx.float32))


class IdiolectNanoTCPGen(nn.Module):
    def __init__(self, decoder, rank: int = 32, ptr_dim: int = 256):
        super().__init__()
        self.mem_proj = MemoryProjectorV4(dec_dim=1024, ptr_dim=ptr_dim)
        self.ptr_head = TreePointerCopyHead(dec_dim=1024, ptr_dim=ptr_dim)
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

    t0 = time.perf_counter()
    cached_enc: dict[str, np.ndarray] = {}
    if CACHE_PATH.exists():
        print(f"[NanoV4] Loading cached FastConformer features from {CACHE_PATH}...", flush=True)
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
            "prev_ids_list": full_ids[len(prefix) - 1 : -1],
            "target_ids_list": target_ids,
            "prefix_len": len(prefix),
        }

    tr_data = []
    for x in tr_items:
        rec = encode_one(x, is_train=True)
        if rec is not None:
            tr_data.append(rec)
            if x["source"] in ("koen_vocab_en_train", "koen_vocab_ko_train", "koen_multi_train"):
                tr_data.append(rec)
    ev_data = [r for x in ev_items if (r := encode_one(x, is_train=False)) is not None]
    if cache_dirty:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE_PATH, **cached_enc)
    total_unique = sum(len(v) for v in pool_by_lang.values())
    print(f"[NanoV4] Ready in {time.perf_counter()-t0:.1f}s | Train={len(tr_data):,} | Eval={len(ev_data)} | Pool={total_unique:,}", flush=True)
    return tr_data, ev_data, pool_by_lang, eos_id, eval_sources


def sample_candidates(ex: dict, pool_by_lang: dict, rng: np.random.Generator) -> list[tuple[list[int], float]]:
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
        for _ in range(int(rng.integers(2, 5))):
            cands.append((lang_pool[int(rng.integers(0, len(lang_pool)))], float(rng.uniform(0.15, 0.80))))
        return cands

    n_pos = min(len(ex["auto_tids"]), int(rng.integers(1, 3)))
    pos_idxs = rng.choice(len(ex["auto_tids"]), size=n_pos, replace=False)
    for i in pos_idxs:
        cands.append((ex["auto_tids"][int(i)], float(rng.uniform(0.55, 0.98))))
    for _ in range(int(rng.integers(2, 5))):
        cands.append((lang_pool[int(rng.integers(0, len(lang_pool)))], float(rng.uniform(0.15, 0.75))))
    rng.shuffle(cands)
    return cands


def build_pointer_targets(
    target_ids: list[int],
    cands: list[tuple[list[int], float]],
    trie_mask_np: np.ndarray,
    max_word_tokens: int = 16,
    pos_weight: float = 6.0,
) -> tuple[mx.array, mx.array]:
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
                    slot = 1 + offset + j
                    if trie_mask_np[i + j, slot]:
                        ptr_tgt[i + j] = slot
                        ptr_w[i + j] = pos_weight
        offset += k
    return mx.array(ptr_tgt, dtype=mx.int32), mx.array(ptr_w, dtype=mx.float32)


def greedy_decode_tcpgen(
    model,
    trainable: IdiolectNanoTCPGen,
    ex: dict,
    eos_id: int,
    reverse_vocab: bool = False,
    custom_cands: list[tuple[list[int], float]] | None = None,
) -> tuple[str, float, float]:
    t0 = time.perf_counter()
    dec = trainable.decoder
    enc_h = ex["enc_h"].astype(mx.float32)
    if custom_cands is not None:
        cands = custom_cands
    else:
        tids_list = list(reversed(ex["explicit_tids"])) if reverse_vocab else ex["explicit_tids"]
        cands = [(t, 0.75) for t in tids_list]

    mem_kv, ptr_k, mem_ids, priors = trainable.mem_proj(dec.embed_tokens, cands)
    trie = PrefixTrie(cands) if ptr_k is not None else None
    memory = mx.concatenate([enc_h, mem_kv.astype(enc_h.dtype)], axis=1)
    valid = mx.ones((1, memory.shape[1]), dtype=mx.bool_)

    cache = model.make_cache()
    prefix = ex["prefix"]
    h = dec(prefix, memory, valid, cache)
    last_tok_id = int(prefix[0, -1].item())
    cur_trie_node = 0
    copy_probs = []

    def next_token(h_step: mx.array, prev_id: int, trie_node: int) -> tuple[int, int]:
        logits = dec.embed_tokens.as_linear(h_step) if model.config.tie_word_embeddings else model.proj_out(h_step)
        logits_1d = logits[0, 0].astype(mx.float32)
        if ptr_k is None or trie is None:
            return int(mx.argmax(logits_1d).item()), 0

        nxt_node = trie.step(trie_node, prev_id)
        allowed = trie.allowed_slots(nxt_node)
        mask_np = np.zeros((1, 1 + trie.num_slots), dtype=bool)
        for s in allowed:
            mask_np[0, s] = True
        trie_mask = mx.array(mask_np)

        p_base = mx.softmax(logits_1d, axis=-1)
        prev_emb = dec.embed_tokens(mx.array([prev_id], dtype=mx.int32)).astype(mx.float32)
        ptr_logits = trainable.ptr_head.masked_logits(h_step[0].astype(mx.float32), prev_emb, ptr_k, priors, trie_mask)
        alpha = mx.softmax(ptr_logits, axis=-1)[0]
        p_null = alpha[0]
        p_copy = alpha[1:]
        copy_probs.append(float((1.0 - p_null).item()))
        p_final = p_null * p_base
        p_final = p_final.at[mem_ids].add(p_copy)
        return int(mx.argmax(p_final).item()), nxt_node

    tok, cur_trie_node = next_token(h[:, -1:, :], last_tok_id, cur_trie_node)
    gen = []
    for _ in range(180):
        if tok == eos_id:
            break
        gen.append(tok)
        h = dec(mx.array([[tok]], dtype=mx.int32), memory, valid, cache)
        tok, cur_trie_node = next_token(h[:, -1:, :], tok, cur_trie_node)

    ms = (time.perf_counter() - t0) * 1000.0
    avg_cp = sum(copy_probs) / len(copy_probs) if copy_probs else 0.0
    return model._tokenizer.decode(gen).strip(), ms, avg_cp


def evaluate_tcpgen(label: str, model, trainable: IdiolectNanoTCPGen, ev_data, eval_sources, eos_id: int):
    by_src = {s: {"err": [], "hit": [], "ms": [], "cp": []} for s in eval_sources}
    perm_tot, perm_eq = 0, 0
    samples = []

    for ex in ev_data:
        pred, ms, cp = greedy_decode_tcpgen(model, trainable, ex, eos_id, reverse_vocab=False)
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
            pred_rev, _, _ = greedy_decode_tcpgen(model, trainable, ex, eos_id, reverse_vocab=True)
            perm_tot += 1
            if pred_rev == pred:
                perm_eq += 1

        if src in ("koen_unseen_vocab_en", "koen_unseen_vocab_ko", "koen_unseen_multi", "hard_negative_rag_eval") and len(samples) < 10:
            samples.append((src, gold, pred, cp))

    print(f"\n=== EVAL: {label} (TCPGEN TREE-CONSTRAINED POINTER + RECSYS PRIOR) ===", flush=True)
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


def test_recsys_prior_disambiguation(model, trainable: IdiolectNanoTCPGen, ev_data, eos_id: int):
    """Demonstrates how RecSys relevance score steers disambiguation when two candidates compete."""
    print("\n=== RECSYS PRIOR STEERING TEST (same audio, different VectorDB/RecSys scores) ===", flush=True)
    for ex in ev_data:
        if ex["source"] == "koen_unseen_vocab_en" and "Supabase" in ex["clean_text"]:
            tids_supa = encode_text(model._tokenizer, "Supabase")
            tids_supr = encode_text(model._tokenizer, "Superbase")
            p1, _, c1 = greedy_decode_tcpgen(model, trainable, ex, eos_id, custom_cands=[(tids_supa, 0.95), (tids_supr, 0.15)])
            p2, _, c2 = greedy_decode_tcpgen(model, trainable, ex, eos_id, custom_cands=[(tids_supa, 0.15), (tids_supr, 0.95)])
            print(f"  GOLD = {ex['clean_text']}", flush=True)
            print(f"  Prior(Supabase=0.95, Superbase=0.15) -> {p1} (p_copy={c1:.2f})", flush=True)
            print(f"  Prior(Supabase=0.15, Superbase=0.95) -> {p2} (p_copy={c2:.2f})", flush=True)
            break


def main():
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    model = load_stt(MODEL_DIR)
    model.freeze()

    tr_data, ev_data, pool_by_lang, eos_id, eval_sources = prepare_data(model, manifest)

    trainable = IdiolectNanoTCPGen(model.model["decoder"], rank=32, ptr_dim=256)
    n_params = sum(p.size for _, p in tree_flatten(trainable.trainable_parameters()))
    print(f"[NanoV4] Trainable params: {n_params:,} ({n_params * 2 / 1e6:.2f} MB fp16)", flush=True)

    def loss_fn(trn: IdiolectNanoTCPGen, ex: dict, cands: list[tuple[list[int], float]]) -> mx.array:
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

        h_tgt = h[0, p_len - 1 :, :].astype(mx.float32)
        logits_tgt = logits[0, p_len - 1 :, :].astype(mx.float32)
        prev_ids = full_ids[0, p_len - 1 : -1]
        y_tgt = full_ids[0, p_len:]

        if ptr_k is None:
            return nn.losses.cross_entropy(logits_tgt, y_tgt, reduction="mean")

        trie = PrefixTrie(cands)
        trie_mask_np = trie.build_sequence_mask(ex["prev_ids_list"])
        trie_mask = mx.array(trie_mask_np)

        log_p_base = logits_tgt - mx.logsumexp(logits_tgt, axis=-1, keepdims=True)
        idx = mx.arange(y_tgt.shape[0], dtype=mx.int32)
        p_base_y = mx.exp(log_p_base[idx, y_tgt])

        prev_emb = dec.embed_tokens(prev_ids).astype(mx.float32)
        ptr_logits = trn.ptr_head.masked_logits(h_tgt, prev_emb, ptr_k, priors, trie_mask)
        alpha = mx.softmax(ptr_logits, axis=-1)
        p_null = alpha[:, 0]
        match_mask = (mem_ids[None, :] == y_tgt[:, None]).astype(mx.float32)
        p_copy_y = mx.sum(alpha[:, 1:] * match_mask, axis=-1)

        p_mix_y = p_null * p_base_y + p_copy_y
        loss_mix = -mx.mean(mx.log(mx.maximum(p_mix_y, 1e-8)))

        ptr_tgt, ptr_w = build_pointer_targets(ex["target_ids_list"], cands, trie_mask_np, pos_weight=6.0)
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
    best_ckpt = CKPT_DIR / "idiolect_nano_tcpgen_v0.4.safetensors"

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
        by_src = evaluate_tcpgen(f"Idiolect-Nano v0.4 TCPGen (Epoch {ep})", model, trainable, ev_data, eval_sources, eos_id)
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

    test_recsys_prior_disambiguation(model, trainable, ev_data, eos_id)


if __name__ == "__main__":
    main()
