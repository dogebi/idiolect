#!/usr/bin/env python3
"""
Channel A v2: Prompt-Free, Order-Invariant Dedicated Memory Channel
trained with Dynamic Self-Supervised Memory Bank (10,000+ unique terms).

Improvements over v1 prototype:
  1. Dynamic Self-Supervised Memory Bank over ~6,200 real + synthetic multilingual samples:
     - Extracts real content/entity words from every real human utterance (KO/EN/JA/ZH),
       eliminating memorization of small synthetic vocab lists.
     - On-the-fly mixes Positive terms + random Hard-Negative distractors + Empty memory.
  2. Word-Internal Conv1D Context in MemoryBankEncoder:
     - Each word's tokens interact ONLY within that word (zero inter-word position encoding),
       giving richer spelling awareness while guaranteeing 100.0% Exact Permutation Invariance.
  3. Accurate target-vocab hit evaluation (checks target terms actually present in gold).
"""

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

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from common import error_rate

_EN_RE = re.compile(r"[A-Za-z][A-Za-z0-9._-]{2,20}")
_KO_RE = re.compile(r"[가-힣]{2,10}")
_JA_KATA_RE = re.compile(r"[\u30a0-\u30ff]{3,14}")
_ZH_RE = re.compile(r"[\u4e00-\u9fff]{2,6}")

_COMMON_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "have", "were", "their", "which", "about",
    "있는", "하는", "되는", "같은", "이런", "저런", "그런", "그리고", "그래서", "하지만", "그러나",
    "것으로", "때문에", "대해서", "통해서", "있으며", "있었다", "되었다", "입니다", "합니다", "습니다",
}


def extract_candidate_terms(text: str, language: str) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for m in _EN_RE.findall(text):
        lm = m.lower()
        if lm not in _COMMON_STOP and lm not in seen:
            seen.add(lm)
            terms.append(m)
    if language == "Korean":
        for m in _KO_RE.findall(text):
            if m not in _COMMON_STOP and len(m) >= 3 and m not in seen:
                seen.add(m)
                terms.append(m)
    elif language == "Japanese":
        for m in _JA_KATA_RE.findall(text):
            if m not in seen:
                seen.add(m)
                terms.append(m)
    elif language == "Chinese":
        for m in _ZH_RE.findall(text):
            if len(m) >= 2 and m not in seen:
                seen.add(m)
                terms.append(m)
    return terms[:6]


class MemoryBankEncoderV2(nn.Module):
    """Permutation-invariant memory encoder with intra-word residual Conv1D spelling context."""

    def __init__(self, hidden_dim: int = 1024, max_word_tokens: int = 16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_word_tokens = max_word_tokens
        self.intra_pos = nn.Embedding(max_word_tokens, hidden_dim)
        # Intra-word 1D conv (kernel=3) mixes neighboring subword tokens ONLY inside each word
        self.word_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=16)
        self.conv_gate = mx.zeros((1,))
        self.null_mem = mx.zeros((1, hidden_dim))
        self.mem_norm = nn.RMSNorm(hidden_dim)

    def __call__(self, embed_tokens, term_token_lists: list[list[int]]) -> mx.array:
        chunks = [self.null_mem]
        for tids in term_token_lists:
            if not tids:
                continue
            tids = tids[: self.max_word_tokens]
            ids_mx = mx.array(tids, dtype=mx.int32)
            emb = embed_tokens(ids_mx).astype(mx.float32)
            pos = self.intra_pos(mx.arange(len(tids), dtype=mx.int32)).astype(mx.float32)
            w = emb + pos  # [k, D]
            if w.shape[0] > 1:
                c = self.word_conv(w[None, :, :])[0]
                w = w + mx.tanh(self.conv_gate) * nn.silu(c)
            chunks.append(w)
        mem = mx.concatenate(chunks, axis=0)
        return self.mem_norm(mem)


class GatedCrossAttnBlock(nn.Module):
    def __init__(self, hidden_dim: int = 1024, bottleneck_dim: int = 256, num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = bottleneck_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q_norm = nn.RMSNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, bottleneck_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, bottleneck_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, bottleneck_dim, bias=False)
        self.o_proj = nn.Linear(bottleneck_dim, hidden_dim, bias=False)
        self.gate = mx.zeros((1,))

    def __call__(self, x: mx.array, mem: mx.array) -> mx.array:
        B, T, _ = x.shape
        L = mem.shape[0]
        q = self.q_proj(self.q_norm(x.astype(mx.float32)))
        k = self.k_proj(mem)[None, :, :]
        v = self.v_proj(mem)[None, :, :]

        q = q.reshape(B, T, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = k.reshape(1, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = v.reshape(1, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, T, -1)
        out = self.o_proj(attn)
        return x + (mx.tanh(self.gate) * out).astype(x.dtype)


class ChannelADecoderMemoryV2(nn.Module):
    def __init__(self, hidden_dim: int = 1024, num_layers: int = 28, inject_last_k: int = 8):
        super().__init__()
        self.start_layer = num_layers - inject_last_k
        self.mem_encoder = MemoryBankEncoderV2(hidden_dim)
        self.blocks = [GatedCrossAttnBlock(hidden_dim, bottleneck_dim=256, num_heads=4) for _ in range(inject_last_k)]

    def forward_decoder(self, decoder, embeds: mx.array, mem: mx.array, cache=None) -> mx.array:
        h = embeds
        mask = "causal" if h.shape[1] > 1 else None
        for idx, layer in enumerate(decoder.layers):
            layer_cache = cache[idx] if cache is not None else None
            h = layer(h, mask=mask, cache=layer_cache)
            if idx >= self.start_layer:
                h = self.blocks[idx - self.start_layer](h, mem)
        return decoder.norm(h)


def load_data(model, manifest: dict):
    # Curated balanced mix of real speech (rich unique terms) + cross-script vocab/hard-neg
    source_caps = {
        "ko_fleurs_v06": 1000,
        "zeroth_ko_anchor": 500,
        "zeroth_ko_v06": 400,
        "ksponspeech_ko": 800,
        "en_fleurs_real": 600,
        "en_globe_real": 400,
        "ja_fleurs_real": 300,
        "zh_fleurs_real": 300,
        "koen_vocab_en_train": 292,
        "koen_vocab_ko_train": 292,
        "koen_multi_train": 157,
        "hard_negative_rag_train": 504,
        "en_vocab_train": 250,
        "ja_vocab_en_train": 200,
        "zh_vocab_en_train": 200,
    }
    eval_sources = [
        "koen_unseen_vocab_en",
        "koen_unseen_vocab_ko",
        "koen_unseen_multi",
        "hard_negative_rag_eval",
        "zeroth_ko_anchor",
    ]

    counts = {k: 0 for k in source_caps}
    tr_items = []
    for x in manifest["train"]:
        s = x["source"]
        if s in source_caps and counts[s] < source_caps[s]:
            tr_items.append(x)
            counts[s] += 1
    ev_items = [x for x in manifest["eval"] if x["source"] in set(eval_sources)]

    im_end_id = model._tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end_id) if im_end_id is not None else sorted(model._eos_token_ids())[0]
    audio_token_id = model.config.audio_token_id

    # Build global term pool (by language) for dynamic hard-negative sampling
    pool_by_lang: dict[str, list[list[int]]] = {"Korean": [], "English": [], "Japanese": [], "Chinese": []}
    seen_terms: set[str] = set()

    def encode_one(item: dict, is_train: bool) -> dict:
        audio, _ = sf.read(item["audio_path"], dtype="float32")
        inp, mask, n_tok = model._preprocess_audio(audio)
        af = model.get_audio_features(inp, mask)
        mx.eval(af)
        prompt_ids_mx = model._build_prompt(int(n_tok), language=item["language"], system_prompt=None)
        prompt_ids = [int(x) for x in np.array(prompt_ids_mx).flatten().tolist()]
        target_ids = model._tokenizer.encode(item["clean_text"], add_special_tokens=False) + [eos_id]
        full_ids = prompt_ids + target_ids
        audio_pos = [i for i, tid in enumerate(full_ids) if tid == audio_token_id]

        vocab = [v.strip() for v in item.get("vocab", []) if v and v.strip()]
        explicit_tids = [model._tokenizer.encode(v, add_special_tokens=False) for v in vocab]

        auto_tids = []
        if is_train and not vocab:
            cands = extract_candidate_terms(item["clean_text"], item["language"])
            for c in cands:
                tids = model._tokenizer.encode(c, add_special_tokens=False)
                if tids:
                    auto_tids.append(tids)
                    if c.lower() not in seen_terms:
                        seen_terms.add(c.lower())
                        pool_by_lang.setdefault(item["language"], []).append(tids)

        return {
            "id": item["id"],
            "source": item["source"],
            "language": item["language"],
            "clean_text": item["clean_text"],
            "vocab": vocab,
            "explicit_tids": explicit_tids,
            "auto_tids": auto_tids,
            "full_ids": mx.array([full_ids], dtype=mx.int32),
            "prompt_ids": mx.array([prompt_ids], dtype=mx.int32),
            "audio_features": af,
            "audio_pos": audio_pos,
            "prompt_len": len(prompt_ids),
        }

    t0 = time.perf_counter()
    print(f"[Data] Precomputing {len(tr_items)} train + {len(ev_items)} eval (ZERO prompt tokens)...", flush=True)
    tr_data = []
    for i, x in enumerate(tr_items, 1):
        tr_data.append(encode_one(x, is_train=True))
        if i % 1000 == 0:
            mx.clear_cache()
            print(f"       precomputed {i}/{len(tr_items)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    ev_data = [encode_one(x, is_train=False) for x in ev_items]
    total_unique = sum(len(v) for v in pool_by_lang.values())
    print(f"[Data] Ready in {time.perf_counter()-t0:.1f}s | Dynamic unique term pool: {total_unique:,} terms", flush=True)
    return tr_data, ev_data, pool_by_lang, eos_id, eval_sources


def sample_dynamic_memory(ex: dict, pool_by_lang: dict, rng: np.random.Generator) -> list[list[int]]:
    lang_pool = pool_by_lang.get(ex["language"]) or pool_by_lang["Korean"]
    # Explicit vocab samples (cross-script / hard-neg synthetic)
    if ex["explicit_tids"]:
        r = rng.random()
        if r < 0.15:
            return []
        terms = list(ex["explicit_tids"])
        # Add 0..2 extra random distractors so set size varies dynamically
        n_extra = int(rng.integers(0, 3))
        for _ in range(n_extra):
            if lang_pool:
                terms.append(lang_pool[int(rng.integers(0, len(lang_pool)))])
        rng.shuffle(terms)
        return terms

    # Real human speech -> Dynamic Self-Supervised Copy + Hard-Negative
    r = rng.random()
    if r < 0.20 or not lang_pool:
        return []  # Empty memory (preserves base ASR)
    if r < 0.45 or not ex["auto_tids"]:
        # Pure Hard-Negative (2..4 unrelated terms -> must route to null_mem)
        n_neg = int(rng.integers(2, 5))
        return [lang_pool[int(rng.integers(0, len(lang_pool)))] for _ in range(n_neg)]
    # Positive Copy (1..2 true words from utterance) + 2..4 Hard-Negative distractors
    n_pos = min(len(ex["auto_tids"]), int(rng.integers(1, 3)))
    pos_idxs = rng.choice(len(ex["auto_tids"]), size=n_pos, replace=False)
    terms = [ex["auto_tids"][int(i)] for i in pos_idxs]
    n_neg = int(rng.integers(2, 5))
    for _ in range(n_neg):
        terms.append(lang_pool[int(rng.integers(0, len(lang_pool)))])
    rng.shuffle(terms)
    return terms


def greedy_decode(model, ex: dict, eos_id: int, adapter, reverse_vocab: bool = False) -> str:
    decoder = model.model
    prompt_ids = ex["prompt_ids"]
    embeds = decoder.embed_tokens(prompt_ids)
    af = ex["audio_features"].astype(embeds.dtype)

    tids_list = list(reversed(ex["explicit_tids"])) if reverse_vocab else ex["explicit_tids"]
    mem = adapter.mem_encoder(decoder.embed_tokens, tids_list)

    a_pos = ex["audio_pos"]
    if a_pos:
        start = a_pos[0]
        n_rep = min(len(a_pos), af.shape[0])
        embeds = mx.concatenate([embeds[:, :start, :], af[:n_rep, :][None, :, :], embeds[:, start + n_rep :, :]], axis=1)

    cache = model.make_cache()
    h = adapter.forward_decoder(decoder, embeds, mem, cache=cache)
    logits = model.lm_head(h[:, -1:, :]) if model.lm_head is not None else decoder.embed_tokens.as_linear(h[:, -1:, :])
    tok = int(mx.argmax(logits[0, 0]).item())
    gen = []
    eos_set = set(model._eos_token_ids()) | {eos_id}
    for _ in range(128):
        if tok in eos_set:
            break
        gen.append(tok)
        nxt_emb = decoder.embed_tokens(mx.array([[tok]], dtype=mx.int32))
        h = adapter.forward_decoder(decoder, nxt_emb, mem, cache=cache)
        logits = model.lm_head(h[:, -1:, :]) if model.lm_head is not None else decoder.embed_tokens.as_linear(h[:, -1:, :])
        tok = int(mx.argmax(logits[0, 0]).item())
    return model._tokenizer.decode(gen, skip_special_tokens=True).strip()


def evaluate_v2(label: str, model, ev_data, eval_sources, eos_id: int, adapter):
    by_src = {s: {"err": [], "hit": []} for s in eval_sources}
    perm_total, perm_exact = 0, 0
    samples = []

    for ex in ev_data:
        pred = greedy_decode(model, ex, eos_id, adapter, reverse_vocab=False)
        src = ex["source"]
        gold = ex["clean_text"]
        err = error_rate(gold, pred, ex["language"])
        vocab = ex["vocab"]
        if src == "hard_negative_rag_eval":
            hit = (err < 0.15)
        elif vocab:
            # Accurate target check: only check vocab terms that actually appear in gold!
            targets = [v for v in vocab if v.lower() in gold.lower()]
            hit = all(v.lower() in pred.lower() for v in targets) if targets else (err < 0.15)
        else:
            hit = (err < 0.10)
        by_src[src]["err"].append(err)
        by_src[src]["hit"].append(hit)

        if len(ex["explicit_tids"]) >= 2 and src == "koen_unseen_vocab_en":
            pred_rev = greedy_decode(model, ex, eos_id, adapter, reverse_vocab=True)
            perm_total += 1
            if pred_rev == pred:
                perm_exact += 1

        if src in ("koen_unseen_vocab_en", "koen_unseen_vocab_ko", "hard_negative_rag_eval") and len(samples) < 8:
            samples.append((src, gold, pred))

    print(f"\n=== EVAL: {label} (ZERO PROMPT TOKENS) ===", flush=True)
    for src in eval_sources:
        r = by_src[src]
        avg_e = sum(r["err"]) / max(1, len(r["err"]))
        hits = sum(r["hit"])
        tot = len(r["hit"])
        print(f"  {src:25s} | ERR={avg_e:.4f} | TargetHit/Guard={hits:2d}/{tot:2d} ({100*hits/tot:5.1f}%)", flush=True)
    if perm_total > 0:
        print(f"  Permutation Invariance   | Exact match (fwd vs rev vocab): {perm_exact}/{perm_total} ({100*perm_exact/perm_total:.1f}%)", flush=True)
    for src, gold, pred in samples:
        print(f"    [{src}] GOLD={gold} | PRED={pred}", flush=True)


def main():
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    manifest = json.loads((SCRIPT_DIR / "data" / "manifest_v0.6.json").read_text(encoding="utf-8"))
    model = load_stt("mlx-community/Qwen3-ASR-0.6B-bf16")
    model.freeze()

    tr_data, ev_data, pool_by_lang, eos_id, eval_sources = load_data(model, manifest)
    decoder = model.model
    adapter = ChannelADecoderMemoryV2(hidden_dim=1024, num_layers=len(decoder.layers), inject_last_k=8)
    n_params = sum(p.size for _, p in tree_flatten(adapter.trainable_parameters()))
    print(f"[Channel A v2] Trainable params: {n_params:,} ({n_params * 2 / 1e6:.2f} MB fp16)", flush=True)

    def loss_fn(adp, ex: dict, mem_tids: list[list[int]]) -> mx.array:
        full_ids = ex["full_ids"]
        embeds = decoder.embed_tokens(full_ids)
        af = ex["audio_features"].astype(embeds.dtype)
        mem = adp.mem_encoder(decoder.embed_tokens, mem_tids)
        a_pos = ex["audio_pos"]
        if a_pos:
            start = a_pos[0]
            n_rep = min(len(a_pos), af.shape[0])
            embeds = mx.concatenate([embeds[:, :start, :], af[:n_rep, :][None, :, :], embeds[:, start + n_rep :, :]], axis=1)
        h = adp.forward_decoder(decoder, embeds, mem, cache=None)
        logits = model.lm_head(h) if model.lm_head is not None else decoder.embed_tokens.as_linear(h)
        p_len = ex["prompt_len"]
        return nn.losses.cross_entropy(logits[0, p_len - 1 : -1, :], full_ids[0, p_len:], reduction="mean")

    loss_and_grad = nn.value_and_grad(adapter, loss_fn)
    epochs = 2
    lr = 2.5e-4
    grad_accum = 8
    total_steps = math.ceil((len(tr_data) * epochs) / grad_accum)
    warmup = max(10, int(total_steps * 0.06))
    sched = optim.join_schedules(
        [optim.linear_schedule(lr * 0.1, lr, warmup), optim.cosine_decay(lr, max(1, total_steps - warmup), end=lr * 0.05)],
        [warmup],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)
    rng = np.random.default_rng(42)
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(tr_data))
        ep_losses = []
        acc_g, acc_c = None, 0
        for step_i, idx in enumerate(order, 1):
            ex = tr_data[int(idx)]
            mem_tids = sample_dynamic_memory(ex, pool_by_lang, rng)
            loss, grads = loss_and_grad(adapter, ex, mem_tids)
            mx.eval(loss, grads)
            ep_losses.append(float(loss.item()))
            acc_g = grads if acc_g is None else tree_map(lambda a, b: a + b, acc_g, grads)
            acc_c += 1
            if acc_c == grad_accum:
                opt.update(adapter, tree_map(lambda g: g / grad_accum, acc_g))
                mx.eval(adapter.trainable_parameters(), opt.state)
                acc_g, acc_c = None, 0
                if step_i % 64 == 0:
                    mx.clear_cache()
            if step_i % 600 == 0:
                rec = sum(ep_losses[-600:]) / len(ep_losses[-600:])
                print(f"    Ep {ep} [{step_i}/{len(order)}] loss={rec:.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        if acc_g is not None:
            opt.update(adapter, tree_map(lambda g: g / acc_c, acc_g))
            mx.eval(adapter.trainable_parameters(), opt.state)
        mx.clear_cache()
        print(f"  Epoch {ep}/{epochs} | train_loss={sum(ep_losses)/len(ep_losses):.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        evaluate_v2(f"Channel A v2 (Epoch {ep})", model, ev_data, eval_sources, eos_id, adapter)


if __name__ == "__main__":
    main()
