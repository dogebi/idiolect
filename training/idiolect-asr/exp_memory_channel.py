#!/usr/bin/env python3
"""
Prompt-Free Dedicated Memory Channel Prototype Experiment:
  Compare two order-invariant, 0-prompt-token memory channels on FROZEN Qwen3-ASR-0.6B:
    - Channel A: Position-Free Decoder Gated Cross-Attention (top 6 layers, ~3.2M params)
    - Channel B: Audio-Feature Gated Memory Fusion (pre-decoder 2-block cross-attn, ~3.2M params)

Key design properties:
  1. ZERO prompt tokens (`system_prompt=None` for all train & eval).
  2. Exact word-order permutation invariance (no inter-word positional encoding; only intra-word spelling offset).
  3. Learnable `null_mem` sink token so attention cleanly routes away on Hard-Negative distractors.
  4. Zero-initialized `tanh(gate)` residual so base model behavior is 100% preserved at init.
"""

import json
import math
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


class MemoryBankEncoder(nn.Module):
    """Builds a permutation-invariant memory bank M: [1 + sum(len_i), D] from candidate terms."""

    def __init__(self, hidden_dim: int = 1024, max_word_tokens: int = 16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_word_tokens = max_word_tokens
        # Intra-word spelling position only (NO inter-word position -> exact set invariance!)
        self.intra_pos = nn.Embedding(max_word_tokens, hidden_dim)
        # Learnable null sink token so attention can ignore distractors cleanly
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
            chunks.append(emb + pos)
        mem = mx.concatenate(chunks, axis=0)  # [L_mem, D]
        return self.mem_norm(mem)


class GatedCrossAttnBlock(nn.Module):
    """Lightweight bottleneck Gated Cross-Attention with zero-initialized tanh gate."""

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
        # x: [B, T, D], mem: [L_mem, D]
        B, T, _ = x.shape
        L = mem.shape[0]
        q = self.q_proj(self.q_norm(x.astype(mx.float32)))
        k = self.k_proj(mem)[None, :, :]  # [1, L, C]
        v = self.v_proj(mem)[None, :, :]  # [1, L, C]

        q = q.reshape(B, T, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)  # [B, H, T, Dh]
        k = k.reshape(1, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)  # [1, H, L, Dh]
        v = v.reshape(1, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)  # [1, H, L, Dh]

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, T, -1)
        out = self.o_proj(attn)
        return x + (mx.tanh(self.gate) * out).astype(x.dtype)


class ChannelADecoderMemory(nn.Module):
    """Channel A: Position-Free Gated Cross-Attention injected after top-6 decoder layers."""

    def __init__(self, hidden_dim: int = 1024, num_layers: int = 28, inject_last_k: int = 6):
        super().__init__()
        self.start_layer = num_layers - inject_last_k
        self.mem_encoder = MemoryBankEncoder(hidden_dim)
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


class ChannelBAudioMemory(nn.Module):
    """Channel B: Audio-Feature Gated Memory Fusion before frozen decoder (0 decoder changes)."""

    def __init__(self, hidden_dim: int = 1024):
        super().__init__()
        self.mem_encoder = MemoryBankEncoder(hidden_dim)
        self.block1 = GatedCrossAttnBlock(hidden_dim, bottleneck_dim=256, num_heads=4)
        self.block2 = GatedCrossAttnBlock(hidden_dim, bottleneck_dim=256, num_heads=4)

    def fuse_audio(self, audio_features: mx.array, mem: mx.array) -> mx.array:
        # audio_features: [T, D]
        x = audio_features[None, :, :]
        x = self.block1(x, mem)
        x = self.block2(x, mem)
        return x[0]


def prepare_dataset(model, manifest: dict):
    train_sources = {
        "koen_vocab_en_train",
        "koen_vocab_ko_train",
        "koen_multi_train",
        "hard_negative_rag_train",
    }
    eval_sources = [
        "koen_unseen_vocab_en",
        "koen_unseen_vocab_ko",
        "koen_unseen_multi",
        "hard_negative_rag_eval",
        "zeroth_ko_anchor",
    ]
    tr_items = [x for x in manifest["train"] if x["source"] in train_sources]
    # Add 150 clean Korean anchors with empty vocab so base ASR stays sharp
    tr_items += [x for x in manifest["train"] if x["source"] == "zeroth_ko_anchor"][:150]
    ev_items = [x for x in manifest["eval"] if x["source"] in set(eval_sources)]

    im_end_id = model._tokenizer.convert_tokens_to_ids("<|im_end|>")
    eos_id = int(im_end_id) if im_end_id is not None else sorted(model._eos_token_ids())[0]
    audio_token_id = model.config.audio_token_id

    def encode_one(item: dict) -> dict:
        audio, sr = sf.read(item["audio_path"], dtype="float32")
        inp, mask, n_tok = model._preprocess_audio(audio)
        af = model.get_audio_features(inp, mask)
        mx.eval(af)
        # ZERO PROMPT TOKENS: system_prompt=None!
        prompt_ids_mx = model._build_prompt(int(n_tok), language=item["language"], system_prompt=None)
        prompt_ids = [int(x) for x in np.array(prompt_ids_mx).flatten().tolist()]
        target_ids = model._tokenizer.encode(item["clean_text"], add_special_tokens=False) + [eos_id]
        full_ids = prompt_ids + target_ids
        audio_pos = [i for i, tid in enumerate(full_ids) if tid == audio_token_id]
        vocab = item.get("vocab", [])
        term_tids = [model._tokenizer.encode(v, add_special_tokens=False) for v in vocab if v.strip()]
        return {
            "id": item["id"],
            "source": item["source"],
            "language": item["language"],
            "clean_text": item["clean_text"],
            "vocab": vocab,
            "term_tids": term_tids,
            "full_ids": mx.array([full_ids], dtype=mx.int32),
            "prompt_ids": mx.array([prompt_ids], dtype=mx.int32),
            "audio_features": af,
            "audio_pos": audio_pos,
            "prompt_len": len(prompt_ids),
        }

    t0 = time.perf_counter()
    print(f"[Data] Precomputing {len(tr_items)} train + {len(ev_items)} eval (ZERO prompt tokens)...", flush=True)
    tr_data = [encode_one(x) for x in tr_items]
    ev_data = [encode_one(x) for x in ev_items]
    print(f"[Data] Ready in {time.perf_counter() - t0:.1f}s", flush=True)
    return tr_data, ev_data, eos_id, eval_sources


def greedy_decode(model, ex: dict, eos_id: int, channel_mode: str, adapter, reverse_vocab: bool = False) -> str:
    decoder = model.model
    prompt_ids = ex["prompt_ids"]
    embeds = decoder.embed_tokens(prompt_ids)
    af = ex["audio_features"].astype(embeds.dtype)

    tids_list = list(reversed(ex["term_tids"])) if reverse_vocab else ex["term_tids"]
    mem = adapter.mem_encoder(decoder.embed_tokens, tids_list) if adapter is not None else None

    if channel_mode == "B" and adapter is not None:
        af = adapter.fuse_audio(af, mem).astype(embeds.dtype)

    a_pos = ex["audio_pos"]
    if a_pos:
        start = a_pos[0]
        n_rep = min(len(a_pos), af.shape[0])
        embeds = mx.concatenate([embeds[:, :start, :], af[:n_rep, :][None, :, :], embeds[:, start + n_rep :, :]], axis=1)

    cache = model.make_cache()
    if channel_mode == "A" and adapter is not None:
        h = adapter.forward_decoder(decoder, embeds, mem, cache=cache)
    else:
        h = decoder(inputs_embeds=embeds, cache=cache)

    logits = model.lm_head(h[:, -1:, :]) if model.lm_head is not None else decoder.embed_tokens.as_linear(h[:, -1:, :])
    tok = int(mx.argmax(logits[0, 0]).item())
    gen = []
    eos_set = set(model._eos_token_ids()) | {eos_id}
    for _ in range(128):
        if tok in eos_set:
            break
        gen.append(tok)
        nxt_emb = decoder.embed_tokens(mx.array([[tok]], dtype=mx.int32))
        if channel_mode == "A" and adapter is not None:
            h = adapter.forward_decoder(decoder, nxt_emb, mem, cache=cache)
        else:
            h = decoder(inputs_embeds=nxt_emb, cache=cache)
        logits = model.lm_head(h[:, -1:, :]) if model.lm_head is not None else decoder.embed_tokens.as_linear(h[:, -1:, :])
        tok = int(mx.argmax(logits[0, 0]).item())
    return model._tokenizer.decode(gen, skip_special_tokens=True).strip()


def evaluate_model(label: str, model, ev_data, eval_sources, eos_id: int, channel_mode: str, adapter):
    by_src = {s: {"err": [], "hit": []} for s in eval_sources}
    perm_total, perm_exact = 0, 0
    samples = []
    for ex in ev_data:
        pred = greedy_decode(model, ex, eos_id, channel_mode, adapter, reverse_vocab=False)
        src = ex["source"]
        err = error_rate(ex["clean_text"], pred, ex["language"])
        vocab = ex["vocab"]
        if src == "hard_negative_rag_eval":
            hit = (err < 0.15)
        elif vocab:
            hit = all(v.lower() in pred.lower() for v in vocab)
        else:
            hit = True
        by_src[src]["err"].append(err)
        by_src[src]["hit"].append(hit)

        # Check exact permutation invariance on multi-term vocab sets
        if adapter is not None and len(ex["term_tids"]) >= 2 and src == "koen_unseen_vocab_en":
            pred_rev = greedy_decode(model, ex, eos_id, channel_mode, adapter, reverse_vocab=True)
            perm_total += 1
            if pred_rev == pred:
                perm_exact += 1

        if src in ("koen_unseen_vocab_en", "hard_negative_rag_eval") and len(samples) < 6:
            samples.append((src, ex["clean_text"], pred, vocab))

    print(f"\n=== EVAL: {label} (ZERO PROMPT TOKENS) ===", flush=True)
    for src in eval_sources:
        r = by_src[src]
        avg_e = sum(r["err"]) / max(1, len(r["err"]))
        hits = sum(r["hit"])
        tot = len(r["hit"])
        print(f"  {src:25s} | ERR={avg_e:.4f} | Hit/Guard={hits:2d}/{tot:2d} ({100*hits/tot:5.1f}%)", flush=True)
    if perm_total > 0:
        print(f"  Permutation Invariance   | Exact match (fwd vs rev vocab): {perm_exact}/{perm_total} ({100*perm_exact/perm_total:.1f}%)", flush=True)
    for src, gold, pred, vocab in samples[:4]:
        print(f"    [{src}] GOLD={gold} | PRED={pred}", flush=True)


def train_channel(channel_mode: str, model, tr_data, ev_data, eval_sources, eos_id: int, epochs: int = 4, lr: float = 3e-4):
    decoder = model.model
    if channel_mode == "A":
        adapter = ChannelADecoderMemory(hidden_dim=1024, num_layers=len(decoder.layers), inject_last_k=6)
        label = "Channel A (Decoder Gated Cross-Attn)"
    else:
        adapter = ChannelBAudioMemory(hidden_dim=1024)
        label = "Channel B (Audio-Feature Gated Memory Fusion)"

    n_params = sum(p.size for _, p in tree_flatten(adapter.trainable_parameters()))
    print(f"\n[{label}] Trainable params: {n_params:,} ({n_params * 2 / 1e6:.2f} MB fp16)", flush=True)

    def loss_fn(adp, ex: dict) -> mx.array:
        full_ids = ex["full_ids"]
        embeds = decoder.embed_tokens(full_ids)
        af = ex["audio_features"].astype(embeds.dtype)
        mem = adp.mem_encoder(decoder.embed_tokens, ex["term_tids"])
        if channel_mode == "B":
            af = adp.fuse_audio(af, mem).astype(embeds.dtype)
        a_pos = ex["audio_pos"]
        if a_pos:
            start = a_pos[0]
            n_rep = min(len(a_pos), af.shape[0])
            embeds = mx.concatenate([embeds[:, :start, :], af[:n_rep, :][None, :, :], embeds[:, start + n_rep :, :]], axis=1)
        if channel_mode == "A":
            h = adp.forward_decoder(decoder, embeds, mem, cache=None)
        else:
            h = decoder(inputs_embeds=embeds, cache=None)
        logits = model.lm_head(h) if model.lm_head is not None else decoder.embed_tokens.as_linear(h)
        p_len = ex["prompt_len"]
        return nn.losses.cross_entropy(logits[0, p_len - 1 : -1, :], full_ids[0, p_len:], reduction="mean")

    loss_and_grad = nn.value_and_grad(adapter, loss_fn)
    grad_accum = 8
    total_steps = math.ceil((len(tr_data) * epochs) / grad_accum)
    warmup = max(5, int(total_steps * 0.08))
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
            loss, grads = loss_and_grad(adapter, ex)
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
            if step_i % 350 == 0:
                rec = sum(ep_losses[-350:]) / len(ep_losses[-350:])
                print(f"    Ep {ep} [{step_i}/{len(order)}] loss={rec:.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
        if acc_g is not None:
            opt.update(adapter, tree_map(lambda g: g / acc_c, acc_g))
            mx.eval(adapter.trainable_parameters(), opt.state)
        mx.clear_cache()
        print(f"  Epoch {ep}/{epochs} | train_loss={sum(ep_losses)/len(ep_losses):.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    evaluate_model(label, model, ev_data, eval_sources, eos_id, channel_mode, adapter)
    mx.clear_cache()


def main():
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    manifest = json.loads((SCRIPT_DIR / "data" / "manifest_v0.6.json").read_text(encoding="utf-8"))
    model = load_stt("mlx-community/Qwen3-ASR-0.6B-bf16")
    model.freeze()

    tr_data, ev_data, eos_id, eval_sources = prepare_dataset(model, manifest)

    # Baseline (frozen stock 0.6B, 0 prompt tokens)
    evaluate_model("0. Stock Qwen3-ASR 0.6B (No Channel)", model, ev_data, eval_sources, eos_id, "none", None)

    # Channel B (Audio-Feature Memory Fusion)
    train_channel("B", model, tr_data, ev_data, eval_sources, eos_id, epochs=3, lr=3e-4)

    # Channel A (Decoder Gated Cross-Attention)
    train_channel("A", model, tr_data, ev_data, eval_sources, eos_id, epochs=3, lr=3e-4)


if __name__ == "__main__":
    main()
