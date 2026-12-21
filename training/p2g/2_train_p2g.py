#!/usr/bin/env python3
"""
Step 2: Train a lightweight (~3.3M params, ~6.5MB fp16) Byte-Level Multilingual P2G Transformer in MLX.

Input : <bos> <lang> [phoneme ascii bytes] <sep>
Output: [target word UTF-8 bytes] <eos>

Supports beam search across <en>, <ko>, <ja> to generate open-vocabulary multilingual
orthographic candidates from phonemes alone (zero audio required).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages" / "idiolect"))
from idiolect.phoneme import to_phonemes

DATA_PATH = Path(__file__).resolve().parent / "data" / "p2g_corpus.json"
CKPT_DIR = Path(__file__).resolve().parent / "checkpoints"

# Byte-level vocab: 0..255 = raw UTF-8 bytes, 256..262 = special tokens
PAD_ID = 256
BOS_ID = 257
EOS_ID = 258
SEP_ID = 259
LANG_IDS = {"en": 260, "ko": 261, "ja": 262}
VOCAB_SIZE = 264
MAX_LEN = 80


def encode_pair(phonemes: str, lang: str, word: str) -> tuple[list[int], int]:
    ph_bytes = list(phonemes.encode("ascii", errors="ignore")[:28])
    w_bytes = list(word.encode("utf-8")[:44])
    prefix = [BOS_ID, LANG_IDS[lang]] + ph_bytes + [SEP_ID]
    full = prefix + w_bytes + [EOS_ID]
    return full[:MAX_LEN], len(prefix)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.ln1 = nn.RMSNorm(d_model)
        self.attn = nn.MultiHeadAttention(d_model, n_heads, bias=False)
        self.ln2 = nn.RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        h = self.ln1(x)
        x = x + self.attn(h, h, h, mask=mask)
        h = self.ln2(x)
        x = x + self.fc2(nn.gelu(self.fc1(h)))
        return x


class TinyP2GTransformer(nn.Module):
    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 256, n_layers: int = 4, n_heads: int = 4, d_ff: int = 1024, max_len: int = MAX_LEN):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = [TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def __call__(self, ids: mx.array) -> mx.array:
        B, T = ids.shape
        pos = mx.arange(T, dtype=mx.int32)[None, :]
        x = self.tok_emb(ids) + self.pos_emb(pos)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(T).astype(x.dtype)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.lm_head(self.norm(x))


def beam_generate(model: TinyP2GTransformer, phonemes: str, lang: str, beam_size: int = 5, max_new: int = 36) -> list[tuple[str, float]]:
    ph_bytes = list(phonemes.encode("ascii", errors="ignore")[:28])
    prefix = [BOS_ID, LANG_IDS[lang]] + ph_bytes + [SEP_ID]
    beams: list[tuple[float, list[int], bool]] = [(0.0, prefix, False)]

    for _ in range(max_new):
        active = [b for b in beams if not b[2]]
        if not active:
            break
        finished = [b for b in beams if b[2]]

        # Batch forward for all active beams
        seq_mx = mx.array([b[1] for b in active], dtype=mx.int32)
        logits = model(seq_mx)[:, -1, :]  # [K, V]
        log_probs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        lp_np = np.array(log_probs)

        next_beams = list(finished)
        for bi, (score, seq, _) in enumerate(active):
            top_idx = np.argpartition(-lp_np[bi], beam_size)[:beam_size]
            for tid in top_idx:
                tid_i = int(tid)
                ns = score + float(lp_np[bi, tid_i])
                if tid_i == EOS_ID:
                    next_beams.append((ns, seq, True))
                elif tid_i < 256 and len(seq) + 1 < MAX_LEN:
                    next_beams.append((ns, seq + [tid_i], False))

        # Length-normalized pruning
        next_beams.sort(key=lambda b: -(b[0] / max(1, len(b[1]) - len(prefix))))
        beams = next_beams[:beam_size]

    out: list[tuple[str, float]] = []
    seen: set[str] = set()
    for score, seq, _ in beams:
        gen_bytes = bytes(t for t in seq[len(prefix):] if t < 256)
        text = gen_bytes.decode("utf-8", errors="ignore").strip()
        if text and text not in seen:
            seen.add(text)
            prob = float(math.exp(score / max(1, len(seq) - len(prefix))))
            out.append((text, round(prob, 4)))
    return out


def make_batches(encoded: list[tuple[list[int], int]], batch_size: int, rng: np.random.Generator):
    order = rng.permutation(len(encoded))
    for i in range(0, len(order), batch_size):
        idxs = order[i : i + batch_size]
        seqs = [encoded[int(j)][0] for j in idxs]
        plens = [encoded[int(j)][1] for j in idxs]
        max_t = max(len(s) for s in seqs)
        x = np.full((len(seqs), max_t - 1), PAD_ID, dtype=np.int32)
        y = np.full((len(seqs), max_t - 1), PAD_ID, dtype=np.int32)
        m = np.zeros((len(seqs), max_t - 1), dtype=np.float32)
        for bi, (s, pl) in enumerate(zip(seqs, plens)):
            L = len(s) - 1
            x[bi, :L] = s[:-1]
            y[bi, :L] = s[1:]
            # Compute loss ONLY on target word bytes + <eos> (starting at index pl - 1)
            m[bi, pl - 1 : L] = 1.0
        yield mx.array(x), mx.array(y), mx.array(m)


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    corpus = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    tr_enc = [encode_pair(x["phonemes"], x["lang"], x["word"]) for x in corpus["train"]]
    ev_items = corpus["eval"]
    showcase = corpus["showcase"]

    model = TinyP2GTransformer()
    n_params = sum(p.size for _, p in tree_flatten(model.parameters()))
    print(f"[P2G] TinyP2GTransformer: {n_params:,} params ({n_params * 2 / 1e6:.2f} MB fp16)", flush=True)

    def loss_fn(mdl, x: mx.array, y: mx.array, m: mx.array) -> mx.array:
        logits = mdl(x)
        ce = nn.losses.cross_entropy(logits, y, reduction="none")
        return (ce * m).sum() / mx.maximum(m.sum(), 1.0)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    epochs = 12
    batch_size = 128
    steps_per_ep = math.ceil(len(tr_enc) / batch_size)
    total_steps = epochs * steps_per_ep
    warmup = max(20, int(total_steps * 0.06))
    sched = optim.join_schedules(
        [optim.linear_schedule(1e-4, 1.5e-3, warmup), optim.cosine_decay(1.5e-3, total_steps - warmup, end=1e-4)],
        [warmup],
    )
    opt = optim.AdamW(learning_rate=sched, weight_decay=0.01)
    rng = np.random.default_rng(42)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        losses = []
        for x, y, m in make_batches(tr_enc, batch_size, rng):
            loss, grads = loss_and_grad(model, x, y, m)
            opt.update(model, grads)
            mx.eval(loss, model.parameters(), opt.state)
            losses.append(float(loss.item()))
        if ep in (1, 3, 6, 9, 12):
            print(f"  Epoch {ep:2d}/{epochs} | train_loss={sum(losses)/len(losses):.4f} | elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Save weights
    weights = dict(tree_flatten(model.parameters()))
    ckpt_path = CKPT_DIR / "tiny_p2g_v0.1.safetensors"
    mx.save_safetensors(str(ckpt_path), weights)
    print(f"[P2G] Saved weights -> {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    # Evaluate on 300 held-out unseen words (100 EN + 100 KO + 100 JA) with Beam-5
    print("\n=== ZERO-SHOT HELD-OUT P2G BENCHMARK (300 UNSEEN WORDS, BEAM=5) ===", flush=True)
    for lang in ("en", "ko", "ja"):
        sub = [x for x in ev_items if x["lang"] == lang][:100]
        top1, top5 = 0, 0
        t_inf = time.perf_counter()
        for x in sub:
            cands = [c[0] for c in beam_generate(model, x["phonemes"], lang, beam_size=5)]
            g_low = x["word"].lower()
            if cands and cands[0].lower() == g_low:
                top1 += 1
            if any(c.lower() == g_low for c in cands[:5]):
                top5 += 1
        ms = (time.perf_counter() - t_inf) * 1000.0 / len(sub)
        print(f"  <{lang}> Top-1={top1:3d}/100 ({top1:5.1f}%) | Top-5={top5:3d}/100 ({top5:5.1f}%) | avg={ms:.1f}ms/word", flush=True)

    # Showcase: 100% unseen tech terms + noisy ASR misrecognitions -> Multilingual Candidates!
    print("\n=== ZERO-SHOT MULTILINGUAL CANDIDATE GENERATION (100% UNSEEN TERMS) ===", flush=True)
    for query_label, query_text in [
        ("도커 (Docker)", "도커"),
        ("슈퍼베이스 (ASR 오인식)", "슈퍼베이스"),
        ("쿠버네티스 (Kubernetes)", "쿠버네티스"),
        ("클라우드 클레어 (ASR 오인식)", "클라우드 클레어"),
        ("앤트로픽 (Anthropic)", "앤트로픽"),
        ("포스트그레스큐엘 (PostgreSQL)", "포스트그레스큐엘"),
        ("패스트에이피아이 (FastAPI)", "패스트에이피아이"),
        ("리아크토 (React)", "リアクト"),
    ]:
        ph = to_phonemes(query_text)
        en_c = [c[0] for c in beam_generate(model, ph, "en", beam_size=4)][:3]
        ko_c = [c[0] for c in beam_generate(model, ph, "ko", beam_size=4)][:3]
        ja_c = [c[0] for c in beam_generate(model, ph, "ja", beam_size=4)][:3]
        print(f"  {query_label:28s} /{ph}/", flush=True)
        print(f"      EN: {en_c} | KO: {ko_c} | JA: {ja_c}", flush=True)


if __name__ == "__main__":
    main()
