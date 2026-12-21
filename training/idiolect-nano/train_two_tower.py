#!/usr/bin/env python3
"""
Train Audio-Text Two-Tower Retriever (~0.4 MB pure NumPy export) on cached FastConformer features.

Goal:
  Given ANY spoken audio utterance [T, 1024] (projected FastConformer features, cached by v0.5)
  and a list of candidate words (even brand-new Cold-Start English/Korean/Japanese terms never spoken before),
  rank the spoken word #1 via max-over-windows dot product in <0.4ms!

Training:
  - Uses positive (audio_windows, term_in_utterance) pairs mined from manifest_v0.6.json (23.8k)
  - Multi-positive / in-batch symmetric InfoNCE loss with learnable temperature
  - Exports pure-NumPy `.npz` directly loadable by `idiolect.two_tower.AudioTextTwoTower`.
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
from mlx.utils import tree_flatten

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages" / "idiolect"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from idiolect.acoustic_rag import extract_audio_windows
from idiolect.recommender import extract_memory_terms
from idiolect.two_tower import AudioTextTwoTower, UPA_VOCAB_SIZE, encode_upa_ids

MANIFEST_PATH = ROOT / "training" / "idiolect-asr" / "data" / "manifest_v0.6.json"
OLD_CACHE_PATH = Path(__file__).resolve().parent / ".cache" / "enc_h_v0.6.npz"
SHARD_CACHE_DIR = Path(__file__).resolve().parent / ".cache" / "enc_h_v06_shards"
OUT_PATH = Path(__file__).resolve().parent / "checkpoints" / "idiolect_two_tower_v0.1.npz"


class TwoTowerMLX(nn.Module):
    def __init__(self, audio_dim: int = 1024, hidden_dim: int = 256, embed_dim: int = 128, char_dim: int = 64, conv_dim: int = 128):
        super().__init__()
        self.a_fc1 = nn.Linear(audio_dim, hidden_dim)
        self.a_fc2 = nn.Linear(hidden_dim, embed_dim)

        self.t_emb = nn.Embedding(UPA_VOCAB_SIZE, char_dim)
        self.t_conv = nn.Conv1d(char_dim, conv_dim, kernel_size=3, padding=1)
        self.t_proj = nn.Linear(conv_dim * 2, embed_dim)
        self.logit_scale = mx.array([np.log(12.0)], dtype=mx.float32)

    def encode_audio(self, wins: mx.array) -> mx.array:
        # wins: [B, M, D_audio]
        h = nn.silu(self.a_fc1(wins))
        out = self.a_fc2(h)
        return out / mx.maximum(mx.linalg.norm(out, axis=-1, keepdims=True), 1e-8)

    def encode_text(self, ids: mx.array, mask: mx.array) -> mx.array:
        # ids: [B, L], mask: [B, L] (1 for real, 0 for pad)
        x = self.t_emb(ids)  # [B, L, E]
        c = nn.silu(self.t_conv(x))  # [B, L, C]
        m = mask[:, :, None]
        mean_p = mx.sum(c * m, axis=1) / mx.maximum(mx.sum(m, axis=1), 1.0)
        max_p = mx.max(mx.where(m > 0, c, mx.array(-1e9, dtype=mx.float32)), axis=1)
        out = self.t_proj(mx.concatenate([mean_p, max_p], axis=-1))
        return out / mx.maximum(mx.linalg.norm(out, axis=-1, keepdims=True), 1e-8)


def load_cache() -> dict[str, np.ndarray]:
    cache: dict[str, np.ndarray] = {}
    if OLD_CACHE_PATH.exists():
        with np.load(OLD_CACHE_PATH) as z:
            for k in z.files:
                cache[k] = z[k]
    for sp in sorted(SHARD_CACHE_DIR.glob("shard_*.npz")):
        with np.load(sp) as z:
            for k in z.files:
                cache[k] = z[k]
    return cache


def export_numpy(model: TwoTowerMLX, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        a_w1=np.array(model.a_fc1.weight.T.astype(mx.float16)),
        a_b1=np.array(model.a_fc1.bias.astype(mx.float16)),
        a_w2=np.array(model.a_fc2.weight.T.astype(mx.float16)),
        a_b2=np.array(model.a_fc2.bias.astype(mx.float16)),
        t_emb=np.array(model.t_emb.weight.astype(mx.float16)),
        t_conv_w=np.array(model.t_conv.weight.astype(mx.float16)),
        t_conv_b=np.array(model.t_conv.bias.astype(mx.float16)),
        t_proj_w=np.array(model.t_proj.weight.T.astype(mx.float16)),
        t_proj_b=np.array(model.t_proj.bias.astype(mx.float16)),
    )


def main():
    t0 = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cache = load_cache()
    print(f"[TwoTower] Loaded {len(cache):,} cached FastConformer features in {time.perf_counter()-t0:.1f}s", flush=True)

    # Build (audio_windows [M_pad, 1024], term_str) training pairs
    MAX_WINS = 12
    MAX_LEN = 32
    pairs: list[tuple[np.ndarray, str]] = []
    for item in manifest["train"]:
        arr = cache.get(str(item["id"]))
        if arr is None:
            continue
        wins = extract_audio_windows(arr[0], win=6, stride=3)  # [M, 1024]
        if wins.shape[0] == 0:
            continue
        if wins.shape[0] > MAX_WINS:
            idxs = np.linspace(0, wins.shape[0] - 1, MAX_WINS, dtype=int)
            wins = wins[idxs]
        # Pad windows to fixed MAX_WINS for fast batched InfoNCE
        w_pad = np.zeros((MAX_WINS, wins.shape[1]), dtype=np.float16)
        w_pad[: wins.shape[0]] = wins.astype(np.float16)

        terms = [v.strip() for v in item.get("vocab", []) if v and v.strip() and v.lower() in item["clean_text"].lower()]
        if not terms:
            terms = extract_memory_terms(item["clean_text"], max_terms=2)
        for term in terms[:2]:
            pairs.append((w_pad, term))

    audio_dim = int(pairs[0][0].shape[1])
    print(f"[TwoTower] Built {len(pairs):,} (audio, term) contrastive pairs | audio_dim={audio_dim}", flush=True)

    model = TwoTowerMLX(audio_dim=audio_dim, hidden_dim=256, embed_dim=128)
    n_params = sum(p.size for _, p in tree_flatten(model.trainable_parameters()))
    print(f"[TwoTower] Params: {n_params:,} ({n_params * 2 / 1e6:.2f} MB fp16)", flush=True)

    def make_batch(batch_pairs: list[tuple[np.ndarray, str]]):
        B = len(batch_pairs)
        w_b = np.stack([p[0] for p in batch_pairs], axis=0).astype(np.float32)  # [B, M, D]
        ids_b = np.zeros((B, MAX_LEN), dtype=np.int32)
        msk_b = np.zeros((B, MAX_LEN), dtype=np.float32)
        for i, (_, term) in enumerate(batch_pairs):
            u = encode_upa_ids(term, max_len=MAX_LEN)
            ids_b[i, : len(u)] = u
            msk_b[i, : len(u)] = 1.0
        return mx.array(w_b), mx.array(ids_b), mx.array(msk_b)

    def loss_fn(m: TwoTowerMLX, w_b: mx.array, ids_b: mx.array, msk_b: mx.array) -> mx.array:
        q = m.encode_audio(w_b)         # [B, M, 128]
        t = m.encode_text(ids_b, msk_b) # [B, 128]
        # Pairwise max-over-windows similarity: sims[i, j] = max_m (q[i, m] . t[j])
        # q: [B, M, D], t.T: [D, B] -> [B, M, B] -> max over M -> [B, B]
        raw_sims = mx.max(mx.matmul(q, t.T), axis=1)  # [B, B]
        scale = mx.minimum(mx.exp(m.logit_scale), mx.array([40.0], dtype=mx.float32))
        logits = raw_sims * scale
        labels = mx.arange(w_b.shape[0], dtype=mx.int32)
        l1 = nn.losses.cross_entropy(logits, labels, reduction="mean")
        l2 = nn.losses.cross_entropy(logits.T, labels, reduction="mean")
        return 0.5 * (l1 + l2)

    loss_and_grad = nn.value_and_grad(model, loss_fn)
    batch_size = 128
    epochs = 12
    opt = optim.AdamW(learning_rate=2.0e-3, weight_decay=1e-4)
    rng = np.random.default_rng(42)

    for ep in range(1, epochs + 1):
        order = rng.permutation(len(pairs))
        losses = []
        for s in range(0, len(order) - batch_size + 1, batch_size):
            batch = [pairs[int(i)] for i in order[s : s + batch_size]]
            w_b, ids_b, msk_b = make_batch(batch)
            loss, grads = loss_and_grad(model, w_b, ids_b, msk_b)
            opt.update(model, grads)
            mx.eval(loss, model.trainable_parameters(), opt.state)
            losses.append(float(loss.item()))
        if ep in (1, 4, 8, 12):
            print(f"  Epoch {ep:2d}/{epochs} | InfoNCE loss={sum(losses)/len(losses):.4f} | temp={float(mx.exp(model.logit_scale).item()):.1f}", flush=True)

    export_numpy(model, OUT_PATH)
    print(f"[TwoTower] Exported pure-NumPy weights -> {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.2f} MB)", flush=True)

    # Zero-shot Cold-Start evaluation on koen_unseen_vocab_en & koen_unseen_vocab_ko!
    tt = AudioTextTwoTower(OUT_PATH)
    for src in ("koen_unseen_vocab_en", "koen_unseen_vocab_ko"):
        items = [x for x in manifest["eval"] if x["source"] == src]
        top1, tot = 0, 0
        t_eval = time.perf_counter()
        for ex in items:
            arr = cache.get(str(ex["id"]))
            if arr is None:
                continue
            scores = tt.score_terms(arr[0], ex["vocab"])
            ranked = sorted(scores.items(), key=lambda kv: -kv[1])
            gold_terms = [v for v in ex["vocab"] if v.lower() in ex["clean_text"].lower()]
            if not gold_terms:
                continue
            tot += 1
            hit = ranked[0][0].lower() in {g.lower() for g in gold_terms}
            if hit:
                top1 += 1
            if tot <= 5:
                print(f"    [{src}] {'OK' if hit else 'XX'} GOLD={gold_terms[0]:12s} | TOP2={ranked[:2]}", flush=True)
        ms = (time.perf_counter() - t_eval) * 1000.0 / max(1, tot)
        print(f"  => ZERO-SHOT {src:22s} | Top-1={top1}/{tot} ({100*top1/max(1,tot):.1f}%) | avg={ms:.2f}ms", flush=True)


if __name__ == "__main__":
    main()
