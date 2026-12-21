#!/usr/bin/env python3
"""
Train Audio-Text Two-Tower Retriever (~0.71 MB pure NumPy) specifically for Qwen3-ASR `audio_tower` (1024-dim).

Uses frozen Qwen3-ASR `audio_tower` features on ~4,500 balanced multilingual utterances from `manifest_v0.6.json`
(with ALL cross-script vocab splits included), trains symmetric InfoNCE contrastive alignment between
0.5s audio windows and UPA phoneme sequences, and exports pure-NumPy `.npz` loadable by
`idiolect.two_tower.AudioTextTwoTower` (<0.5ms inference, zero TTS needed!).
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
from mlx.utils import tree_flatten
from mlx_audio.stt import load as load_stt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages" / "idiolect"))
from idiolect.acoustic_rag import extract_audio_windows
from idiolect.recommender import extract_memory_terms
from idiolect.two_tower import AudioTextTwoTower, UPA_VOCAB_SIZE, encode_upa_ids

MANIFEST_PATH = ROOT / "training" / "idiolect-asr" / "data" / "manifest_v0.6.json"
MODEL_DIR = ROOT / "training" / "idiolect-asr" / "export" / "idiolect-asr-0.6b-koen-v0.6-8bit"
CACHE_PATH = Path(__file__).resolve().parent / ".cache" / "qwen_af_twotower.npz"
OUT_PATH = Path(__file__).resolve().parent / "checkpoints" / "qwen_two_tower_v0.2.npz"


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
        h = nn.silu(self.a_fc1(wins))
        out = self.a_fc2(h)
        return out / mx.maximum(mx.linalg.norm(out, axis=-1, keepdims=True), 1e-8)

    def encode_text(self, ids: mx.array, mask: mx.array) -> mx.array:
        x = self.t_emb(ids)
        c = nn.silu(self.t_conv(x))
        m = mask[:, :, None]
        mean_p = mx.sum(c * m, axis=1) / mx.maximum(mx.sum(m, axis=1), 1.0)
        max_p = mx.max(mx.where(m > 0, c, mx.array(-1e9, dtype=mx.float32)), axis=1)
        out = self.t_proj(mx.concatenate([mean_p, max_p], axis=-1))
        return out / mx.maximum(mx.linalg.norm(out, axis=-1, keepdims=True), 1e-8)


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
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    # Balanced cap across all vocab + real speech sources (~4,500 utterances -> fast ~2 min encode)
    caps = {
        "koen_vocab_en_train": 9999,
        "koen_vocab_ko_train": 9999,
        "koen_multi_train": 9999,
        "en_vocab_train": 600,
        "ja_vocab_en_train": 400,
        "zh_vocab_en_train": 400,
        "ksponspeech_ko": 1000,
        "ko_fleurs_v06": 600,
        "zeroth_ko_anchor": 400,
        "en_fleurs_real": 400,
        "disfluency_en": 400,
        "ja_fleurs_real": 300,
    }
    counts = {k: 0 for k in caps}
    tr_items = []
    for x in manifest["train"]:
        s = x["source"]
        if s in caps and counts[s] < caps[s]:
            tr_items.append(x)
            counts[s] += 1
    ev_items = [x for x in manifest["eval"] if x["source"] in ("koen_unseen_vocab_en", "koen_unseen_vocab_ko")]

    cache: dict[str, np.ndarray] = {}
    if CACHE_PATH.exists():
        with np.load(CACHE_PATH) as z:
            cache = {k: z[k] for k in z.files}

    missing = [x for x in tr_items + ev_items if str(x["id"]) not in cache]
    print(f"[QwenTT] Cache: {len(cache):,} hit | {len(missing):,} to encode with Qwen3 audio_tower", flush=True)

    if missing:
        model_dir = MODEL_DIR if MODEL_DIR.exists() else (Path.home() / "Library/Application Support/Idiolect/Models/idiolect-asr-0.6b-global-v0.6-8bit")
        m = load_stt(str(model_dir))
        t0 = time.perf_counter()
        pad = np.zeros(int(16000 * 0.22), dtype=np.float32)
        for i, item in enumerate(missing, 1):
            audio, _ = sf.read(item["audio_path"], dtype="float32")
            padded = np.concatenate([pad, audio, pad])
            inp, mask, _ = m._preprocess_audio(padded)
            af = m.get_audio_features(inp, mask)
            mx.eval(af)
            af_np = np.array(af.astype(mx.float32))
            if af_np.ndim == 3:
                af_np = af_np[0]
            wins = extract_audio_windows(af_np, win=6, stride=3)  # [M, 1024]
            if wins.shape[0] > 12:
                wins = wins[np.linspace(0, wins.shape[0] - 1, 12, dtype=int)]
            cache[str(item["id"])] = wins.astype(np.float16)
            if i % 500 == 0 or i == len(missing):
                mx.clear_cache()
                print(f"         encoded {i:,}/{len(missing):,} ({time.perf_counter()-t0:.1f}s)", flush=True)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE_PATH, **cache)
        print(f"[QwenTT] Saved audio_tower window cache -> {CACHE_PATH} ({CACHE_PATH.stat().st_size/1e6:.1f} MB)", flush=True)
        del m
        mx.clear_cache()

    MAX_WINS, MAX_LEN = 12, 32
    pairs: list[tuple[np.ndarray, np.ndarray, str, list[str]]] = []
    for item in tr_items:
        wins = cache.get(str(item["id"]))
        if wins is None or wins.shape[0] == 0:
            continue
        w_pad = np.zeros((MAX_WINS, wins.shape[1]), dtype=np.float16)
        w_msk = np.zeros((MAX_WINS,), dtype=np.float32)
        n_w = min(MAX_WINS, wins.shape[0])
        w_pad[:n_w] = wins[:n_w]
        w_msk[:n_w] = 1.0

        raw_vocab = [v.strip() for v in item.get("vocab", []) if v and v.strip()]
        clean_low = item["clean_text"].lower()
        terms = [v for v in raw_vocab if v.lower() in clean_low]
        hard_negs = [v for v in raw_vocab if v.lower() not in clean_low]
        if not terms:
            terms = extract_memory_terms(item["clean_text"], max_terms=2)
        for term in terms[:2]:
            pairs.append((w_pad, w_msk, term, hard_negs[:3]))
            # 2x weight on cross-script KO<->EN vocab pairs
            if item["source"] in ("koen_vocab_en_train", "koen_vocab_ko_train", "koen_multi_train"):
                pairs.append((w_pad, w_msk, term, hard_negs[:3]))

    audio_dim = int(pairs[0][0].shape[1])
    print(f"[QwenTT v0.2] Training Two-Tower on {len(pairs):,} pairs (audio_dim={audio_dim}, masked windows + hard negatives)...", flush=True)
    tt_mlx = TwoTowerMLX(audio_dim=audio_dim, hidden_dim=256, embed_dim=128)
    n_params = sum(p.size for _, p in tree_flatten(tt_mlx.trainable_parameters()))
    print(f"[QwenTT v0.2] Params: {n_params:,} ({n_params * 2 / 1e6:.2f} MB fp16)", flush=True)

    # Build a synthetic phonetic hard-negative perturbation when manifest has no explicit distractor
    _CONFUSE = {"p": "b", "b": "p", "t": "d", "d": "t", "k": "g", "g": "k", "s": "z", "l": "r", "r": "l", "a": "o", "e": "i", "i": "e", "o": "u"}

    def _mutate_hard_neg(term: str, rng_local) -> str:
        if len(term) <= 2:
            return term + "s"
        chars = list(term)
        idx = int(rng_local.integers(0, len(chars)))
        ch = chars[idx].lower()
        if ch in _CONFUSE:
            chars[idx] = _CONFUSE[ch]
        elif len(chars) >= 4:
            chars.pop(idx)
        else:
            chars.append("t")
        out = "".join(chars)
        return out if out.lower() != term.lower() else (term[:-1] + "k")

    def make_batch(batch_pairs, rng_local):
        B = len(batch_pairs)
        w_b = np.stack([p[0] for p in batch_pairs], axis=0).astype(np.float32)
        wm_b = np.stack([p[1] for p in batch_pairs], axis=0).astype(np.float32)
        ids_b = np.zeros((B, MAX_LEN), dtype=np.int32)
        msk_b = np.zeros((B, MAX_LEN), dtype=np.float32)
        # 2 explicit hard negatives per sample (1 from manifest distractors if available + 1 phonetic perturbation)
        hn_terms: list[str] = []
        for i, (_, _, term, hns) in enumerate(batch_pairs):
            u = encode_upa_ids(term, max_len=MAX_LEN)
            ids_b[i, : len(u)] = u
            msk_b[i, : len(u)] = 1.0
            if hns:
                hn_terms.append(hns[int(rng_local.integers(0, len(hns)))])
            else:
                hn_terms.append(_mutate_hard_neg(term, rng_local))
        hn_ids = np.zeros((B, MAX_LEN), dtype=np.int32)
        hn_msk = np.zeros((B, MAX_LEN), dtype=np.float32)
        for i, ht in enumerate(hn_terms):
            u = encode_upa_ids(ht, max_len=MAX_LEN)
            hn_ids[i, : len(u)] = u
            hn_msk[i, : len(u)] = 1.0
        return mx.array(w_b), mx.array(wm_b), mx.array(ids_b), mx.array(msk_b), mx.array(hn_ids), mx.array(hn_msk)

    def loss_fn(m: TwoTowerMLX, w_b: mx.array, wm_b: mx.array, ids_b: mx.array, msk_b: mx.array, hn_ids: mx.array, hn_msk: mx.array) -> mx.array:
        q = m.encode_audio(w_b)  # [B, W, D]
        t_pos = m.encode_text(ids_b, msk_b)  # [B, D]
        t_hn = m.encode_text(hn_ids, hn_msk)  # [B, D]
        # Mask padded audio windows before max-pooling so zero-padded frames never produce ghost similarities!
        win_valid = wm_b[:, :, None] > 0.5  # [B, W, 1]

        # Audio -> (In-batch positives + Explicit per-sample hard negative)
        sims_ib = mx.matmul(q, t_pos.T)  # [B, W, B]
        sims_ib = mx.where(win_valid, sims_ib, mx.array(-1e9, dtype=mx.float32))
        max_ib = mx.max(sims_ib, axis=1)  # [B, B]

        sims_hn = mx.sum(q * t_hn[:, None, :], axis=-1)  # [B, W]
        sims_hn = mx.where(wm_b > 0.5, sims_hn, mx.array(-1e9, dtype=mx.float32))
        max_hn = mx.max(sims_hn, axis=1, keepdims=True)  # [B, 1]

        scale = mx.minimum(mx.exp(m.logit_scale), mx.array([40.0], dtype=mx.float32))
        logits_a2t = mx.concatenate([max_ib, max_hn], axis=1) * scale  # [B, B+1]
        logits_t2a = max_ib.T * scale  # [B, B]
        labels = mx.arange(w_b.shape[0], dtype=mx.int32)
        return 0.5 * (
            nn.losses.cross_entropy(logits_a2t, labels, reduction="mean")
            + nn.losses.cross_entropy(logits_t2a, labels, reduction="mean")
        )

    vg = nn.value_and_grad(tt_mlx, loss_fn)
    rng = np.random.default_rng(42)
    batch_size = 128
    epochs = 24
    steps_per_ep = max(1, len(pairs) // batch_size)
    total_steps = epochs * steps_per_ep
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(2.5e-3, total_steps, end=2.0e-4),
        weight_decay=1e-4,
    )
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(pairs))
        # Deduplicate terms within each batch to eliminate false-negative collisions!
        ls = []
        batch: list = []
        seen_terms: set[str] = set()
        for idx in order:
            p = pairs[int(idx)]
            tk = p[2].lower()
            if tk in seen_terms:
                continue
            seen_terms.add(tk)
            batch.append(p)
            if len(batch) == batch_size:
                w_b, wm_b, ids_b, msk_b, hn_ids, hn_msk = make_batch(batch, rng)
                loss, g = vg(tt_mlx, w_b, wm_b, ids_b, msk_b, hn_ids, hn_msk)
                opt.update(tt_mlx, g)
                mx.eval(loss, tt_mlx.trainable_parameters(), opt.state)
                ls.append(float(loss.item()))
                batch = []
                seen_terms = set()
        if ep in (1, 6, 12, 18, 24):
            print(f"  Epoch {ep:2d}/{epochs} | InfoNCE={sum(ls)/max(1,len(ls)):.4f} | temp={float(mx.exp(tt_mlx.logit_scale).item()):.1f} | batches={len(ls)}", flush=True)

    export_numpy(tt_mlx, OUT_PATH)
    print(f"[QwenTT] Exported -> {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.2f} MB)", flush=True)

    # Zero-shot eval on unseen EN/KO vocab
    tt = AudioTextTwoTower(OUT_PATH)
    for src in ("koen_unseen_vocab_en", "koen_unseen_vocab_ko"):
        items = [x for x in ev_items if x["source"] == src]
        top1, tot = 0, 0
        for ex in items:
            wins = cache.get(str(ex["id"]))
            if wins is None:
                continue
            q = tt.encode_audio_windows(wins, win=1, stride=1)  # already windowed
            item_mat = np.stack([tt.encode_term(t) for t in ex["vocab"]], axis=0)
            max_sims = np.max(q @ item_mat.T, axis=0)
            ranked = sorted(zip(ex["vocab"], [float(s) for s in max_sims]), key=lambda kv: -kv[1])
            gold_terms = [v for v in ex["vocab"] if v.lower() in ex["clean_text"].lower()]
            if not gold_terms:
                continue
            tot += 1
            if ranked[0][0].lower() in {g.lower() for g in gold_terms}:
                top1 += 1
        print(f"  => ZERO-SHOT {src:22s} | Top-1={top1}/{tot} ({100*top1/max(1,tot):.1f}%)", flush=True)


if __name__ == "__main__":
    main()
