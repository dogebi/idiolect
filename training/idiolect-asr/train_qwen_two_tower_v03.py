#!/usr/bin/env python3
"""
Train Audio-Text Two-Tower Retriever v0.3 (~0.71 MB pure NumPy) for Qwen3-ASR `audio_tower` (1024-dim).

Key upgrades over v0.1 / v0.2:
  1. Multi-scale audio windows (win=4, 6, 9 -> ~0.32s / 0.48s / 0.72s) matching runtime multi-scale retrieval.
  2. Expanded real Korean speech coverage (KsponSpeech, FLEURS-ko, Zeroth) including 2-char Korean nouns.
  3. True phoneme-mined hard negatives via UPA weighted_phoneme_similarity (0.55..0.88) across the corpus vocab.
  4. Generalization against synthetic TTS overfitting: feature-space Gaussian noise + dropout (0.15) + temp cap <= 18.0.
  5. Automatic held-out Zero-Shot evaluation on `bench/episodes/real_self_v1.jsonl` (0% overlap with training).
"""

from __future__ import annotations

import json
import sys
import time
import wave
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
from idiolect.phoneme import to_phonemes, weighted_phoneme_similarity
from idiolect.recommender import extract_memory_terms
from idiolect.two_tower import AudioTextTwoTower, UPA_VOCAB_SIZE, encode_upa_ids

MANIFEST_PATH = ROOT / "training" / "idiolect-asr" / "data" / "manifest_v0.6.json"
MODEL_DIR = ROOT / "training" / "idiolect-asr" / "export" / "idiolect-asr-0.6b-koen-v0.6-8bit"
CACHE_PATH = Path(__file__).resolve().parent / ".cache" / "qwen_af_twotower_ms_v03.npz"
OUT_PATH = Path(__file__).resolve().parent / "checkpoints" / "qwen_two_tower_v0.3.npz"
REAL_SELF_EP = ROOT / "bench" / "episodes" / "real_self_v1.jsonl"


def extract_multiscale_windows(af_np: np.ndarray, max_wins: int = 18) -> np.ndarray:
    """Extract L2-normalized multi-scale windows (win=4, 6, 9) capped to `max_wins`."""
    parts = []
    for w, cap in ((4, 7), (6, 6), (9, 5)):
        stride = max(2, w // 2)
        ws = extract_audio_windows(af_np, win=w, stride=stride)
        if ws.shape[0] > cap:
            ws = ws[np.linspace(0, ws.shape[0] - 1, cap, dtype=int)]
        if ws.shape[0] > 0:
            parts.append(ws)
    if not parts:
        return np.zeros((0, 0), dtype=np.float32)
    out = np.vstack(parts)
    if out.shape[0] > max_wins:
        out = out[np.linspace(0, out.shape[0] - 1, max_wins, dtype=int)]
    return out.astype(np.float32)


class TwoTowerMLX(nn.Module):
    def __init__(
        self,
        audio_dim: int = 1024,
        hidden_dim: int = 256,
        embed_dim: int = 128,
        char_dim: int = 64,
        conv_dim: int = 128,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.a_fc1 = nn.Linear(audio_dim, hidden_dim)
        self.a_fc2 = nn.Linear(hidden_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

        self.t_emb = nn.Embedding(UPA_VOCAB_SIZE, char_dim)
        self.t_conv = nn.Conv1d(char_dim, conv_dim, kernel_size=3, padding=1)
        self.t_proj = nn.Linear(conv_dim * 2, embed_dim)
        self.logit_scale = mx.array([np.log(10.0)], dtype=mx.float32)

    def encode_audio(self, wins: mx.array, *, train: bool = False) -> mx.array:
        h = nn.silu(self.a_fc1(wins))
        if train:
            h = self.drop(h)
        out = self.a_fc2(h)
        return out / mx.maximum(mx.linalg.norm(out, axis=-1, keepdims=True), 1e-8)

    def encode_text(self, ids: mx.array, mask: mx.array, *, train: bool = False) -> mx.array:
        x = self.t_emb(ids)
        c = nn.silu(self.t_conv(x))
        m = mask[:, :, None]
        mean_p = mx.sum(c * m, axis=1) / mx.maximum(mx.sum(m, axis=1), 1.0)
        max_p = mx.max(mx.where(m > 0, c, mx.array(-1e9, dtype=mx.float32)), axis=1)
        pooled = mx.concatenate([mean_p, max_p], axis=-1)
        if train:
            pooled = self.drop(pooled)
        out = self.t_proj(pooled)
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


def build_phoneme_hard_negatives(all_terms: list[str], max_per_term: int = 4) -> dict[str, list[str]]:
    """Pre-mine true phonetically confusable hard negatives (0.55 <= sim <= 0.88) from corpus vocab."""
    uniq = list(dict.fromkeys(t.strip() for t in all_terms if t and len(t.strip()) >= 2))
    ph_list = [(t, to_phonemes(t)) for t in uniq]
    ph_list = [(t, ph) for t, ph in ph_list if len(ph) >= 3]
    # Bucket by first phoneme character + length for fast O(N * small) mining
    buckets: dict[str, list[tuple[str, str]]] = {}
    for t, ph in ph_list:
        buckets.setdefault(ph[0], []).append((t, ph))

    hn_map: dict[str, list[str]] = {}
    for t, ph in ph_list:
        tl = t.lower()
        cands = buckets.get(ph[0], [])
        scored = []
        for ct, cph in cands:
            if ct.lower() == tl or abs(len(cph) - len(ph)) > 4:
                continue
            sim = weighted_phoneme_similarity(ph, cph)
            if 0.55 <= sim <= 0.88:
                scored.append((sim, ct))
        if scored:
            scored.sort(key=lambda x: -x[0])
            hn_map[tl] = [ct for _, ct in scored[:max_per_term]]
    return hn_map


def eval_real_self_zeroshot(weights_path: Path, model_dir: Path) -> None:
    """Evaluate zero-shot retrieval on held-out user recordings (real_self_v1/vocab)."""
    if not REAL_SELF_EP.exists() or not weights_path.exists():
        return
    eps = {json.loads(l)["id"]: json.loads(l) for l in REAL_SELF_EP.read_text().splitlines() if l.strip()}
    vocab_ep = eps["vocab"]
    pool = [t["text"] for t in vocab_ep["enroll"]]
    utts = vocab_ep["utterances"]

    m = load_stt(str(model_dir))
    pad = np.zeros(int(16000 * 0.22), dtype=np.float32)
    feats = []
    for u in utts:
        with wave.open(u["audio"]) as w:
            wav = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        padded = np.concatenate([pad, wav, pad])
        inp, mask, _ = m._preprocess_audio(padded)
        af = m.get_audio_features(inp, mask)
        mx.eval(af)
        feats.append(np.array(af.astype(mx.float32)))
    del m
    mx.clear_cache()

    ckpt_dir = weights_path.parent
    for name in ("qwen_two_tower_v0.1.npz", "qwen_two_tower_v0.2.npz", weights_path.name):
        p = ckpt_dir / name
        if not p.exists():
            continue
        tt = AudioTextTwoTower(p)
        item_mat = np.stack([tt.encode_term(t) for t in pool], axis=0)
        top1, top4, tot = 0, 0, 0
        for u, af in zip(utts, feats):
            q_parts = [tt.encode_audio_windows(af, win=w, stride=max(2, w // 2)) for w in (4, 6, 9)]
            q = np.vstack([qp for qp in q_parts if qp.shape[0] > 0])
            sims = np.max(q @ item_mat.T, axis=0)
            ranked = [pool[i].lower() for i in np.argsort(-sims)]
            for gt in u.get("terms", []):
                tot += 1
                if gt.lower() == ranked[0]:
                    top1 += 1
                if gt.lower() in ranked[:4]:
                    top4 += 1
        print(
            f"  [Held-out real_self_v1/vocab (88-way)] {name:26s} | "
            f"Top-1={top1:2d}/{tot} ({100*top1/tot:5.1f}%) | Top-4={top4:2d}/{tot} ({100*top4/tot:5.1f}%)",
            flush=True,
        )


def main() -> None:
    mx.set_cache_limit(2 * 1024 * 1024 * 1024)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    # Balanced cap prioritizing real Korean speech + cross-script Ko-En vocab
    caps = {
        "koen_vocab_en_train": 9999,
        "koen_vocab_ko_train": 9999,
        "koen_multi_train": 9999,
        "hard_negative_rag_train": 9999,
        "en_vocab_train": 456,
        "ja_vocab_en_train": 250,
        "zh_vocab_train": 300,
        "ksponspeech_ko_v06": 1200,
        "ksponspeech_ko": 1200,
        "ko_fleurs_v06": 800,
        "zeroth_ko_anchor": 600,
        "en_fleurs_real": 400,
        "disfluency_en": 300,
        "ja_fleurs_real": 250,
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

    model_dir = MODEL_DIR if MODEL_DIR.exists() else (Path.home() / "Library/Application Support/Idiolect/Models/idiolect-asr-0.6b-global-v0.6-8bit")
    missing = [x for x in tr_items + ev_items if str(x["id"]) not in cache]
    print(f"[QwenTT v0.3] Multi-scale cache: {len(cache):,} hit | {len(missing):,} to encode", flush=True)

    if missing:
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
            wins = extract_multiscale_windows(af_np, max_wins=18)
            cache[str(item["id"])] = wins.astype(np.float16)
            if i % 500 == 0 or i == len(missing):
                mx.clear_cache()
                print(f"         encoded {i:,}/{len(missing):,} ({time.perf_counter()-t0:.1f}s)", flush=True)
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE_PATH, **cache)
        print(f"[QwenTT v0.3] Saved multi-scale cache -> {CACHE_PATH} ({CACHE_PATH.stat().st_size/1e6:.1f} MB)", flush=True)
        del m
        mx.clear_cache()

    MAX_WINS, MAX_LEN = 18, 32
    raw_pairs: list[tuple[np.ndarray, np.ndarray, str, list[str]]] = []
    all_terms: list[str] = []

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
            # Include 2-char Korean nouns on real Korean speech
            terms = extract_memory_terms(item["clean_text"], max_terms=2, min_ko_len=2)
        all_terms.extend(terms)
        all_terms.extend(hard_negs)
        for term in terms[:2]:
            raw_pairs.append((w_pad, w_msk, term, hard_negs[:3]))
            if item["source"] in ("koen_vocab_en_train", "koen_vocab_ko_train", "koen_multi_train", "hard_negative_rag_train"):
                raw_pairs.append((w_pad, w_msk, term, hard_negs[:3]))

    print(f"[QwenTT v0.3] Mining phoneme hard negatives across {len(set(all_terms)):,} unique terms...", flush=True)
    hn_map = build_phoneme_hard_negatives(all_terms, max_per_term=4)
    print(f"[QwenTT v0.3] Phoneme hard negatives mined for {len(hn_map):,} terms.", flush=True)

    audio_dim = int(raw_pairs[0][0].shape[1])
    print(f"[QwenTT v0.3] Training on {len(raw_pairs):,} pairs (multi-scale wins={MAX_WINS}, dim={audio_dim})...", flush=True)
    tt_mlx = TwoTowerMLX(audio_dim=audio_dim, hidden_dim=256, embed_dim=128, dropout=0.05)
    n_params = sum(p.size for _, p in tree_flatten(tt_mlx.trainable_parameters()))
    print(f"[QwenTT v0.3] Params: {n_params:,} ({n_params * 2 / 1e6:.2f} MB fp16)", flush=True)

    _CONFUSE = {"p": "b", "b": "p", "t": "d", "d": "t", "k": "g", "g": "k", "s": "z", "l": "r", "r": "l", "a": "o", "e": "i", "i": "e", "o": "u"}

    def _fallback_hard_neg(term: str, rng_local) -> str:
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
        # Subtle feature-space Gaussian noise (1024-dim unit vector has per-dim std ~0.031 -> 0.008 gives ~6% noise energy)
        noise = rng_local.standard_normal(w_b.shape).astype(np.float32) * 0.008
        w_b = (w_b + noise) * wm_b[:, :, None]
        norms = np.linalg.norm(w_b, axis=-1, keepdims=True)
        w_b = w_b / np.maximum(norms, 1e-8)

        ids_b = np.zeros((B, MAX_LEN), dtype=np.int32)
        msk_b = np.zeros((B, MAX_LEN), dtype=np.float32)
        hn_terms: list[str] = []
        for i, (_, _, term, hns) in enumerate(batch_pairs):
            u = encode_upa_ids(term, max_len=MAX_LEN)
            ids_b[i, : len(u)] = u
            msk_b[i, : len(u)] = 1.0
            pool_hn = list(hns) + hn_map.get(term.lower(), [])
            if pool_hn:
                hn_terms.append(pool_hn[int(rng_local.integers(0, len(pool_hn)))])
            else:
                hn_terms.append(_fallback_hard_neg(term, rng_local))
        hn_ids = np.zeros((B, MAX_LEN), dtype=np.int32)
        hn_msk = np.zeros((B, MAX_LEN), dtype=np.float32)
        for i, ht in enumerate(hn_terms):
            u = encode_upa_ids(ht, max_len=MAX_LEN)
            hn_ids[i, : len(u)] = u
            hn_msk[i, : len(u)] = 1.0
        return mx.array(w_b), mx.array(wm_b), mx.array(ids_b), mx.array(msk_b), mx.array(hn_ids), mx.array(hn_msk)

    def loss_fn(m: TwoTowerMLX, w_b: mx.array, wm_b: mx.array, ids_b: mx.array, msk_b: mx.array, hn_ids: mx.array, hn_msk: mx.array) -> mx.array:
        q = m.encode_audio(w_b, train=True)  # [B, W, D]
        t_pos = m.encode_text(ids_b, msk_b, train=True)  # [B, D]
        t_hn = m.encode_text(hn_ids, hn_msk, train=True)  # [B, D]
        win_valid = wm_b[:, :, None] > 0.5

        sims_ib = mx.matmul(q, t_pos.T)
        sims_ib = mx.where(win_valid, sims_ib, mx.array(-1e9, dtype=mx.float32))
        max_ib = mx.max(sims_ib, axis=1)

        sims_hn = mx.sum(q * t_hn[:, None, :], axis=-1)
        sims_hn = mx.where(wm_b > 0.5, sims_hn, mx.array(-1e9, dtype=mx.float32))
        max_hn = mx.max(sims_hn, axis=1, keepdims=True)

        # Cap temperature at 22.0 to prevent synthetic TTS over-sharpening
        scale = mx.minimum(mx.exp(m.logit_scale), mx.array([22.0], dtype=mx.float32))
        logits_a2t = mx.concatenate([max_ib, max_hn], axis=1) * scale
        logits_t2a = max_ib.T * scale
        labels = mx.arange(w_b.shape[0], dtype=mx.int32)
        return 0.5 * (
            nn.losses.cross_entropy(logits_a2t, labels, reduction="mean")
            + nn.losses.cross_entropy(logits_t2a, labels, reduction="mean")
        )

    vg = nn.value_and_grad(tt_mlx, loss_fn)
    rng = np.random.default_rng(42)
    batch_size = 128
    epochs = 28
    steps_per_ep = max(1, len(raw_pairs) // batch_size)
    total_steps = epochs * steps_per_ep
    opt = optim.AdamW(
        learning_rate=optim.cosine_decay(2.5e-3, total_steps, end=1.5e-4),
        weight_decay=2e-4,
    )
    for ep in range(1, epochs + 1):
        order = rng.permutation(len(raw_pairs))
        ls = []
        batch: list = []
        seen_terms: set[str] = set()
        for idx in order:
            p = raw_pairs[int(idx)]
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
        if ep in (1, 7, 14, 21, 28):
            print(
                f"  Epoch {ep:2d}/{epochs} | InfoNCE={sum(ls)/max(1,len(ls)):.4f} | "
                f"temp={min(22.0, float(mx.exp(tt_mlx.logit_scale).item())):.1f} | batches={len(ls)}",
                flush=True,
            )

    export_numpy(tt_mlx, OUT_PATH)
    print(f"[QwenTT v0.3] Exported -> {OUT_PATH} ({OUT_PATH.stat().st_size/1e6:.2f} MB)", flush=True)

    # Eval 1: manifest unseen KO-EN eval
    tt = AudioTextTwoTower(OUT_PATH)
    for src in ("koen_unseen_vocab_en", "koen_unseen_vocab_ko"):
        items = [x for x in ev_items if x["source"] == src]
        top1, tot = 0, 0
        for ex in items:
            wins = cache.get(str(ex["id"]))
            if wins is None:
                continue
            q = tt.encode_audio_windows(wins, win=1, stride=1)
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

    # Eval 2: Held-out user real recordings (real_self_v1/vocab)
    eval_real_self_zeroshot(OUT_PATH, model_dir)


if __name__ == "__main__":
    main()
