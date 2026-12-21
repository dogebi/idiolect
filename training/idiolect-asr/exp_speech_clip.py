#!/usr/bin/env python3
"""
Experimental Prototype: Acoustic-Text CLIP (MaxSim / ColBERT-style) Retriever.

Aligns frozen Qwen3-ASR `audio_tower` temporal windows with Qwen3 text token
embeddings in a shared 256-dim L2-normalized space (~1.5 MB projector).

Goal: Given ONLY raw audio features (BEFORE the ASR decoder runs), retrieve the
exact spoken vocabulary terms from a 200-term candidate gallery across KO/EN/JA/ZH,
including completely UNSEEN words never seen during CLIP training!

Usage:
  ./experiments/qwen3-asr-refine/.venv/bin/python training/idiolect-asr/exp_speech_clip.py
"""

import json
import math
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import librosa
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import soundfile as sf
from mlx.utils import tree_flatten
from mlx_audio.stt import load as load_stt

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
V05_MANIFEST = DATA_DIR / "manifest_v0.5-global.json"
MULTI_EVAL = DATA_DIR / "eval_multilingual.jsonl"
MODEL_PATH = SCRIPT_DIR / "export" / "idiolect-asr-0.6b-koen-v0.5-global-8bit"


# ---------------------------------------------------------------------------
# Lightweight Dual Projector (~1.5 MB total)
# ---------------------------------------------------------------------------
class AcousticTextCLIP(nn.Module):
    def __init__(self, d_model: int = 1024, d_proj: int = 256, d_hidden: int = 512):
        super().__init__()
        # Audio branch: local temporal conv (kernel=5, stride=2) over audio_tower frames
        # to form ~0.4-0.8s phonetic phrase windows, then 2-layer MLP -> 256d
        self.audio_conv = nn.Conv1d(d_model, d_hidden, kernel_size=5, stride=2, padding=2)
        self.audio_ln = nn.LayerNorm(d_hidden)
        self.audio_proj = nn.Linear(d_hidden, d_proj)

        # Text branch: subword embedding mean + max pooling -> 2-layer MLP -> 256d
        self.text_fc1 = nn.Linear(d_model * 2, d_hidden)
        self.text_ln = nn.LayerNorm(d_hidden)
        self.text_proj = nn.Linear(d_hidden, d_proj)

        # Learnable CLIP logit scale (initialized to log(14.0))
        self.logit_scale = mx.array([math.log(14.0)], dtype=mx.float32)

    def encode_audio_windows(self, af: mx.array) -> mx.array:
        """af: [T, d_model] -> returns L2-normalized windows [N_win, d_proj]"""
        x = af[None, :, :]  # [1, T, D]
        h = nn.gelu(self.audio_ln(self.audio_conv(x)))  # [1, N_win, d_hidden]
        z = self.audio_proj(h)[0]  # [N_win, d_proj]
        norm = mx.sqrt(mx.sum(z * z, axis=-1, keepdims=True) + 1e-8)
        return z / norm

    def encode_text_batch(self, text_vecs: mx.array) -> mx.array:
        """text_vecs: [B, d_model * 2] -> returns L2-normalized [B, d_proj]"""
        h = nn.gelu(self.text_ln(self.text_fc1(text_vecs)))
        z = self.text_proj(h)
        norm = mx.sqrt(mx.sum(z * z, axis=-1, keepdims=True) + 1e-8)
        return z / norm

    def maxsim_scores(self, audio_win_emb: mx.array, text_embs: mx.array) -> mx.array:
        """audio_win_emb: [N_win, d_proj], text_embs: [M, d_proj] -> [M] max cosine similarity"""
        sim_mat = audio_win_emb @ text_embs.T  # [N_win, M]
        return mx.max(sim_mat, axis=0)


# ---------------------------------------------------------------------------
# Feature Extraction Helpers
# ---------------------------------------------------------------------------
def extract_audio_features(model, wav_path: str) -> mx.array:
    audio, sr = sf.read(wav_path, dtype="float32")
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    inp, mask, _ = model._preprocess_audio(audio)
    af = model.get_audio_features(inp, mask).astype(mx.float32)
    mx.eval(af)
    return af


def extract_text_pooled_embed(model, term: str) -> mx.array:
    ids = model._tokenizer.encode(term, add_special_tokens=False)
    if not ids:
        ids = [0]
    ids_mx = mx.array([ids], dtype=mx.int32)
    emb = model.model.embed_tokens(ids_mx)[0].astype(mx.float32)  # [L, D]
    mean_e = mx.mean(emb, axis=0)
    max_e = mx.max(emb, axis=0)
    out = mx.concatenate([mean_e, max_e], axis=0)  # [2*D]
    mx.eval(out)
    return out


def find_positive_terms(item: dict) -> list[str]:
    """Return vocab terms that actually appear in `clean_text`."""
    clean_low = item["clean_text"].lower()
    hits = []
    for v in item.get("vocab") or []:
        if v and v.lower() in clean_low:
            hits.append(v)
    return hits


def main():
    t0 = time.perf_counter()
    print(f"[CLIP] Loading {MODEL_PATH}...")
    model = load_stt(str(MODEL_PATH))
    d_model = int(model.model.embed_tokens(mx.array([[0]], dtype=mx.int32)).shape[-1])
    print(f"[CLIP] Loaded in {time.perf_counter() - t0:.1f}s (d_model={d_model})")

    manifest = json.loads(V05_MANIFEST.read_text(encoding="utf-8"))
    multi_eval = [json.loads(line) for line in MULTI_EVAL.read_text(encoding="utf-8").splitlines() if line.strip()]

    # 1. Collect positive (audio, term) pairs from v0.5-global train
    train_pairs: list[tuple[str, str, str]] = []  # (audio_path, term, language)
    all_train_terms: set[str] = set()
    for it in manifest["train"]:
        if it.get("is_clean_control"):
            continue
        pos = find_positive_terms(it)
        for term in pos:
            train_pairs.append((it["audio_path"], term, it["language"]))
            all_train_terms.add(term)

    # 2. Collect strictly UNSEEN eval pairs from both KO-EN eval and EN/JA/ZH multilingual eval
    eval_pairs: list[dict] = []
    unseen_terms: set[str] = set()

    for it in manifest["eval"]:
        if it["source"] in ("koen_unseen_vocab_en", "koen_unseen_vocab_ko", "koen_unseen_multi"):
            tv = it.get("target_vocab")
            if tv:
                eval_pairs.append({
                    "id": it["id"],
                    "source": it["source"],
                    "language": it["language"],
                    "audio_path": it["audio_path"],
                    "target": tv,
                    "clean_text": it["clean_text"],
                })
                unseen_terms.add(tv)

    for it in multi_eval:
        tv = it.get("target_vocab")
        if tv:
            eval_pairs.append({
                "id": it["id"],
                "source": it["source"],
                "language": it["language"],
                "audio_path": it["audio_path"],
                "target": tv,
                "clean_text": it["clean_text"],
            })
            unseen_terms.add(tv)

    # Verify zero overlap between train terms and unseen eval terms
    overlap = {t.lower() for t in all_train_terms} & {t.lower() for t in unseen_terms}
    if overlap:
        print(f"[Warn] Removing {len(overlap)} overlapping terms from train: {overlap}")
        train_pairs = [p for p in train_pairs if p[1].lower() not in overlap]
        all_train_terms = {p[1] for p in train_pairs}

    # Build a 200-term realistic candidate gallery (all unseen terms + train terms)
    gallery_terms = sorted(unseen_terms) + sorted(all_train_terms)
    gallery_terms = gallery_terms[:200]
    term_to_idx = {t: i for i, t in enumerate(gallery_terms)}
    print(f"[CLIP] Train pairs={len(train_pairs)} (unique terms={len(all_train_terms)})")
    print(f"[CLIP] Unseen Eval pairs={len(eval_pairs)} (unique unseen terms={len(unseen_terms)}, gallery={len(gallery_terms)})")

    # 3. Precompute frozen audio_tower features (deduplicated by wav path) and text embeddings
    print("[CLIP] Precomputing frozen audio_tower features & Qwen3 text embeddings...")
    t_pre = time.perf_counter()
    unique_wavs = sorted({p[0] for p in train_pairs} | {e["audio_path"] for e in eval_pairs})
    audio_cache: dict[str, mx.array] = {}
    for i, wp in enumerate(unique_wavs, 1):
        audio_cache[wp] = extract_audio_features(model, wp)
        if i % 400 == 0 or i == len(unique_wavs):
            print(f"       audio features {i}/{len(unique_wavs)} ({time.perf_counter() - t_pre:.1f}s)")

    all_needed_terms = sorted(all_train_terms | set(gallery_terms))
    text_cache: dict[str, mx.array] = {t: extract_text_pooled_embed(model, t) for t in all_needed_terms}
    gallery_text_mx = mx.stack([text_cache[t] for t in gallery_terms], axis=0)
    mx.eval(gallery_text_mx)
    print(f"[CLIP] Precompute done in {time.perf_counter() - t_pre:.1f}s")

    # Free base STT model memory before training projector
    del model
    mx.clear_cache()

    # 4. Initialize Acoustic-Text CLIP Projector
    clip = AcousticTextCLIP(d_model=d_model, d_proj=256, d_hidden=512)
    n_params = sum(p.size for _, p in tree_flatten(clip.parameters()))
    print(f"[CLIP] Projector params: {n_params:,} (~{n_params * 2 / (1024 * 1024):.2f} MB fp16)")

    def evaluate_gallery(tag: str) -> dict:
        t_ev = time.perf_counter()
        g_embs = clip.encode_text_batch(gallery_text_mx)  # [G, 256]
        mx.eval(g_embs)
        by_src: dict[str, list[int]] = {}
        ranks_all = []
        lat_ms = []
        for ex in eval_pairs:
            t_q = time.perf_counter()
            a_win = clip.encode_audio_windows(audio_cache[ex["audio_path"]])
            scores = clip.maxsim_scores(a_win, g_embs)
            mx.eval(scores)
            lat_ms.append((time.perf_counter() - t_q) * 1000.0)
            sc_np = np.array(scores)
            target_idx = term_to_idx[ex["target"]]
            rank = int(np.sum(sc_np > sc_np[target_idx])) + 1
            ranks_all.append(rank)
            by_src.setdefault(ex["source"], []).append(rank)

        r1 = 100.0 * sum(1 for r in ranks_all if r <= 1) / len(ranks_all)
        r5 = 100.0 * sum(1 for r in ranks_all if r <= 5) / len(ranks_all)
        r10 = 100.0 * sum(1 for r in ranks_all if r <= 10) / len(ranks_all)
        avg_ms = sum(lat_ms) / len(lat_ms)
        print(f"\n[{tag}] Unseen Gallery={len(gallery_terms)} | R@1={r1:.1f}% | R@5={r5:.1f}% | R@10={r10:.1f}% | avg_query={avg_ms:.2f}ms")
        for src, rks in sorted(by_src.items()):
            sr1 = 100.0 * sum(1 for r in rks if r <= 1) / len(rks)
            sr5 = 100.0 * sum(1 for r in rks if r <= 5) / len(rks)
            print(f"    {src:22s} (n={len(rks):2d}) -> R@1={sr1:5.1f}%  R@5={sr5:5.1f}%")
        return {"r1": r1, "r5": r5, "r10": r10, "avg_ms": avg_ms}

    # Baseline (random untrained projector)
    evaluate_gallery("Epoch 0 (Untrained)")

    # 5. Train with In-Batch InfoNCE CLIP Loss
    epochs = 20
    batch_size = 32
    steps_per_epoch = max(1, len(train_pairs) // batch_size)
    total_steps = epochs * steps_per_epoch
    optimizer = optim.AdamW(
        learning_rate=optim.cosine_decay(1.5e-3, total_steps, end=5.0e-5),
        weight_decay=0.02,
    )

    def batch_loss_fn(model_clip: AcousticTextCLIP, af_list: list[mx.array], text_batch: mx.array, labels: mx.array) -> mx.array:
        t_embs = model_clip.encode_text_batch(text_batch)  # [B_uniq, 256]
        scale = mx.clip(mx.exp(model_clip.logit_scale), 1.0, 50.0)
        rows = []
        for af in af_list:
            a_win = model_clip.encode_audio_windows(af)
            rows.append(model_clip.maxsim_scores(a_win, t_embs))
        logits = mx.stack(rows, axis=0) * scale  # [B, B_uniq]
        return nn.losses.cross_entropy(logits, labels, reduction="mean")

    loss_and_grad = nn.value_and_grad(clip, batch_loss_fn)
    rng = random.Random(42)

    print(f"\n[CLIP] Training for {epochs} epochs (batch={batch_size}, steps={total_steps})...")
    t_tr = time.perf_counter()
    for ep in range(1, epochs + 1):
        rng.shuffle(train_pairs)
        ep_loss = 0.0
        n_b = 0
        for start in range(0, len(train_pairs) - batch_size + 1, batch_size):
            batch = train_pairs[start : start + batch_size]
            # Deduplicate terms within batch so identical positive terms don't act as false negatives!
            uniq_terms = sorted({b[1] for b in batch})
            t_idx = {t: i for i, t in enumerate(uniq_terms)}
            af_list = [audio_cache[b[0]] for b in batch]
            text_mx = mx.stack([text_cache[t] for t in uniq_terms], axis=0)
            labels = mx.array([t_idx[b[1]] for b in batch], dtype=mx.int32)

            loss, grads = loss_and_grad(clip, af_list, text_mx, labels)
            optimizer.update(clip, grads)
            mx.eval(clip.parameters(), optimizer.state, loss)
            ep_loss += float(loss.item())
            n_b += 1

        if ep in (1, 5, 10, 15, 20):
            print(f"  Epoch {ep:2d}/{epochs} | train_loss={ep_loss / max(1, n_b):.4f} | elapsed={time.perf_counter() - t_tr:.1f}s")
            if ep in (5, 10, 20):
                evaluate_gallery(f"Epoch {ep}")

    # Spot check top-5 predictions on unseen examples
    print("\n--- Unseen Audio-Only Top-5 Retrieval Spot Check (200-term gallery) ---")
    g_embs = clip.encode_text_batch(gallery_text_mx)
    mx.eval(g_embs)
    for ex in [e for e in eval_pairs if e["id"] in ("en_vocab_04", "ja_vocab_en_00", "ja_vocab_kata_00", "zh_vocab_00", "koen_eval_en_000", "koen_eval_ko_000")] or eval_pairs[:8]:
        a_win = clip.encode_audio_windows(audio_cache[ex["audio_path"]])
        scores = np.array(clip.maxsim_scores(a_win, g_embs))
        top5 = np.argsort(-scores)[:5]
        top5_str = ", ".join(f"{gallery_terms[i]}({scores[i]:.2f})" for i in top5)
        print(f"  [{ex['source']:20s}] target={ex['target']:14s} | Top-5: {top5_str}")


if __name__ == "__main__":
    main()
