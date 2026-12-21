"""Pure-NumPy Audio-Text Two-Tower Retriever for Zero-Shot & Accent-Adaptive ASR Memory.

Projects both:
  1. FastConformer audio windows ([M, D_audio]) -> 128-dim L2-normalized pronunciation space
  2. Any word's UPA phoneme string (from `to_phonemes`) -> same 128-dim pronunciation space

Benefits:
  - True Cold-Start acoustic matching: even a newly typed word never spoken before
    gets a 128-dim acoustic embedding and matches spoken audio via dot product (<0.4ms).
  - 1-Shot Accent Evolution: once the user speaks/corrects the word, its item vector
    blends smoothly toward the user's real Audio Tower vector via EMA.
  - Zero ML framework dependency at runtime (pure NumPy, ~0.4 MB weights).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .acoustic_rag import extract_audio_windows
from .phoneme import to_phonemes

# Compact ASCII UPA vocabulary (covers all outputs of `to_phonemes` + pad/unk)
UPA_CHARS = " abcdefghijklmnopqrstuvwxyz0123456789'-"
UPA_TO_ID = {c: i + 1 for i, c in enumerate(UPA_CHARS)}  # 0 = PAD
UPA_VOCAB_SIZE = len(UPA_CHARS) + 2  # +1 PAD, +1 UNK
UPA_UNK_ID = len(UPA_CHARS) + 1


def encode_upa_ids(term: str, max_len: int = 32) -> np.ndarray:
    ph = to_phonemes(term)
    if not ph:
        ph = term.lower().strip()
    ids = [UPA_TO_ID.get(ch, UPA_UNK_ID) for ch in ph[:max_len]]
    if not ids:
        ids = [UPA_UNK_ID]
    return np.array(ids, dtype=np.int32)


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _l2_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(n, 1e-8)


class AudioTextTwoTower:
    """Pure-NumPy runtime for trained Audio-Text Two-Tower weights (.npz)."""

    def __init__(self, weights_path: str | Path):
        self.weights_path = Path(weights_path)
        with np.load(self.weights_path) as z:
            self.a_w1 = z["a_w1"].astype(np.float32)  # [D_in, H]
            self.a_b1 = z["a_b1"].astype(np.float32)  # [H]
            self.a_w2 = z["a_w2"].astype(np.float32)  # [H, D_out]
            self.a_b2 = z["a_b2"].astype(np.float32)  # [D_out]

            self.t_emb = z["t_emb"].astype(np.float32)    # [V, E]
            self.t_conv_w = z["t_conv_w"].astype(np.float32)  # [C_out, K, E] (MLX Conv1d layout)
            self.t_conv_b = z["t_conv_b"].astype(np.float32)  # [C_out]
            self.t_proj_w = z["t_proj_w"].astype(np.float32)  # [2*C_out, D_out]
            self.t_proj_b = z["t_proj_b"].astype(np.float32)  # [D_out]

        self.audio_dim = int(self.a_w1.shape[0])
        self.embed_dim = int(self.a_w2.shape[1])
        self._term_cache: dict[str, np.ndarray] = {}

    def encode_audio_windows(self, audio_features: np.ndarray, win: int = 6, stride: int = 3) -> np.ndarray:
        """Project FastConformer [T, D] -> L2-normalized [M, 128] query vectors."""
        wins = extract_audio_windows(audio_features, win=win, stride=stride)
        if wins.shape[0] == 0 or wins.shape[1] != self.audio_dim:
            return np.zeros((0, self.embed_dim), dtype=np.float32)
        h = _silu(wins @ self.a_w1 + self.a_b1)
        out = h @ self.a_w2 + self.a_b2
        return _l2_norm(out).astype(np.float32)

    def encode_term(self, term: str) -> np.ndarray:
        """Project any word string (KO/EN/JA/ZH) -> L2-normalized [128] item vector."""
        key = term.strip().lower()
        cached = self._term_cache.get(key)
        if cached is not None:
            return cached
        ids = encode_upa_ids(term)
        x = self.t_emb[ids]  # [L, E]
        # 1D convolution with kernel_size=3, padding=1
        k_size = self.t_conv_w.shape[1]
        pad = k_size // 2
        x_pad = np.pad(x, ((pad, pad), (0, 0)), mode="constant")
        L = x.shape[0]
        # Stack sliding windows [L, K, E]
        windows = np.stack([x_pad[i : i + k_size] for i in range(L)], axis=0)
        # tensordot over (K, E) -> [L, C_out]
        conv = np.tensordot(windows, self.t_conv_w, axes=([1, 2], [1, 2])) + self.t_conv_b
        conv = _silu(conv)
        pooled = np.concatenate([np.mean(conv, axis=0), np.max(conv, axis=0)], axis=0)  # [2*C_out]
        vec = _l2_norm((pooled @ self.t_proj_w + self.t_proj_b)[None, :])[0].astype(np.float32)
        if len(self._term_cache) < 10000:
            self._term_cache[key] = vec
        return vec

    def score_terms(self, audio_features: np.ndarray, terms: list[str]) -> dict[str, float]:
        """Compute max temporal-window cosine similarity between current audio and each candidate term."""
        if not terms:
            return {}
        q = self.encode_audio_windows(audio_features)  # [M, 128]
        if q.shape[0] == 0:
            return {t: 0.0 for t in terms}
        item_mat = np.stack([self.encode_term(t) for t in terms], axis=0)  # [K, 128]
        sims = q @ item_mat.T  # [M, K]
        max_sims = np.max(sims, axis=0)  # [K]
        return {t: float(max(0.0, s)) for t, s in zip(terms, max_sims)}
