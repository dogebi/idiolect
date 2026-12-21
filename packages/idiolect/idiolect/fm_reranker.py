"""Online Factorization Machine (FM) Reranker for Personal ASR Memory.

Pure NumPy, zero-dependency, <0.3ms inference and ~0.1ms live online update per utterance.
Learns pairwise feature interactions:
  (app_bundle x term), (prev_term x term), (lang x term), (hour_bucket x term),
  (two_tower_sim x freq), (app_bundle x prev_term), etc.

Model:
  y_hat(x) = w0 + sum_i w_i * x_i + 0.5 * sum_f [ (sum_i v_{i,f} * x_i)^2 - sum_i (v_{i,f} * x_i)^2 ]
  p(y=1 | x) = sigmoid(y_hat(x))

Trained live via per-feature AdaGrad + L2 regularization on streaming implicit/explicit feedback:
  - y = 1: term copied/accepted in utterance or corrected by user
  - y = 0: term suggested to socket but unused or edited away
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np


def _chmod_safe(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


class OnlineFMReranker:
    """Hashed-feature Online Factorization Machine with AdaGrad updates."""

    def __init__(
        self,
        storage_path: str | Path | None = None,
        *,
        num_buckets: int = 8192,
        k_dim: int = 16,
        lr: float = 0.25,
        l2_w: float = 1e-4,
        l2_v: float = 5e-4,
        seed: int = 42,
    ):
        self.storage_path = Path(storage_path) if storage_path else None
        self.num_buckets = num_buckets
        self.k_dim = k_dim
        self.lr = lr
        self.l2_w = l2_w
        self.l2_v = l2_v

        rng = np.random.default_rng(seed)
        self.w0: float = -0.35  # conservative base intercept so cold items stay balanced
        self.w: np.ndarray = np.zeros((num_buckets,), dtype=np.float32)
        self.v: np.ndarray = (rng.standard_normal((num_buckets, k_dim)) * 0.12).astype(np.float32)
        # AdaGrad accumulators
        self.g_w0: float = 1.0
        self.g_w: np.ndarray = np.ones((num_buckets,), dtype=np.float32)
        self.g_v: np.ndarray = np.ones((num_buckets, k_dim), dtype=np.float32)
        self.updates: int = 0

        # Warm prior weights for core continuous signals (so FM works well even at update=0!)
        self._init_continuous_priors()
        self._load()

    def _bucket(self, key: str) -> int:
        h = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(h, "little") % self.num_buckets

    def _init_continuous_priors(self) -> None:
        self.w[self._bucket("num:tt_sim")] = 2.40
        self.w[self._bucket("num:audio_sim")] = 2.20
        self.w[self._bucket("num:freq")] = 0.65
        self.w[self._bucket("num:recency")] = 0.55
        self.w[self._bucket("num:corr")] = 0.80
        self.w[self._bucket("num:explicit")] = 0.70

    def _load(self) -> None:
        if not self.storage_path or not self.storage_path.exists():
            return
        try:
            with np.load(self.storage_path) as z:
                if z["w"].shape == self.w.shape and z["v"].shape == self.v.shape:
                    self.w0 = float(z["w0"][0])
                    self.w = z["w"].astype(np.float32)
                    self.v = z["v"].astype(np.float32)
                    self.g_w0 = float(z["g_w0"][0])
                    self.g_w = z["g_w"].astype(np.float32)
                    self.g_v = z["g_v"].astype(np.float32)
                    self.updates = int(z["updates"][0])
        except Exception:
            pass

    def save(self) -> None:
        if not self.storage_path:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        _chmod_safe(self.storage_path.parent, 0o700)
        np.savez(
            self.storage_path,
            w0=np.array([self.w0], dtype=np.float32),
            w=self.w.astype(np.float32),
            v=self.v.astype(np.float32),
            g_w0=np.array([self.g_w0], dtype=np.float32),
            g_w=self.g_w.astype(np.float32),
            g_v=self.g_v.astype(np.float32),
            updates=np.array([self.updates], dtype=np.int64),
        )
        _chmod_safe(self.storage_path, 0o600)

    def featurize(
        self,
        *,
        term: str,
        tt_sim: float = 0.0,
        audio_sim: float = 0.0,
        freq: float = 0.0,
        recency: float = 0.0,
        corr: float = 0.0,
        explicit: bool = False,
        app: str = "",
        lang: str = "",
        prev_terms: list[str] | None = None,
        hour: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build sparse (indices, values) feature vector for FM."""
        feats: dict[int, float] = {}

        def add(k: str, val: float) -> None:
            if val == 0.0:
                return
            b = self._bucket(k)
            feats[b] = feats.get(b, 0.0) + float(val)

        t_low = term.strip().lower()
        add(f"term:{t_low}", 1.0)
        if tt_sim > 0.0:
            add("num:tt_sim", tt_sim)
        if audio_sim > 0.0:
            add("num:audio_sim", audio_sim)
        if freq > 0.0:
            add("num:freq", freq)
        if recency > 0.0:
            add("num:recency", recency)
        if corr > 0.0:
            add("num:corr", corr)
        if explicit:
            add("num:explicit", 1.0)
        if app:
            add(f"app:{app}", 1.0)
            add(f"cross:app={app}|term={t_low}", 1.0)
        if lang:
            add(f"lang:{lang}", 1.0)
            add(f"cross:lang={lang}|term={t_low}", 0.7)
        if hour is not None:
            hb = "night" if (hour < 6 or hour >= 22) else ("morning" if hour < 12 else ("afternoon" if hour < 18 else "evening"))
            add(f"hour:{hb}", 1.0)
        if prev_terms:
            for pt in prev_terms[-3:]:
                pl = pt.strip().lower()
                if pl and pl != t_low:
                    add(f"prev:{pl}", 0.8)
                    add(f"cross:prev={pl}|term={t_low}", 0.9)

        if not feats:
            return np.zeros((0,), dtype=np.int32), np.zeros((0,), dtype=np.float32)
        idxs = np.array(list(feats.keys()), dtype=np.int32)
        vals = np.array(list(feats.values()), dtype=np.float32)
        return idxs, vals

    def predict_logit_and_aux(self, idxs: np.ndarray, vals: np.ndarray) -> tuple[float, np.ndarray]:
        if idxs.size == 0:
            return self.w0, np.zeros((self.k_dim,), dtype=np.float32)
        vx = self.v[idxs] * vals[:, None]  # [F, K]
        sum_vx = np.sum(vx, axis=0)        # [K]
        sum_sq = np.sum(vx * vx, axis=0)   # [K]
        inter = 0.5 * float(np.sum(sum_vx * sum_vx - sum_sq))
        linear = float(np.dot(self.w[idxs], vals))
        return self.w0 + linear + inter, sum_vx

    def predict_proba(self, idxs: np.ndarray, vals: np.ndarray) -> float:
        logit, _ = self.predict_logit_and_aux(idxs, vals)
        logit = max(-12.0, min(12.0, logit))
        return 1.0 / (1.0 + math.exp(-logit))

    def update(self, idxs: np.ndarray, vals: np.ndarray, label: float, sample_weight: float = 1.0) -> float:
        """1-step Online AdaGrad FM update (~0.05ms on CPU)."""
        if idxs.size == 0:
            return 0.0
        logit, sum_vx = self.predict_logit_and_aux(idxs, vals)
        p = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, logit))))
        err = (p - float(label)) * float(sample_weight)

        # Update intercept w0
        self.g_w0 += err * err
        self.w0 -= (self.lr / math.sqrt(self.g_w0)) * err

        # Update linear weights w
        grad_w = err * vals + self.l2_w * self.w[idxs]
        self.g_w[idxs] += grad_w * grad_w
        self.w[idxs] -= (self.lr / np.sqrt(self.g_w[idxs])) * grad_w

        # Update latent interaction vectors V: d(y_hat)/d(v_{i,f}) = x_i * (sum_vx[f] - v_{i,f} * x_i)
        v_sub = self.v[idxs]  # [F, K]
        grad_v = err * vals[:, None] * (sum_vx[None, :] - v_sub * vals[:, None]) + self.l2_v * v_sub
        self.g_v[idxs] += grad_v * grad_v
        self.v[idxs] -= (self.lr / np.sqrt(self.g_v[idxs])) * grad_v

        self.updates += 1
        return p
