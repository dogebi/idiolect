#!/usr/bin/env python3
"""
Dedicated Persistent MLX Runtime Daemon for Idiolect-ASR (Advanced Mode).

Design goals:
  - Single warm-loaded Qwen3-ASR MLX model in Unified Memory (no per-utterance cold start)
  - Accepts raw 16kHz Float32 PCM over loopback HTTP (127.0.0.1:18432)
  - Pads 0.22s silence before/after PCM to prevent first-syllable clipping
  - Applies Idiolect `system_prompt` (`mode=clean|structured | vocab=...`)
  - Clears Metal cache after every inference to prevent latency drift
  - Auto-unloads model after configurable idle timeout to save RAM
  - Silent Self-Improving Personal LoRA (r=4, ~2.2MB):
      * /capture_correction extracts anonymized audio_tower features and discards raw PCM immediately
      * /train_personal updates personal_lora.safetensors in ~15s and hot-reloads in place
      * Auto-trains silently in background once >= auto_train_threshold new corrections accumulate
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
import soundfile as sf
from huggingface_hub import snapshot_download
from mlx.utils import tree_flatten, tree_map
from mlx_audio.stt import load as load_stt
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import linear_to_lora_layers

try:
    from idiolect import (
        AudioRAGPipeline,
        AudioTextTwoTower,
        EngineContext,
        MemoryRecommender,
        PersonalPhonemeLexicon,
        audio_verified_post_rescue,
        to_phonemes,
        weighted_phoneme_similarity,
    )
    _HAS_IDIOLECT_CORE = True
except Exception:
    _HAS_IDIOLECT_CORE = False

try:
    _SCRIPTS_DIR = str(Path(__file__).resolve().parent)
    if _SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, _SCRIPTS_DIR)
    from idiolect_nano_tcpgen import IdiolectNanoRuntime
    _HAS_NANO_TCPGEN = True
except Exception:
    _HAS_NANO_TCPGEN = False

_COHERE_LANG_MAP = {
    "Korean": "ko",
    "English": "en",
    "Japanese": "ja",
    "Chinese": "zh",
}

_KO_PARTICLES = (
    "에서는", "으로는", "에게는", "한테는", "까지는", "부터는",
    "에서", "으로", "에게", "한테", "까지", "부터", "처럼", "보다", "이랑", "하고", "에도", "에는",
    "은", "는", "이", "가", "을", "를", "의", "에", "로", "도", "만", "랑", "과", "와",
)
_KO_HESITATION_FILLERS = frozenset({"어", "음", "으음"})


def _split_ko_particle(word: str) -> tuple[str, str, str]:
    m = re.match(r"^(.*?)([.,?!…]*)$", word)
    body, punct = (m.group(1), m.group(2)) if m else (word, "")
    for p in _KO_PARTICLES:
        if len(body) > len(p) + 1 and body.endswith(p):
            return body[: -len(p)], p, punct
    return body, "", punct

PERSONAL_LORA_CONFIG = {
    "rank": 4,
    "scale": 1.0,
    "dropout": 0.0,
    "keys": [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    ],
}


def collapse_repetition_loop(text: str) -> str:
    """Trim runaway ASR repetition loops (a >=4-char phrase repeated >=3 times consecutively) without touching normal speech."""
    if len(text) < 24:
        return text
    out = re.sub(r"(.{4,64}?)\1{2,}", r"\1", text)
    return out.strip()


_LEADING_HESITATION_RE = re.compile(
    r"^(?:(?:저기요?|어+|음+|으음|그니까|그러니까|아니)\s+)?(?:그\s+(?=약간|조금|진짜|메일|화요일|월요일|수요일|목요일|금요일|내일|오늘|파일|결론|제가|우리)|(?:저기요?|저기)\s+그\s+|그러니까\s+(?=결론|그래서|내일|오늘))"
)
_SELF_REPAIR_ANIDA_RE = re.compile(r"^.{1,20}?\s+(?:하\s+)?아니다[.,]?\s+(?:그\s+)?(.+)$")
_SELF_REPAIR_COUNT_RE = re.compile(r"(\d+\s*(?:개|명|시|분|원|번))\s*아니면\s*(\d+\s*(?:개|명|시|분|원|번))")


def clean_korean_disfluency(text: str) -> str:
    """Conservative Korean spoken hesitation & self-repair cleanup (zero over-deletion)."""
    s = text.strip()
    if not s:
        return s
    m = _SELF_REPAIR_ANIDA_RE.match(s)
    if m and len(m.group(1).strip()) >= 4:
        s = m.group(1).strip()
    s = _SELF_REPAIR_COUNT_RE.sub(r"\2", s)
    s = _LEADING_HESITATION_RE.sub("", s).strip()
    return s


def format_system_prompt(
    mode: str,
    vocab_list: list[str],
    style: str = "",
    context: str = "",
) -> str:
    m = (mode or "clean").strip().lower()
    if m not in ("clean", "verbatim", "structured"):
        m = "clean"
    parts = [f"mode={m}"]
    s = (style or "").strip().lower()
    if s == "casual":
        parts.append("style=casual")
    cleaned = [v.strip() for v in vocab_list if v and v.strip()]
    if cleaned:
        parts.append("vocab=" + ", ".join(cleaned[:14]))
    ctx = " ".join((context or "").split()).strip()
    if ctx:
        parts.append("ctx=" + ctx[:80])
    return " | ".join(parts)


SUPPORTED_LANGUAGES = ("Korean", "English", "Japanese", "Chinese")

_EN_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z0-9]+|[-_][A-Za-z0-9]+)*")
_KO_TERM_RE = re.compile(r"[가-힣]{2,12}")
_JA_KATA_RE = re.compile(r"[\u30a0-\u30ff]{2,16}")
_CJK_TERM_RE = re.compile(r"[\u4e00-\u9fff]{2,8}")
_STOPWORDS = {
    "the", "and", "for", "with", "this", "that", "from", "have", "will", "your", "just", "like",
    "오늘", "내일", "어제", "지금", "그냥", "일단", "진짜", "정말", "너무", "조금", "많이", "다시",
    "해서", "하고", "하는", "있는", "없는", "되는", "같은", "이런", "저런", "그런", "우리", "제가",
    "내가", "여기", "거기", "저기", "이거", "그거", "저거", "이제", "그리고", "그래서", "그런데",
    "거야", "해야", "필요", "없이", "말한", "거였거든", "나와가지고", "나왔어", "같아", "같은데",
    "있어", "없어", "돼야", "되면", "하면", "하는", "하게", "해야지", "어쩔", "것들", "뭔가", "약간",
}
_KO_VERB_ENDINGS = ("가지고", "였거든", "거든", "잖아", "는데", "지만", "해서", "하고", "하면", "해야", "되는", "된", "할", "한")


def _chmod_safe(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def extract_audio_windows(af_np: np.ndarray, win: int = 6, stride: int = 3) -> np.ndarray:
    """Slice audio_tower output [T, D] into L2-normalized ~0.5s temporal windows [M, D]."""
    if af_np.ndim != 2 or af_np.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float32)
    af = af_np.astype(np.float32, copy=False)
    t_len = af.shape[0]
    if t_len <= win:
        chunks = [af.mean(axis=0)]
    else:
        chunks = [af[i : i + win].mean(axis=0) for i in range(0, t_len - win + 1, stride)]
        if (t_len - win) % stride != 0:
            chunks.append(af[-win:].mean(axis=0))
    mat = np.stack(chunks, axis=0)
    norms = np.linalg.norm(mat, axis=-1, keepdims=True) + 1e-8
    return (mat / norms).astype(np.float32)


def _spoken_char_weight(ch: str) -> float:
    if ch.isspace():
        return 0.25
    o = ord(ch)
    if 0xAC00 <= o <= 0xD7A3 or 0x30A0 <= o <= 0x30FF or 0x3040 <= o <= 0x309F or 0x4E00 <= o <= 0x9FFF:
        return 1.0
    if ch.isascii() and ch.isalnum():
        return 0.45
    return 0.0


def extract_term_audio_vector(
    af_np: np.ndarray,
    text: str,
    term: str,
    *,
    two_tower=None,
    min_win: int = 3,
    max_win: int = 10,
) -> np.ndarray | None:
    """Slice a syllable-proportional audio window for `term` inside `text` (with optional Two-Tower peak refinement)."""
    if af_np.ndim != 2 or af_np.shape[0] == 0:
        return None
    af = af_np.astype(np.float32, copy=False)
    t_len = af.shape[0]
    pad = min(2, t_len // 8)
    active_start = pad
    active_end = max(active_start + 1, t_len - pad)
    active_len = active_end - active_start

    clean_text = (text or "").strip()
    clean_term = (term or "").strip()
    if not clean_text or not clean_term or active_len <= min_win:
        v = af[active_start:active_end].mean(axis=0)
        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)

    cum_w = [0.0]
    for ch in clean_text:
        cum_w.append(cum_w[-1] + _spoken_char_weight(ch))
    total_w = cum_w[-1]

    pos = clean_text.lower().find(clean_term.lower())
    if pos >= 0 and total_w > 0.0:
        end_pos = pos + len(clean_term)
        r0 = cum_w[pos] / total_w
        r1 = cum_w[end_pos] / total_w
        f0 = active_start + int(math.floor(r0 * active_len))
        f1 = active_start + int(math.ceil(r1 * active_len))
        term_w = max(1.0, cum_w[end_pos] - cum_w[pos])
        target_w = max(min_win, min(max_win, int(round(term_w * 1.8))))
        cur_w = max(1, f1 - f0)
        if cur_w < target_w:
            grow = target_w - cur_w
            f0 = max(active_start, f0 - grow // 2)
            f1 = min(active_end, f0 + target_w)
            f0 = max(active_start, f1 - target_w)
        elif cur_w > max_win:
            mid = (f0 + f1) // 2
            f0 = max(active_start, mid - max_win // 2)
            f1 = min(active_end, f0 + max_win)
    else:
        target_w = max(min_win, min(max_win, 6))
        mid = active_start + active_len // 2
        f0 = max(active_start, mid - target_w // 2)
        f1 = min(active_end, f0 + target_w)

    # Optional Two-Tower peak refinement within a ±25% search margin around the proportional span
    if two_tower is not None and active_len >= min_win + 2:
        margin = max(2, int(round(active_len * 0.20)))
        s0 = max(active_start, f0 - margin)
        s1 = min(active_end, f1 + margin)
        win_len = max(min_win, min(max_win, f1 - f0))
        sub = af[s0:s1]
        if sub.shape[0] > win_len:
            try:
                q = two_tower.encode_audio_windows(sub, win=win_len, stride=2)
                if q.shape[0] > 0:
                    item_v = two_tower.encode_term(clean_term)
                    best_i = int(np.argmax(q @ item_v))
                    starts = list(range(0, sub.shape[0] - win_len + 1, 2))
                    if starts[-1] + win_len < sub.shape[0]:
                        starts.append(sub.shape[0] - win_len)
                    if best_i < len(starts):
                        bf0 = s0 + starts[best_i]
                        bf1 = min(active_end, bf0 + win_len)
                        v = af[bf0:bf1].mean(axis=0)
                        return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)
            except Exception:
                pass

    v = af[f0:f1].mean(axis=0)
    return (v / (np.linalg.norm(v) + 1e-8)).astype(np.float32)


def extract_salient_terms(text: str, max_terms: int = 6) -> list[str]:
    """Extract salient proper nouns / domain terms across EN, KO, JA, ZH."""
    seen: set[str] = set()
    out: list[str] = []

    def add(tok: str):
        tok = tok.strip()
        low = tok.lower()
        if len(tok) < 2 or low in _STOPWORDS or low in seen:
            return
        seen.add(low)
        out.append(tok)

    for m in _EN_TERM_RE.findall(text):
        add(m)
    for m in _JA_KATA_RE.findall(text):
        add(m)
    for m in _KO_TERM_RE.findall(text):
        if any(m.endswith(e) for e in _KO_VERB_ENDINGS) and len(m) >= 3:
            continue
        for p in ("에서는", "으로", "에서", "에게", "이랑", "부터", "까지", "처럼", "보다", "라고", "은", "는", "이", "가", "을", "를", "에", "로", "도", "만", "의", "랑"):
            if len(m) > len(p) + 1 and m.endswith(p):
                m = m[: -len(p)]
                break
        add(m)
    for m in _CJK_TERM_RE.findall(text):
        add(m)
    return out[:max_terms]


class AcousticRAGMemory:
    """
    Zero-rule Phonetic/Acoustic RAG over frozen Qwen3-ASR `audio_tower` windows.
    - Stores L2-normalized ~0.5s audio_tower windows paired with (term, app_bundle, language).
    - Merges near-identical pronunciations (>= 0.94 cos) into running centroids.
    - Uses Per-Window Temporal NMS on retrieval so duplicate cross-script entries
      (e.g. Docker / 도커 / ドッカー) naturally compete per time window and only the
      current app & language's preferred form wins without any hardcoded rules.
    """

    def __init__(self, rag_dir: Path, max_entries: int = 4000):
        self.rag_dir = rag_dir
        self.max_entries = max_entries
        self.vec_path = rag_dir / "vectors.npy"
        self.meta_path = rag_dir / "meta.json"
        self.rag_dir.mkdir(parents=True, exist_ok=True)
        _chmod_safe(self.rag_dir, 0o700)

        self.vectors: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self.meta: list[dict] = []
        self._load()

    def _load(self) -> None:
        if self.vec_path.exists() and self.meta_path.exists():
            try:
                vecs = np.load(str(self.vec_path)).astype(np.float32)
                meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
                if vecs.ndim == 2 and len(meta) == vecs.shape[0]:
                    self.vectors = vecs
                    self.meta = meta
            except Exception:
                self.vectors = np.zeros((0, 0), dtype=np.float32)
                self.meta = []

    def _save(self) -> None:
        if self.vectors.size == 0 or not self.meta:
            return
        np.save(str(self.vec_path), self.vectors.astype(np.float16))
        _chmod_safe(self.vec_path, 0o600)
        self.meta_path.write_text(json.dumps(self.meta, ensure_ascii=False), encoding="utf-8")
        _chmod_safe(self.meta_path, 0o600)

    def add_utterance(
        self,
        af_np: np.ndarray,
        text: str,
        app_bundle: str = "",
        language: str = "Korean",
        is_correction: bool = False,
        terms: list[str] | None = None,
        two_tower=None,
    ) -> int:
        terms = terms if terms is not None else extract_salient_terms(text)
        if not terms:
            return 0
        if af_np.ndim != 2 or af_np.shape[0] == 0:
            return 0
        dim = int(af_np.shape[1])
        # Auto-reset if audio encoder dimension changed (e.g. Qwen3-ASR 1024 <-> Cohere Nano 768)
        if self.vectors.size > 0 and self.vectors.shape[1] != dim:
            self.vectors = np.zeros((0, 0), dtype=np.float32)
            self.meta = []

        now_ts = int(time.time())
        if self.vectors.size == 0 or self.vectors.shape[1] != dim:
            self.vectors = np.zeros((0, dim), dtype=np.float32)
            self.meta = []

        new_vecs: list[np.ndarray] = []
        new_meta: list[dict] = []
        updated = False

        for term in terms[:6]:
            w_vec = extract_term_audio_vector(af_np, text, term, two_tower=two_tower)
            if w_vec is None or w_vec.shape[0] != dim:
                continue

            merged = False
            if self.vectors.shape[0] > 0:
                sims = self.vectors @ w_vec
                best_i = int(np.argmax(sims))
                if (
                    float(sims[best_i]) >= 0.94
                    and self.meta[best_i]["term"] == term
                    and self.meta[best_i]["app_bundle"] == app_bundle
                    and self.meta[best_i]["language"] == language
                ):
                    cnt = int(self.meta[best_i].get("count", 1))
                    centroid = (self.vectors[best_i] * cnt + w_vec) / (cnt + 1)
                    centroid = centroid / (np.linalg.norm(centroid) + 1e-8)
                    self.vectors[best_i] = centroid
                    self.meta[best_i]["count"] = cnt + 1
                    self.meta[best_i]["updated_at"] = now_ts
                    if is_correction:
                        self.meta[best_i]["is_correction"] = True
                    merged = True
                    updated = True

            if not merged:
                new_vecs.append(w_vec)
                new_meta.append({
                    "term": term,
                    "app_bundle": app_bundle,
                    "language": language,
                    "count": 1,
                    "is_correction": is_correction,
                    "updated_at": now_ts,
                })

        if new_vecs:
            add_mat = np.stack(new_vecs, axis=0)
            self.vectors = np.concatenate([self.vectors, add_mat], axis=0) if self.vectors.shape[0] > 0 else add_mat
            self.meta.extend(new_meta)
            updated = True

        if self.vectors.shape[0] > self.max_entries:
            overflow = self.vectors.shape[0] - self.max_entries
            self.vectors = self.vectors[overflow:]
            self.meta = self.meta[overflow:]
            updated = True

        if updated:
            self._save()
        return len(new_vecs)

    def consolidate(self, *, max_clusters_per_term: int = 3) -> dict:
        """Zero Hard-Drop online K-means consolidation: keeps up to `max_clusters_per_term`
        multi-modal pronunciation prototypes per (term, app_bundle, language) by greedily
        merging the closest pair whenever a group exceeds K."""
        if self.vectors.shape[0] == 0 or not self.meta:
            return {"before": 0, "after": 0, "pruned": 0, "merged": 0}
        before = len(self.meta)
        groups: dict[tuple[str, str, str], list[int]] = {}
        for i, m in enumerate(self.meta):
            key = (m.get("term", "").lower(), m.get("app_bundle", ""), m.get("language", ""))
            groups.setdefault(key, []).append(i)

        kept_vecs: list[np.ndarray] = []
        kept_meta: list[dict] = []
        merged = 0

        for _, idxs in groups.items():
            clusters: list[tuple[np.ndarray, dict]] = [
                (self.vectors[i].astype(np.float32), dict(self.meta[i])) for i in idxs
            ]
            while len(clusters) > max_clusters_per_term:
                mat = np.stack([c[0] for c in clusters], axis=0)
                sims = mat @ mat.T
                np.fill_diagonal(sims, -2.0)
                flat_idx = int(np.argmax(sims))
                ci, cj = divmod(flat_idx, len(clusters))
                if ci > cj:
                    ci, cj = cj, ci
                v1, m1 = clusters[ci]
                v2, m2 = clusters.pop(cj)
                c1 = max(1, int(m1.get("count", 1)))
                c2 = max(1, int(m2.get("count", 1)))
                nv = (v1 * c1 + v2 * c2) / (c1 + c2)
                nv /= max(float(np.linalg.norm(nv)), 1e-8)
                m1["count"] = c1 + c2
                m1["is_correction"] = bool(m1.get("is_correction") or m2.get("is_correction"))
                m1["updated_at"] = max(int(m1.get("updated_at", 0)), int(m2.get("updated_at", 0)))
                clusters[ci] = (nv.astype(np.float32), m1)
                merged += 1
            for cv, cm in clusters:
                kept_vecs.append(cv)
                kept_meta.append(cm)

        if kept_vecs:
            self.vectors = np.stack(kept_vecs, axis=0)
            self.meta = kept_meta
            if merged > 0:
                self._save()
        return {"before": before, "after": len(self.meta), "pruned": 0, "merged": merged}

    def retrieve(
        self,
        af_np: np.ndarray,
        app_bundle: str = "",
        language: str = "Korean",
        max_terms: int = 6,
        min_cos: float = 0.72,
    ) -> list[str]:
        """Per-Window Temporal NMS retrieval (<0.5ms)."""
        if self.vectors.shape[0] == 0 or not self.meta:
            return []
        q_wins = extract_audio_windows(af_np)
        if q_wins.shape[0] == 0 or q_wins.shape[1] != self.vectors.shape[1]:
            return []

        cos_mat = q_wins @ self.vectors.T  # [M, N]
        bonuses = np.zeros(len(self.meta), dtype=np.float32)
        for j, m in enumerate(self.meta):
            b = 0.0
            if app_bundle and m.get("app_bundle") == app_bundle:
                b += 0.15
            if language and m.get("language") == language:
                b += 0.08
            if m.get("is_correction"):
                b += 0.05
            b += min(0.04, 0.01 * math.log1p(int(m.get("count", 1))))
            bonuses[j] = b

        term_best_score: dict[str, float] = {}
        for m_idx in range(cos_mat.shape[0]):
            row_cos = cos_mat[m_idx]
            valid = np.where(row_cos >= min_cos)[0]
            if valid.size == 0:
                continue
            row_scores = row_cos[valid] + bonuses[valid]
            winner_local = int(np.argmax(row_scores))
            winner_idx = int(valid[winner_local])
            winner_score = float(row_scores[winner_local])
            term = self.meta[winner_idx]["term"]
            if term not in term_best_score or winner_score > term_best_score[term]:
                term_best_score[term] = winner_score

        ranked = sorted(term_best_score.items(), key=lambda kv: -kv[1])
        return [t for t, _ in ranked[:max_terms]]

    def build_2d_map(self, max_nodes: int = 120, two_tower=None) -> dict:
        """Project stored acoustic word centroids into 2D phonetic space (Two-Tower 128-dim + UPA phoneme similarity)."""
        if self.vectors.shape[0] == 0 or not self.meta:
            return {"nodes": [], "edges": [], "total_vectors": 0}

        # Aggregate windows by (term.lower(), language) into clean per-term centroids
        grouped: dict[tuple[str, str], dict] = {}
        for idx, m in enumerate(self.meta):
            term = m.get("term", "").strip()
            lang = m.get("language", "Korean")
            if not term:
                continue
            key = (term.lower(), lang)
            cnt = max(1, int(m.get("count", 1)))
            vec = self.vectors[idx]
            if key not in grouped:
                grouped[key] = {
                    "term": term,
                    "language": lang,
                    "app_bundle": m.get("app_bundle", ""),
                    "count": cnt,
                    "is_correction": bool(m.get("is_correction", False)),
                    "vec_sum": vec * cnt,
                    "updated_at": int(m.get("updated_at", 0)),
                }
            else:
                g = grouped[key]
                g["count"] += cnt
                g["vec_sum"] = g["vec_sum"] + vec * cnt
                g["is_correction"] = g["is_correction"] or bool(m.get("is_correction", False))
                if int(m.get("updated_at", 0)) >= g["updated_at"]:
                    g["updated_at"] = int(m.get("updated_at", 0))
                    if m.get("app_bundle"):
                        g["app_bundle"] = m["app_bundle"]

        items = sorted(grouped.values(), key=lambda g: (-g["count"], -g["updated_at"]))[:max_nodes]
        if not items:
            return {"nodes": [], "edges": [], "total_vectors": len(self.meta)}

        raw_mat = np.stack([g["vec_sum"] / (np.linalg.norm(g["vec_sum"]) + 1e-8) for g in items], axis=0).astype(np.float32)
        n = raw_mat.shape[0]

        # Project raw 1024-dim audio_tower centroids into speaker/noise-invariant 128-dim Two-Tower phonetic space when available
        proj_mat = raw_mat
        used_tt = False
        if two_tower is not None and raw_mat.shape[1] == getattr(two_tower, "audio_dim", -1):
            try:
                tt_vecs = []
                for idx_i, g in enumerate(items):
                    a_vec = two_tower.encode_audio_windows(raw_mat[idx_i : idx_i + 1], win=1, stride=1)[0]
                    t_vec = two_tower.encode_term(g["term"])
                    # Blend spoken acoustic projection with canonical phonetic anchor for clean pronunciation topology
                    blended = 0.65 * a_vec + 0.35 * t_vec
                    blended = blended / (np.linalg.norm(blended) + 1e-8)
                    tt_vecs.append(blended)
                proj_mat = np.stack(tt_vecs, axis=0).astype(np.float32)
                used_tt = True
            except Exception:
                proj_mat = raw_mat

        if n == 1:
            coords = np.array([[0.0, 0.0]], dtype=np.float32)
        elif n == 2:
            coords = np.array([[-0.42, 0.0], [0.42, 0.0]], dtype=np.float32)
        else:
            centered = proj_mat - proj_mat.mean(axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            proj = centered @ vt[:2].T  # [N, 2]
            max_abs = float(np.max(np.abs(proj))) + 1e-6
            # Avoid stretching tiny graphs (3~6 nodes) to the extreme edges
            span_scale = min(0.84, 0.36 + 0.08 * n)
            coords = (proj / max_abs) * span_scale

        # Pairwise phonetic-acoustic similarity matrix
        cos_mat = proj_mat @ proj_mat.T
        if _HAS_IDIOLECT_CORE:
            phs = [to_phonemes(g["term"]) for g in items]
            ph_mat = np.zeros((n, n), dtype=np.float32)
            for i in range(n):
                for j in range(i + 1, n):
                    s = float(weighted_phoneme_similarity(phs[i], phs[j])) if (phs[i] and phs[j]) else 0.0
                    ph_mat[i, j] = s
                    ph_mat[j, i] = s
            sim_mat = (0.65 * cos_mat + 0.35 * ph_mat) if used_tt else (0.45 * cos_mat + 0.55 * ph_mat)
        else:
            ph_mat = None
            sim_mat = cos_mat
        np.fill_diagonal(sim_mat, -1.0)

        nodes = []
        edge_set: set[tuple[int, int]] = set()
        edges = []

        for i, g in enumerate(items):
            order = np.argsort(-sim_mat[i])
            neighbors = []
            for j in order[:8]:
                ji = int(j)
                sim = float(sim_mat[i, ji])
                if sim <= 0.10:
                    continue
                neighbors.append({"term": items[ji]["term"], "similarity": round(sim, 3)})
                # Link ONLY genuinely phonetically similar words (blocks same-speaker raw-vector false links)
                ph_ok = (ph_mat is None) or (float(ph_mat[i, ji]) >= 0.48) or (used_tt and float(cos_mat[i, ji]) >= 0.74)
                if len(neighbors) <= 2 and sim >= 0.62 and ph_ok:
                    a, b = (i, ji) if i < ji else (ji, i)
                    if (a, b) not in edge_set:
                        edge_set.add((a, b))
                        edges.append({"from": a, "to": b, "similarity": round(sim, 3)})

            nodes.append({
                "id": i,
                "term": g["term"],
                "language": g["language"],
                "app_bundle": g["app_bundle"],
                "count": g["count"],
                "is_correction": g["is_correction"],
                "x": round(float(coords[i, 0]), 4),
                "y": round(float(coords[i, 1]), 4),
                "neighbors": neighbors,
            })

        return {"nodes": nodes, "edges": edges, "total_vectors": len(self.meta)}


class MLXRuntimeState:
    def __init__(self, model_dir: str, personal_dir: str, idle_sleep_seconds: int = 300, auto_train_threshold: int = 8):
        self.lock = threading.Lock()
        self.model_dir = Path(model_dir)
        self.personal_dir = Path(personal_dir)
        self.samples_dir = self.personal_dir / "samples"
        self.adapter_path = self.personal_dir / "personal_lora.safetensors"
        self.audio_adapter_path = self.personal_dir / "personal_audio_lora.safetensors"
        self.audio_ln_path = self.personal_dir / "personal_audio_ln.safetensors"
        self.state_path = self.personal_dir / "personal_state.json"
        self.personal_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        _chmod_safe(self.personal_dir, 0o700)
        _chmod_safe(self.samples_dir, 0o700)
        self.acoustic_rag = AcousticRAGMemory(self.personal_dir / "acoustic_rag")
        self.recommender = (
            MemoryRecommender(storage_dir=self.personal_dir / "recommender")
            if _HAS_IDIOLECT_CORE
            else None
        )
        # Personalized Audio RAG V4 pipeline (Two-Tower + 1-Shot Accent EMA + Wide+FM + Confirmed-Only Phonetic NMS)
        self.rag_pipeline = AudioRAGPipeline(storage_dir=self.personal_dir) if _HAS_IDIOLECT_CORE else None

        self.idle_sleep_seconds = max(30, idle_sleep_seconds)
        self.auto_train_threshold = max(3, auto_train_threshold)
        self.model = None
        self.nano_tcpgen = None
        self.lora_attached = False
        self._orig_audio_ln: dict | None = None
        self.last_used_at = time.monotonic()
        self.last_latency_ms = 0.0
        self.is_downloading = False
        self.download_error: str | None = None
        self.is_training_personal = False
        self._auto_retrained_for_model = ""
        self.personal_train_step = 0
        self.personal_train_total_steps = 0
        self.personal_train_loss = 0.0
        self.last_personal_error: str | None = None

        self._watchdog = threading.Thread(target=self._idle_loop, daemon=True)
        self._watchdog.start()

    def _read_personal_state(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"trained_sample_count": 0, "last_trained_sample_id": "", "last_trained_at": ""}

    def _write_personal_state(self, data: dict) -> None:
        self.state_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        _chmod_safe(self.state_path, 0o600)

    def _list_sample_jsons(self) -> list[Path]:
        if not self.samples_dir.exists():
            return []
        return sorted(self.samples_dir.glob("*.json"))

    def _count_pending_samples(self, all_jsons: list[Path], pstate: dict, compatible: bool) -> int:
        if not compatible:
            return len(all_jsons)
        last_id = str(pstate.get("last_trained_sample_id", "") or "")
        if last_id:
            return sum(1 for jp in all_jsons if jp.stem > last_id)
        trained_cnt = int(pstate.get("trained_sample_count", 0))
        return max(0, len(all_jsons) - trained_cnt)

    def _idle_loop(self) -> None:
        while True:
            time.sleep(15)
            with self.lock:
                if (
                    self.model is not None
                    and not self.is_training_personal
                    and (time.monotonic() - self.last_used_at) > self.idle_sleep_seconds
                ):
                    self._unload_locked()

    def _unload_locked(self) -> None:
        self.model = None
        self.nano_tcpgen = None
        self.lora_attached = False
        self._orig_audio_ln: dict | None = None
        try:
            mx.clear_cache()
        except Exception:
            pass

    def _attach_personal_lora_locked(self, load_existing: bool = True) -> None:
        if self.model is None:
            return
        if not self.lora_attached:
            self.model.freeze()
            linear_to_lora_layers(
                self.model.model,
                num_layers=len(self.model.model.layers),
                config=PERSONAL_LORA_CONFIG,
            )
            # Also attach Personal LoRA (r=4) to the top 2 audio_tower Transformer blocks + proj1/proj2
            # so voice timbre, pronunciation slurring, and Acoustic RAG embeddings adapt directly!
            if hasattr(self.model, "audio_tower"):
                at = self.model.audio_tower
                if hasattr(at, "layers") and len(at.layers) >= 2:
                    for layer in at.layers[-2:]:
                        sa = getattr(layer, "self_attn", None)
                        if sa is not None:
                            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                                base_mod = getattr(sa, proj_name, None)
                                if base_mod is not None and not isinstance(base_mod, LoRALinear):
                                    setattr(sa, proj_name, LoRALinear.from_base(base_mod, r=4, scale=1.0, dropout=0.05))
                for p_name in ("proj1", "proj2"):
                    base_p = getattr(at, p_name, None)
                    if base_p is not None and not isinstance(base_p, LoRALinear):
                        setattr(at, p_name, LoRALinear.from_base(base_p, r=4, scale=1.0, dropout=0.05))
            self.lora_attached = True
        if load_existing and self.adapter_path.exists():
            self.model.model.load_weights(str(self.adapter_path), strict=False)
            if self.audio_adapter_path.exists() and hasattr(self.model, "audio_tower"):
                self.model.audio_tower.load_weights(str(self.audio_adapter_path), strict=False)
            mx.eval(self.model.parameters())

    def _snapshot_audio_ln_locked(self) -> None:
        if self.model is None or not hasattr(self.model, "audio_tower"):
            return
        at = self.model.audio_tower
        snap = {}
        for idx, layer in enumerate(at.layers):
            snap[f"layers.{idx}.self_attn_layer_norm.weight"] = mx.array(layer.self_attn_layer_norm.weight)
            snap[f"layers.{idx}.self_attn_layer_norm.bias"] = mx.array(layer.self_attn_layer_norm.bias)
            snap[f"layers.{idx}.final_layer_norm.weight"] = mx.array(layer.final_layer_norm.weight)
            snap[f"layers.{idx}.final_layer_norm.bias"] = mx.array(layer.final_layer_norm.bias)
        snap["ln_post.weight"] = mx.array(at.ln_post.weight)
        snap["ln_post.bias"] = mx.array(at.ln_post.bias)
        mx.eval(*snap.values())
        self._orig_audio_ln = snap

    def _restore_audio_ln_locked(self) -> None:
        if self._orig_audio_ln is None or self.model is None or not hasattr(self.model, "audio_tower"):
            return
        at = self.model.audio_tower
        snap = self._orig_audio_ln
        for idx, layer in enumerate(at.layers):
            layer.self_attn_layer_norm.weight = mx.array(snap[f"layers.{idx}.self_attn_layer_norm.weight"])
            layer.self_attn_layer_norm.bias = mx.array(snap[f"layers.{idx}.self_attn_layer_norm.bias"])
            layer.final_layer_norm.weight = mx.array(snap[f"layers.{idx}.final_layer_norm.weight"])
            layer.final_layer_norm.bias = mx.array(snap[f"layers.{idx}.final_layer_norm.bias"])
        at.ln_post.weight = mx.array(snap["ln_post.weight"])
        at.ln_post.bias = mx.array(snap["ln_post.bias"])
        mx.eval(at.parameters())

    def _load_personal_audio_ln_locked(self) -> bool:
        if not self.audio_ln_path.exists() or self.model is None or not hasattr(self.model, "audio_tower"):
            return False
        try:
            self.model.audio_tower.load_weights(str(self.audio_ln_path), strict=False)
            mx.eval(self.model.audio_tower.parameters())
            return True
        except Exception as exc:
            print(f"[IdiolectMLX] Failed loading personal_audio_ln: {exc}", flush=True)
            return False

    def _save_personal_audio_ln_locked(self) -> None:
        if self.model is None or not hasattr(self.model, "audio_tower"):
            return
        at = self.model.audio_tower
        weights = {}
        for idx, layer in enumerate(at.layers):
            weights[f"layers.{idx}.self_attn_layer_norm.weight"] = layer.self_attn_layer_norm.weight
            weights[f"layers.{idx}.self_attn_layer_norm.bias"] = layer.self_attn_layer_norm.bias
            weights[f"layers.{idx}.final_layer_norm.weight"] = layer.final_layer_norm.weight
            weights[f"layers.{idx}.final_layer_norm.bias"] = layer.final_layer_norm.bias
        weights["ln_post.weight"] = at.ln_post.weight
        weights["ln_post.bias"] = at.ln_post.bias
        mx.save_safetensors(str(self.audio_ln_path), weights)
        _chmod_safe(self.audio_ln_path, 0o600)

    def _extract_audio_h0_and_features_locked(self, padded_audio: np.ndarray) -> tuple[mx.array, mx.array, int]:
        """Run audio_tower conv front-end to get h0 [T, 896] + base audio_features [T, 1024] for 18-layer LN adaptation."""
        inp, mask, num_audio_tokens = self.model._preprocess_audio(padded_audio)
        at = self.model.audio_tower

        if mask is not None:
            feature_lens = mask.sum(axis=-1).astype(mx.int32)
        else:
            feature_lens = mx.array([inp.shape[-1]] * inp.shape[0], dtype=mx.int32)
        feature_lens_np = np.array(feature_lens)
        chunk_size = at.n_window * 2
        chunk_num = np.ceil(feature_lens_np / chunk_size).astype(np.int32)
        chunk_lengths = []
        chunks = []
        for i in range(len(feature_lens_np)):
            feat = inp[i]
            feat_len = int(feature_lens_np[i])
            pos = 0
            for j in range(int(chunk_num[i])):
                rem = feat_len % chunk_size
                clen = (chunk_size if rem == 0 else rem) if j == int(chunk_num[i]) - 1 else chunk_size
                chunk_lengths.append(clen)
                chunks.append(feat[:, pos : pos + clen])
                pos += clen
        max_clen = int(max(chunk_lengths))
        padded_chunks = [
            mx.pad(c, [(0, 0), (0, max_clen - int(clen))]) if int(clen) < max_clen else c
            for c, clen in zip(chunks, chunk_lengths)
        ]
        padded_feat = mx.stack(padded_chunks, axis=0)
        x = padded_feat[:, :, :, None]
        x = nn.gelu(at.conv2d1(x))
        x = nn.gelu(at.conv2d2(x))
        x = nn.gelu(at.conv2d3(x))
        b, f, t, c = x.shape
        x = at.conv_out(x.transpose(0, 2, 3, 1).reshape(b, t, c * f))
        x = x + at.positional_embedding(x.shape[1])[None, :, :]

        def _out_len(n_in: int) -> int:
            l = (n_in - 1) // 2 + 1
            l = (l - 1) // 2 + 1
            l = (l - 1) // 2 + 1
            return l

        valid_lens = [_out_len(int(cl)) for cl in chunk_lengths]
        hidden = mx.concatenate([x[i, : valid_lens[i]] for i in range(x.shape[0])], axis=0)[None, :, :]
        h0 = hidden[0]
        h_all = hidden
        for layer in at.layers:
            h_all = layer(h_all, mask=None)
        af = at.proj2(nn.gelu(at.proj1(at.ln_post(h_all[0]))))
        mx.eval(h0, af)
        return h0, af, int(num_audio_tokens)

    def _is_cohere_model_locked(self) -> bool:
        m = getattr(self.model, "model", None)
        return isinstance(m, dict) and "encoder" in m and "decoder" in m

    def _extract_cohere_encoder_locked(self, audio_np: np.ndarray) -> np.ndarray:
        feats, lengths = self.model._frontend([audio_np.astype(np.float32)])
        enc_out = self.model.encode(feats, lengths, timestamps=False)
        enc_h = enc_out[0] if isinstance(enc_out, tuple) else enc_out
        mx.eval(enc_h)
        return np.array(enc_h[0].astype(mx.float32))

    def _apply_cohere_word_rag_locked(
        self,
        words_meta: list[dict],
        enc_h: np.ndarray,
        vocab_list: list[str],
        app_bundle: str,
        language: str,
        frame_hz: float = 12.5,
    ) -> tuple[str, list[str]]:
        if not words_meta:
            return "", []

        # Combine request vocab + persistent phoneme lexicon (if idiolect core available)
        lex = None
        if _HAS_IDIOLECT_CORE:
            lex = PersonalPhonemeLexicon(self.personal_dir / "phoneme_lexicon.json")
            for v in vocab_list:
                if v and v.strip():
                    try:
                        lex.register_term(v.strip(), context=EngineContext(app=app_bundle))
                    except Exception:
                        pass

        ctx = EngineContext(app=app_bundle, lang=_COHERE_LANG_MAP.get(language, "ko")) if _HAS_IDIOLECT_CORE else None
        tokens = [w.get("text", w.get("word", "")) for w in words_meta]
        n = len(tokens)
        out_tokens: list[str] = []
        matched_terms: list[str] = []
        i = 0

        while i < n:
            bare0, _, _ = _split_ko_particle(tokens[i])
            if bare0 in _KO_HESITATION_FILLERS:
                i += 1
                continue

            best = None  # (score, span_len, term, particle, punct)
            for span_len in range(1, min(4, n - i) + 1):
                last_stem, last_part, last_punct = _split_ko_particle(tokens[i + span_len - 1])
                span_text = " ".join(tokens[i : i + span_len - 1] + [last_stem]).strip()
                if len(span_text) < 2:
                    continue

                cand_scores: dict[str, float] = {}

                # Signal 1: Word-Aligned Acoustic RAG on exact [start_sec, end_sec] encoder frames!
                if len(self.acoustic_rag.meta) > 0 and self.acoustic_rag.vectors.size > 0 and self.acoustic_rag.vectors.shape[1] == enc_h.shape[1]:
                    t0 = float(words_meta[i].get("start", 0.0))
                    t1 = float(words_meta[i + span_len - 1].get("end", t0 + 0.3))
                    f0 = max(0, int(round(t0 * frame_hz)))
                    f1 = min(enc_h.shape[0], max(f0 + 1, int(round(t1 * frame_hz))))
                    span_frames = enc_h[f0:f1]
                    rag_hits = self.acoustic_rag.retrieve(
                        span_frames, app_bundle=app_bundle, language=language, max_terms=2, min_cos=0.78
                    )
                    for r_idx, term in enumerate(rag_hits):
                        cand_scores[term] = max(cand_scores.get(term, 0.0), 0.84 - r_idx * 0.04)

                # Signal 2: Zero-Shot Weighted Phoneme Lexicon (packages/idiolect)
                if lex is not None and ctx is not None:
                    q_ph = to_phonemes(span_text)
                    if len(q_ph) >= 3:
                        ph_cands = lex.match_phonemes(q_ph, context=ctx, min_sim=0.71, top_k=2)
                        for c in ph_cands:
                            prev = cand_scores.get(c.text, 0.0)
                            cand_scores[c.text] = (prev + 0.20) if prev > 0 else c.score

                if cand_scores:
                    top_term, top_score = max(cand_scores.items(), key=lambda kv: kv[1])
                    # Guardrail: prevent overwriting normal Korean verbs/stems with short unrelated fragments
                    if _HAS_IDIOLECT_CORE:
                        q_ph_check = to_phonemes(span_text)
                        t_ph_check = to_phonemes(top_term)
                        ph_verify = weighted_phoneme_similarity(q_ph_check, t_ph_check)
                        if ph_verify < 0.58:
                            continue
                        # Skip redundant Korean->Korean replacement that drops inflection/length
                        is_en_or_kata = any(c.isascii() and c.isalpha() for c in top_term) or any("\u30a0" <= c <= "\u30ff" for c in top_term)
                        if not is_en_or_kata and len(top_term) < 3:
                            continue
                    adj = top_score + (0.04 * (span_len - 1))
                    if best is None or adj > best[0]:
                        best = (adj, span_len, top_term, last_part, last_punct)

            if best is not None and best[0] >= 0.74:
                _, span_len, term, part, punct = best
                out_tokens.append(f"{term}{part}{punct}")
                if term not in matched_terms:
                    matched_terms.append(term)
                i += span_len
            else:
                out_tokens.append(tokens[i])
                i += 1

        return " ".join(out_tokens).strip(), matched_terms

    def _is_personal_lora_compatible(self) -> bool:
        if not self.audio_ln_path.exists():
            return False
        pstate = self._read_personal_state()
        return pstate.get("base_model") == self.model_dir.name and pstate.get("adapter_kind") == "audio_ln_v1"

    @staticmethod
    def _model_dir_is_valid(model_dir: Path) -> bool:
        if not model_dir.is_dir():
            return False
        weights = model_dir / "model.safetensors"
        config = model_dir / "config.json"
        if not weights.is_file() or not config.is_file():
            return False
        try:
            if weights.stat().st_size < 50 * 1024 * 1024:
                return False
        except OSError:
            return False
        has_tokenizer = any(
            (model_dir / name).is_file()
            for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json")
        )
        return has_tokenizer

    def ensure_loaded_locked(self) -> None:
        if self.model is not None:
            return
        if not self._model_dir_is_valid(self.model_dir):
            raise FileNotFoundError(f"Idiolect-ASR model files missing or incomplete at {self.model_dir}")
        t0 = time.perf_counter()
        self.model = load_stt(str(self.model_dir))
        self.lora_attached = False
        if self._is_cohere_model_locked():
            self.nano_tcpgen = None
            use_tcpgen = os.environ.get("IDIOLECT_COHERE_TCPGEN", "1") == "1"
            if use_tcpgen and _HAS_NANO_TCPGEN:
                ckpt_candidates = [
                    self.model_dir / "idiolect_nano_tcpgen_v0.5.safetensors",
                    Path(__file__).resolve().parents[1]
                    / "training"
                    / "idiolect-nano"
                    / "checkpoints"
                    / "idiolect_nano_tcpgen_v0.5.safetensors",
                    self.model_dir / "idiolect_nano_tcpgen_v0.4.safetensors",
                    Path(__file__).resolve().parents[1]
                    / "training"
                    / "idiolect-nano"
                    / "checkpoints"
                    / "idiolect_nano_tcpgen_v0.4.safetensors",
                ]
                for ckpt in ckpt_candidates:
                    if ckpt.exists():
                        self.nano_tcpgen = IdiolectNanoRuntime(
                            self.model,
                            ckpt,
                            profile_path=self.personal_dir / "mel_eq_profile.npz",
                        )
                        print(
                            f"[IdiolectMLX] Loaded Cohere Nano + Idiolect-Nano TCPGen {self.nano_tcpgen.version} ({ckpt.name}, eq_updates={self.nano_tcpgen.eq_updates}, rate_ema={self.nano_tcpgen.rate_ema:.2f}) in {time.perf_counter() - t0:.2f}s",
                            flush=True,
                        )
                        break
            if self.recommender is not None:
                tt_candidates = [
                    self.model_dir / "idiolect_two_tower_v0.1.npz",
                    Path(__file__).resolve().parents[1]
                    / "training"
                    / "idiolect-nano"
                    / "checkpoints"
                    / "idiolect_two_tower_v0.1.npz",
                ]
                for ttp in tt_candidates:
                    if ttp.exists() and self.recommender.load_two_tower(ttp):
                        print(f"[IdiolectMLX] Loaded Audio-Text Two-Tower ({ttp.name})", flush=True)
                        break
            if self.nano_tcpgen is None:
                print(
                    f"[IdiolectMLX] Loaded Stock Cohere Transcribe 2.0 Nano + Harness ({self.model_dir.name}) in {time.perf_counter() - t0:.2f}s",
                    flush=True,
                )
            self.last_used_at = time.monotonic()
            return
        if self.rag_pipeline is not None:
            qwen_tt_candidates = [
                self.model_dir / "qwen_two_tower_v0.3.npz",
                Path(__file__).resolve().parent / "qwen_two_tower_v0.3.npz",
                Path(__file__).resolve().parents[1] / "training" / "idiolect-asr" / "checkpoints" / "qwen_two_tower_v0.3.npz",
                self.model_dir / "qwen_two_tower_v0.1.npz",
                Path(__file__).resolve().parent / "qwen_two_tower_v0.1.npz",
                Path(__file__).resolve().parents[1] / "training" / "idiolect-asr" / "checkpoints" / "qwen_two_tower_v0.1.npz",
            ]
            for qttp in qwen_tt_candidates:
                if qttp.exists() and self.rag_pipeline.load_two_tower(qttp):
                    print(f"[IdiolectMLX] Loaded Qwen Audio-Text Two-Tower ({qttp.name})", flush=True)
                    break
        self._snapshot_audio_ln_locked()
        if self._is_personal_lora_compatible():
            self._load_personal_audio_ln_locked()
            print(f"[IdiolectMLX] Loaded {self.model_dir.name} + personal_audio_ln (18-layer LN) in {time.perf_counter() - t0:.2f}s", flush=True)
        else:
            if self.audio_ln_path.exists() or self.adapter_path.exists():
                print(
                    f"[IdiolectMLX] Skipping legacy/stale personal adapter (current={self.model_dir.name})",
                    flush=True,
                )
            print(f"[IdiolectMLX] Loaded {self.model_dir.name} in {time.perf_counter() - t0:.2f}s", flush=True)
            # Auto-retrain Audio-Tower LayerNorm in background when base model changes and saved user samples exist
            if (
                self._auto_retrained_for_model != self.model_dir.name
                and not self.is_training_personal
                and len(self._list_sample_jsons()) >= 3
            ):
                self._auto_retrained_for_model = self.model_dir.name
                print(
                    f"[IdiolectMLX] Auto-retraining Personal Audio-Tower LN for {self.model_dir.name}...",
                    flush=True,
                )
                self._start_personal_training_locked()
        self.last_used_at = time.monotonic()

    def warmup(self, model_dir: str | None = None) -> dict:
        with self.lock:
            if model_dir and Path(model_dir) != self.model_dir:
                self._unload_locked()
                self.model_dir = Path(model_dir)
            t0 = time.perf_counter()
            self.ensure_loaded_locked()
            return {
                "ready": True,
                "model_loaded": True,
                "model_dir": str(self.model_dir),
                "personal_lora_active": self.lora_attached and self._is_personal_lora_compatible(),
                "load_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

    def sleep(self) -> dict:
        with self.lock:
            self._unload_locked()
            return {"ready": True, "model_loaded": False}

    def status(self) -> dict:
        # Lock-free read of status scalars so /health responds immediately even while Personal LoRA is training!
        loaded = self.model is not None
        idle_s = int(max(0, time.monotonic() - self.last_used_at)) if loaded else 0
        all_jsons = self._list_sample_jsons()
        total_samples = len(all_jsons)
        pstate = self._read_personal_state()
        compatible = self._is_personal_lora_compatible()
        pending = self._count_pending_samples(all_jsons, pstate, compatible)
        return {
            "ready": True,
            "model_loaded": loaded,
            "model_exists": self._model_dir_is_valid(self.model_dir),
            "model_dir": str(self.model_dir),
            "python_executable": sys.executable,
            "script_path": str(Path(__file__).resolve()),
            "pid": os.getpid(),
            "last_latency_ms": round(self.last_latency_ms, 1),
            "idle_seconds": idle_s,
            "is_downloading": self.is_downloading,
            "download_error": self.download_error,
            "personal_sample_count": total_samples,
            "personal_pending_count": pending,
            "acoustic_rag_count": len({(m.get("term", "").lower(), m.get("language", "")) for m in self.acoustic_rag.meta}),
            "acoustic_rag_vectors": len(self.acoustic_rag.meta),
            "personal_lora_active": compatible,
            "is_training_personal": self.is_training_personal,
            "personal_train_step": self.personal_train_step,
            "personal_train_total_steps": self.personal_train_total_steps,
            "personal_train_loss": round(self.personal_train_loss, 4),
            "last_personal_train_at": pstate.get("last_trained_at", ""),
            "last_personal_error": self.last_personal_error,
        }

    def transcribe_pcm16k(
        self,
        pcm_bytes: bytes,
        language: str,
        mode: str,
        vocab_list: list[str],
        app_bundle: str = "",
        style: str = "",
        context: str = "",
    ) -> dict:
        if not pcm_bytes or len(pcm_bytes) < 400:
            return {"text": "", "latency_ms": 0.0}

        audio = np.frombuffer(pcm_bytes, dtype="<f4").copy()
        if audio.size < 1600:
            return {"text": "", "latency_ms": 0.0}

        pad = np.zeros(int(16000 * 0.22), dtype=np.float32)
        padded = np.concatenate([pad, audio, pad])
        lang_arg = language if language in SUPPORTED_LANGUAGES else "Korean"

        with self.lock:
            self.ensure_loaded_locked()
            self.last_used_at = time.monotonic()

            if self._is_cohere_model_locked():
                cohere_lang = _COHERE_LANG_MAP.get(lang_arg, "ko")
                if self.nano_tcpgen is not None:
                    t0 = time.perf_counter()
                    enc_raw_np, enc_proj_mx = self.nano_tcpgen.encode(padded)
                    if self.recommender is not None:
                        scored_cands = self.recommender.recommend(
                            audio_features=enc_raw_np,
                            explicit_vocab=vocab_list,
                            context=EngineContext(app=app_bundle, lang=cohere_lang),
                            top_k=8,
                        )
                    else:
                        scored_cands = [(v.strip(), 0.72) for v in vocab_list if v and v.strip()][:8]
                    self._last_suggested = [t for t, _ in scored_cands]  # FM negatives, used on confirmation
                    audio_sec = max(1.0, float(audio.size) / 16000.0)
                    dyn_max_tokens = max(96, min(320, int(audio_sec * 24) + 48))
                    raw_text, copied_terms, _ = self.nano_tcpgen.decode(
                        enc_proj_mx,
                        lang_code=cohere_lang,
                        scored_candidates=scored_cands,
                        max_tokens=dyn_max_tokens,
                    )
                    text = collapse_repetition_loop(raw_text)
                    try:
                        self.nano_tcpgen.observe_speaking_rate(audio_sec, text, lang_code=cohere_lang)
                    except Exception:
                        pass
                    # Copied terms are NOT recorded here: unconfirmed copies fed the warm cache and
                    # re-surfaced as candidates (self-reinforcing false insertions). Confirmation arrives
                    # via capture_correction (sample_kind "positive" or "correction").
                    ms = (time.perf_counter() - t0) * 1000.0
                    self.last_latency_ms = ms
                    self.last_used_at = time.monotonic()
                    try:
                        mx.clear_cache()
                    except Exception:
                        pass
                    return {
                        "text": text,
                        "latency_ms": round(ms, 1),
                        "system_prompt": f"idiolect-nano-tcpgen-{self.nano_tcpgen.version} | lang={cohere_lang} | cands={len(scored_cands)}",
                        "rag_terms": copied_terms,
                    }

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp_path = tmp.name
                try:
                    sf.write(tmp_path, padded, 16000)
                    t0 = time.perf_counter()
                    enc_h = self._extract_cohere_encoder_locked(padded)
                    out = self.model.generate(
                        tmp_path,
                        language=cohere_lang,
                        transcript_mode="clean",
                        word_timestamps=True,
                        verbose=False,
                    )
                    raw_text = (out.text if hasattr(out, "text") else str(out)).strip()
                    words_meta = (
                        out.segments[0]["words"]
                        if (hasattr(out, "segments") and out.segments and "words" in out.segments[0])
                        else []
                    )
                    if words_meta:
                        text, rag_terms = self._apply_cohere_word_rag_locked(
                            words_meta, enc_h, vocab_list, app_bundle, lang_arg
                        )
                    else:
                        text, rag_terms = raw_text, []
                    text = collapse_repetition_loop(text or raw_text)
                    ms = (time.perf_counter() - t0) * 1000.0
                    self.last_latency_ms = ms
                    self.last_used_at = time.monotonic()
                    try:
                        mx.clear_cache()
                    except Exception:
                        pass
                    return {
                        "text": text,
                        "latency_ms": round(ms, 1),
                        "system_prompt": f"cohere-nano | lang={cohere_lang} | mode=clean",
                        "rag_terms": rag_terms,
                    }
                finally:
                    Path(tmp_path).unlink(missing_ok=True)

            rag_terms: list[str] = []
            af_np: np.ndarray | None = None
            try:
                has_tt = self.rag_pipeline is not None and self.rag_pipeline.two_tower is not None
                has_pool = bool(vocab_list) or (self.rag_pipeline is not None and bool(self.rag_pipeline.casing))
                if len(self.acoustic_rag.meta) > 0 or (has_tt and has_pool):
                    inp, mask, _ = self.model._preprocess_audio(padded)
                    af = self.model.get_audio_features(inp, mask)
                    mx.eval(af)
                    af_np = np.array(af.astype(mx.float32))
                    if len(self.acoustic_rag.meta) > 0:
                        rag_terms = self.acoustic_rag.retrieve(
                            af_np, app_bundle=app_bundle, language=lang_arg, max_terms=3, min_cos=0.82
                        )
                        if len(rag_terms) < 3 and self.rag_pipeline is not None:
                            corr_hits = self.acoustic_rag.retrieve(
                                af_np, app_bundle=app_bundle, language=lang_arg, max_terms=3, min_cos=0.74
                            )
                            for h in corr_hits:
                                if h not in rag_terms and self.rag_pipeline.correct.get(h.lower(), 0) > 0:
                                    rag_terms.append(h)
                                    if len(rag_terms) >= 3:
                                        break
            except Exception:
                rag_terms, af_np = [], None

            if self.rag_pipeline is not None:
                merged_vocab, audio_hits = self.rag_pipeline.retrieve(
                    af_np,
                    vocab_pool=list(vocab_list),
                    extra_audio_hits=rag_terms,
                    app_bundle=app_bundle,
                    language=lang_arg,
                    max_terms=8,
                )
            else:
                audio_hits = rag_terms
                merged_vocab = list(dict.fromkeys(list(vocab_list) + rag_terms))[:8]

            sys_prompt = format_system_prompt(mode, merged_vocab, style=style, context=context)

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                sf.write(tmp_path, padded, 16000)
                audio_sec = max(1.0, float(audio.size) / 16000.0)
                dyn_max_tokens = max(96, min(768, int(audio_sec * 24) + 48))
                t0 = time.perf_counter()
                out = self.model.generate(
                    tmp_path,
                    language=lang_arg,
                    system_prompt=sys_prompt,
                    temperature=0.0,
                    max_tokens=dyn_max_tokens,
                    repetition_penalty=1.08,
                    repetition_context_size=48,
                    verbose=False,
                )
                ms = (time.perf_counter() - t0) * 1000.0
                text = collapse_repetition_loop(
                    (out.text if hasattr(out, "text") else str(out)).strip()
                )
                if lang_arg == "Korean" and mode == "clean":
                    text = clean_korean_disfluency(text)
                if _HAS_IDIOLECT_CORE and audio_hits and text:
                    text = audio_verified_post_rescue(text, audio_hits)
                self.last_latency_ms = ms
                self.last_used_at = time.monotonic()
                try:
                    mx.clear_cache()
                except Exception:
                    pass
                return {
                    "text": text,
                    "latency_ms": round(ms, 1),
                    "system_prompt": sys_prompt,
                    "rag_terms": audio_hits,
                }
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    def capture_correction(
        self,
        pcm_bytes: bytes,
        corrected_text: str,
        language: str,
        mode: str,
        vocab_list: list[str],
        app_bundle: str = "",
        sample_kind: str = "correction",
        style: str = "",
        context: str = "",
        misheard_term: str = "",
    ) -> dict:
        """Extract audio_tower feature tensors from temporary PCM and discard raw audio immediately (on-device 0600)."""
        corrected = corrected_text.strip()
        if not pcm_bytes or len(pcm_bytes) < 6400 or not corrected:
            return {"captured": False, "reason": "insufficient_audio_or_text"}

        audio = np.frombuffer(pcm_bytes, dtype="<f4").copy()
        if audio.size < 1600 or audio.size > 16000 * 25:
            return {"captured": False, "reason": "duration_out_of_range"}

        pad = np.zeros(int(16000 * 0.22), dtype=np.float32)
        padded = np.concatenate([pad, audio, pad])
        sys_prompt = format_system_prompt(mode, vocab_list, style=style, context=context)
        lang_arg = language if language in SUPPORTED_LANGUAGES else "Korean"
        is_positive = (sample_kind == "positive")

        should_auto_train = False
        rag_added = 0
        with self.lock:
            self.ensure_loaded_locked()
            if self._is_cohere_model_locked():
                cohere_lang = _COHERE_LANG_MAP.get(lang_arg, "ko")
                enc_h = (
                    self.nano_tcpgen.encode(padded)[0]
                    if self.nano_tcpgen is not None
                    else self._extract_cohere_encoder_locked(padded)
                )
                rag_added = self.acoustic_rag.add_utterance(
                    enc_h,
                    text=corrected,
                    app_bundle=app_bundle,
                    language=lang_arg,
                    is_correction=not is_positive,
                )
                if self.recommender is not None:
                    self.recommender.record_observation(
                        corrected,
                        audio_features=enc_h,
                        context=EngineContext(app=app_bundle, lang=cohere_lang),
                        suggested_terms=getattr(self, "_last_suggested", None),
                        is_correction=not is_positive,
                    )
                if _HAS_IDIOLECT_CORE and not is_positive:
                    lex = PersonalPhonemeLexicon(self.personal_dir / "phoneme_lexicon.json")
                    for term in extract_salient_terms(corrected):
                        # Only persist English/Katakana/multi-char proper nouns into phoneme lexicon (avoid generic 2-char Korean stems)
                        is_non_ko = any(c.isascii() and c.isalpha() for c in term) or any("\u30a0" <= c <= "\u30ff" for c in term)
                        if not is_non_ko and len(term) < 3:
                            continue
                        try:
                            lex.register_term(term, context=EngineContext(app=app_bundle))
                        except Exception:
                            pass
                try:
                    mx.clear_cache()
                except Exception:
                    pass
                return {
                    "captured": True,
                    "sample_kind": sample_kind,
                    "rag_added": rag_added,
                    "rag_total_entries": len(self.acoustic_rag.meta),
                    "total_samples": len(self._list_sample_jsons()),
                    "auto_train_triggered": False,
                }
            try:
                h0_mx, audio_features, num_audio_tokens = self._extract_audio_h0_and_features_locked(padded)
                h0_np = np.array(h0_mx.astype(mx.float16))
            except Exception:
                input_features, mask, num_audio_tokens = self.model._preprocess_audio(padded)
                audio_features = self.model.get_audio_features(input_features, mask)
                mx.eval(audio_features)
                h0_np = None
            feat_np = np.array(audio_features.astype(mx.float16))

            feat_f32 = feat_np.astype(np.float32)
            salient_terms: list[str] = []
            if self.rag_pipeline is not None:
                salient_terms = self.rag_pipeline.learn(
                    feat_f32,
                    corrected_text=corrected,
                    vocab_pool=vocab_list,
                    app_bundle=app_bundle,
                    language=lang_arg,
                    is_correction=not is_positive,
                    misheard_term=(misheard_term if not is_positive else ""),
                )

            # Store ONLY clean salient terms into AcousticRAGMemory (zero generic Korean verb pollution!)
            if not salient_terms and not is_positive:
                salient_terms = extract_salient_terms(corrected, max_terms=4)
            rag_added = 0
            if salient_terms:
                tt_model = self.rag_pipeline.two_tower if self.rag_pipeline is not None else None
                rag_added = self.acoustic_rag.add_utterance(
                    feat_f32,
                    text=corrected,
                    app_bundle=app_bundle,
                    language=lang_arg,
                    is_correction=not is_positive,
                    terms=salient_terms,
                    two_tower=tt_model,
                )

            all_jsons = self._list_sample_jsons()
            save_to_lora = True
            if is_positive and len(all_jsons) >= 4:
                pos_cnt = 0
                cor_cnt = 0
                for jp in all_jsons[-30:]:
                    try:
                        k = json.loads(jp.read_text(encoding="utf-8")).get("kind", "correction")
                        if k == "positive":
                            pos_cnt += 1
                        else:
                            cor_cnt += 1
                    except Exception:
                        pass
                if pos_cnt >= max(2, cor_cnt * 2):
                    save_to_lora = False

            if save_to_lora:
                stamp = f"{int(time.time() * 1000)}"
                npy_path = self.samples_dir / f"{stamp}.npy"
                h0_path = self.samples_dir / f"{stamp}_h0.npy"
                json_path = self.samples_dir / f"{stamp}.json"
                np.save(str(npy_path), feat_np)
                _chmod_safe(npy_path, 0o600)
                h0_name = ""
                if h0_np is not None:
                    np.save(str(h0_path), h0_np)
                    _chmod_safe(h0_path, 0o600)
                    h0_name = h0_path.name
                json_path.write_text(
                    json.dumps(
                        {
                            "id": stamp,
                            "npy_file": npy_path.name,
                            "h0_file": h0_name,
                            "num_audio_tokens": int(num_audio_tokens),
                            "corrected_text": corrected,
                            "misheard_term": (misheard_term.strip() if not is_positive else ""),
                            "language": lang_arg,
                            "app_bundle": app_bundle,
                            "kind": sample_kind,
                            "system_prompt": sys_prompt,
                            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                _chmod_safe(json_path, 0o600)

                all_jsons = self._list_sample_jsons()
                while len(all_jsons) > 200:
                    old = all_jsons.pop(0)
                    old.with_suffix(".npy").unlink(missing_ok=True)
                    (self.samples_dir / f"{old.stem}_h0.npy").unlink(missing_ok=True)
                    (self.samples_dir / f"{old.stem}_h16.npy").unlink(missing_ok=True)
                    old.unlink(missing_ok=True)

            total = len(all_jsons)
            pstate = self._read_personal_state()
            pending = self._count_pending_samples(all_jsons, pstate, self._is_personal_lora_compatible())
            if pending >= self.auto_train_threshold and not self.is_training_personal:
                should_auto_train = self._start_personal_training_locked()

            try:
                mx.clear_cache()
            except Exception:
                pass

        return {
            "captured": True,
            "saved_to_lora": save_to_lora,
            "rag_entries_added": rag_added,
            "rag_total_entries": len(self.acoustic_rag.meta),
            "total_samples": total,
            "pending_samples": pending,
            "auto_train_triggered": should_auto_train,
        }

    def _start_personal_training_locked(self) -> bool:
        if self.is_training_personal:
            return False
        self.is_training_personal = True
        self.personal_train_step = 0
        self.personal_train_total_steps = 0
        self.personal_train_loss = 0.0
        self.last_personal_error = None
        threading.Thread(
            target=self._run_personal_lora_training,
            kwargs={"already_marked": True},
            daemon=True,
        ).start()
        return True

    def clear_acoustic_rag(self) -> dict:
        with self.lock:
            self.acoustic_rag.meta = []
            self.acoustic_rag.vectors = np.zeros((0, 0), dtype=np.float32)
            for fname in ("meta.json", "vectors.npy"):
                p = self.acoustic_rag.rag_dir / fname
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
            if self.rag_pipeline is not None:
                self.rag_pipeline.clear_personal_vectors()
            print("[IdiolectMLX] Cleared Acoustic RAG memory and personal pronunciation vectors.", flush=True)
            return {"cleared": True, "acoustic_rag_count": 0}

    def trigger_personal_training(self) -> dict:
        with self.lock:
            if self.is_training_personal:
                return {"started": False, "already_training": True, "message": "이미 개인화 학습이 진행 중입니다."}
            sample_count = len(self._list_sample_jsons())
            if sample_count < 1:
                return {"started": False, "already_training": False, "message": "학습할 수정 기록이 아직 없습니다."}
            self._start_personal_training_locked()
        return {"started": True, "sample_count": sample_count}

    def _run_personal_lora_training(self, already_marked: bool = False) -> None:
        if not already_marked:
            with self.lock:
                if self.is_training_personal:
                    return
                self.is_training_personal = True
                self.personal_train_step = 0
                self.personal_train_total_steps = 0
                self.personal_train_loss = 0.0
                self.last_personal_error = None

        t0 = time.perf_counter()
        try:
            with self.lock:
                self.ensure_loaded_locked()
                if not hasattr(self.model, "audio_tower"):
                    return
                # Always re-adapt cleanly from base LayerNorm weights (zero decoder forgetting, zero drift)
                self._restore_audio_ln_locked()
                model = self.model
                at = model.audio_tower
                model.freeze()
                for layer in at.layers:
                    layer.self_attn_layer_norm.unfreeze()
                    layer.final_layer_norm.unfreeze()
                at.ln_post.unfreeze()

                jsons = self._list_sample_jsons()[-80:]  # Train on up to 80 most recent user samples
                if not jsons:
                    return

                tokenizer = model._tokenizer
                im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
                eos_id = int(im_end_id) if im_end_id is not None else sorted(model._eos_token_ids())[0]
                audio_token_id = model.config.audio_token_id

                examples = []
                for jp in jsons:
                    meta = json.loads(jp.read_text(encoding="utf-8"))
                    npy_p = self.samples_dir / meta["npy_file"]
                    if not npy_p.exists():
                        continue
                    af_base = mx.array(np.load(str(npy_p)))
                    h0_arr = None
                    h0_name = meta.get("h0_file") or ""
                    if h0_name:
                        h0_p = self.samples_dir / h0_name
                        if h0_p.exists():
                            h0_arr = mx.array(np.load(str(h0_p)))
                    h16_arr = None
                    if h0_arr is None:
                        h16_name = meta.get("h16_file") or ""
                        if h16_name:
                            h16_p = self.samples_dir / h16_name
                            if h16_p.exists():
                                h16_arr = mx.array(np.load(str(h16_p)))
                    if h0_arr is None and h16_arr is None:
                        continue
                    p_ids_mx = model._build_prompt(
                        int(meta["num_audio_tokens"]),
                        language=meta.get("language", "Korean"),
                        system_prompt=meta.get("system_prompt") or "mode=clean",
                    )
                    p_ids = [int(x) for x in np.array(p_ids_mx).flatten().tolist()]
                    t_ids = tokenizer.encode(meta["corrected_text"], add_special_tokens=False) + [eos_id]
                    full_ids = p_ids + t_ids
                    a_pos = [i for i, tid in enumerate(full_ids) if tid == audio_token_id]
                    if len(full_ids) <= len(p_ids) + 1 or not a_pos:
                        continue
                    examples.append({
                        "full_ids": mx.array([full_ids], dtype=mx.int32),
                        "af_base": af_base,
                        "h0": h0_arr,
                        "h16": h16_arr,
                        "a_pos": a_pos,
                        "p_len": len(p_ids),
                        "text": meta["corrected_text"],
                        "misheard_term": meta.get("misheard_term", ""),
                        "app_bundle": meta.get("app_bundle", ""),
                        "language": meta.get("language", "Korean"),
                        "is_correction": (meta.get("kind", "correction") != "positive"),
                    })

                if not examples:
                    return

                anchor_w = 2.0

                def loss_fn(ex: dict) -> mx.array:
                    decoder = model.model
                    full_ids = ex["full_ids"]
                    embeds = decoder.embed_tokens(full_ids)
                    if ex["h0"] is not None:
                        h = ex["h0"].astype(embeds.dtype)[None, :, :]
                        for layer in at.layers:
                            h = layer(h, mask=None)
                    else:
                        h = ex["h16"].astype(embeds.dtype)[None, :, :]
                        for layer in at.layers[-2:]:
                            h = layer(h, mask=None)
                    af = at.proj2(nn.gelu(at.proj1(at.ln_post(h[0])))).astype(embeds.dtype)
                    a_pos = ex["a_pos"]
                    start = a_pos[0]
                    n_rep = min(len(a_pos), af.shape[0])
                    end = start + n_rep
                    embeds = mx.concatenate([embeds[:, :start, :], af[:n_rep, :][None, :, :], embeds[:, end:, :]], axis=1)
                    hidden = decoder(inputs_embeds=embeds, cache=None)
                    logits = model.lm_head(hidden) if model.lm_head is not None else decoder.embed_tokens.as_linear(hidden)
                    p_len = ex["p_len"]
                    ce = nn.losses.cross_entropy(logits[0, p_len - 1 : -1, :], full_ids[0, p_len:], reduction="mean")
                    n_anc = min(af.shape[0], ex["af_base"].shape[0])
                    anc = mx.mean((af[:n_anc].astype(mx.float32) - ex["af_base"][:n_anc].astype(mx.float32)) ** 2)
                    return ce + anchor_w * anc

                loss_and_grad = nn.value_and_grad(model, loss_fn)
                epochs = 3
                grad_accum = min(4, len(examples))
                total_steps = max(1, math.ceil((len(examples) * epochs) / grad_accum))
                self.personal_train_step = 0
                self.personal_train_total_steps = total_steps
                self.personal_train_loss = 0.0
                optimizer_aud = optim.AdamW(
                    learning_rate=optim.cosine_decay(1.5e-4, total_steps, end=2.25e-5),
                    weight_decay=0.05,
                )

                def _apply_step(raw_grads: dict, denom: int) -> None:
                    scaled = tree_map(lambda g: g / denom, raw_grads)
                    if "audio_tower" in scaled and scaled["audio_tower"]:
                        optimizer_aud.update(at, scaled["audio_tower"])
                    mx.eval(at.trainable_parameters(), optimizer_aud.state)

                rng = np.random.default_rng(42)
                for _ in range(epochs):
                    order = rng.permutation(len(examples))
                    accum_grads = None
                    accum_cnt = 0
                    accum_loss = 0.0
                    for idx in order:
                        ex = examples[int(idx)]
                        loss, grads = loss_and_grad(ex)
                        mx.eval(loss, grads)
                        accum_loss += float(loss.item())
                        accum_grads = grads if accum_grads is None else tree_map(lambda a, b: a + b, accum_grads, grads)
                        accum_cnt += 1
                        if accum_cnt == grad_accum:
                            _apply_step(accum_grads, grad_accum)
                            self.personal_train_step += 1
                            self.personal_train_loss = accum_loss / grad_accum
                            accum_grads = None
                            accum_cnt = 0
                            accum_loss = 0.0
                    if accum_grads is not None:
                        _apply_step(accum_grads, accum_cnt)
                        self.personal_train_step += 1
                        self.personal_train_loss = accum_loss / accum_cnt

                self._save_personal_audio_ln_locked()

                # Joint Co-Adaptation: recompute audio features with the newly adapted audio_tower
                # and jointly refine Two-Tower personal accent prototypes + Wide+FM reranker + AcousticRAG (<0.3s)
                rec_stats = {"refined_terms": 0, "fm_updates": 0}
                if self.rag_pipeline is not None:
                    try:
                        refined_samples = []
                        tt_model = self.rag_pipeline.two_tower
                        for ex in examples:
                            if ex["h0"] is not None:
                                h = ex["h0"][None, :, :]
                                for layer in at.layers:
                                    h = layer(h, mask=None)
                            else:
                                h = ex["h16"][None, :, :]
                                for layer in at.layers[-2:]:
                                    h = layer(h, mask=None)
                            af_new = at.proj2(nn.gelu(at.proj1(at.ln_post(h[0]))))
                            mx.eval(af_new)
                            af_np = np.array(af_new.astype(mx.float32))
                            refined_samples.append({
                                "af_new": af_np,
                                "text": ex["text"],
                                "misheard_term": ex.get("misheard_term", ""),
                                "app_bundle": ex["app_bundle"],
                                "language": ex["language"],
                                "is_correction": ex["is_correction"],
                            })
                            # Sync AcousticRAG memory with the newly adapted audio_tower features
                            salient = self.rag_pipeline.learn(
                                af_np,
                                corrected_text=ex["text"],
                                app_bundle=ex["app_bundle"],
                                language=ex["language"],
                                is_correction=ex["is_correction"],
                                misheard_term=ex.get("misheard_term", ""),
                            )
                            if salient:
                                self.acoustic_rag.add_utterance(
                                    af_np,
                                    text=ex["text"],
                                    app_bundle=ex["app_bundle"],
                                    language=ex["language"],
                                    is_correction=ex["is_correction"],
                                    terms=salient,
                                    two_tower=tt_model,
                                )
                        rec_stats = self.rag_pipeline.refine_from_history(refined_samples, epochs=2)
                        cons_stats = self.acoustic_rag.consolidate()
                        if cons_stats["pruned"] > 0 or cons_stats["merged"] > 0:
                            print(
                                f"[IdiolectMLX] AcousticRAG consolidated: {cons_stats['before']} -> {cons_stats['after']} "
                                f"(pruned={cons_stats['pruned']}, merged={cons_stats['merged']})",
                                flush=True,
                            )
                    except Exception as rec_exc:
                        print(f"[IdiolectMLX] Recommender co-adaptation warning: {rec_exc}", flush=True)

                self._write_personal_state({
                    "base_model": self.model_dir.name,
                    "adapter_kind": "audio_ln_v1",
                    "trained_sample_count": len(self._list_sample_jsons()),
                    "last_trained_sample_id": jsons[-1].stem,
                    "last_trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "last_train_seconds": round(time.perf_counter() - t0, 1),
                    "recommender_refined_terms": rec_stats["refined_terms"],
                    "recommender_fm_updates": rec_stats["fm_updates"],
                })
                self.last_used_at = time.monotonic()
                try:
                    mx.clear_cache()
                except Exception:
                    pass
                print(
                    f"[IdiolectMLX] Personal Audio-Tower LN + Recommender co-adapted on {len(examples)} samples "
                    f"(terms={rec_stats['refined_terms']}, fm_steps={rec_stats['fm_updates']}) in {time.perf_counter() - t0:.1f}s -> {self.audio_ln_path.name}",
                    flush=True,
                )
        except Exception as exc:
            with self.lock:
                self.last_personal_error = str(exc)
            print(f"[IdiolectMLX] Personal LoRA training error: {exc}", flush=True)
        finally:
            with self.lock:
                self.is_training_personal = False

    def download_hf(self, repo_id: str, dest_dir: str) -> dict:
        with self.lock:
            if self.is_downloading:
                return {"started": False, "message": "이미 다운로드 중입니다."}
            self.is_downloading = True
            self.download_error = None

        def worker():
            try:
                target = Path(dest_dir)
                target.mkdir(parents=True, exist_ok=True)
                snapshot_download(repo_id=repo_id, local_dir=str(target))
                with self.lock:
                    self._unload_locked()
                    self.model_dir = target
                    self.is_downloading = False
            except Exception as exc:
                with self.lock:
                    self.download_error = str(exc)
                    self.is_downloading = False

        threading.Thread(target=worker, daemon=True).start()
        return {"started": True, "repo_id": repo_id, "dest_dir": dest_dir}


def make_handler(state: MLXRuntimeState, shutdown_cb=None):
    # MLX CPU/Metal streams are thread-affine; pin all MLX calls to one dedicated worker thread
    # while keeping /health lock-free and instantaneous on ThreadingHTTPServer threads.
    mlx_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mlx-worker")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, state.status())
            elif self.path == "/rag_map":
                tt_model = state.rag_pipeline.two_tower if state.rag_pipeline is not None else None
                self._send_json(200, state.acoustic_rag.build_2d_map(two_tower=tt_model))
            else:
                self._send_json(404, {"error": "not_found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b""

            try:
                if self.path == "/warmup":
                    payload = json.loads(body.decode("utf-8")) if body else {}
                    self._send_json(200, mlx_executor.submit(state.warmup, payload.get("model_dir")).result())
                elif self.path == "/shutdown":
                    self._send_json(200, {"shutting_down": True})
                    if shutdown_cb is not None:
                        threading.Thread(target=shutdown_cb, daemon=True).start()
                elif self.path == "/sleep":
                    self._send_json(200, mlx_executor.submit(state.sleep).result())
                elif self.path == "/transcribe":
                    lang = unquote(self.headers.get("X-Language", "Korean"))
                    mode = unquote(self.headers.get("X-Mode", "clean"))
                    app_bundle = unquote(self.headers.get("X-App-Bundle", ""))
                    style = unquote(self.headers.get("X-Style", ""))
                    context = unquote(self.headers.get("X-Context", ""))
                    vocab_raw = unquote(self.headers.get("X-Vocab", ""))
                    vocab_list = [w.strip() for w in vocab_raw.split(",") if w.strip()] if vocab_raw else []
                    res = mlx_executor.submit(
                        state.transcribe_pcm16k,
                        body,
                        lang,
                        mode,
                        vocab_list,
                        app_bundle=app_bundle,
                        style=style,
                        context=context,
                    ).result()
                    self._send_json(200, res)
                elif self.path == "/capture_correction" or self.path.startswith("/capture_correction?"):
                    corrected = unquote(self.headers.get("X-Corrected-Text", ""))
                    lang = unquote(self.headers.get("X-Language", "Korean"))
                    mode = unquote(self.headers.get("X-Mode", "clean"))
                    app_bundle = unquote(self.headers.get("X-App-Bundle", ""))
                    style = unquote(self.headers.get("X-Style", ""))
                    context = unquote(self.headers.get("X-Context", ""))
                    sample_kind = unquote(self.headers.get("X-Sample-Kind", "correction"))
                    misheard_term = unquote(self.headers.get("X-Misheard-Term", ""))
                    if not misheard_term and "?" in self.path:
                        from urllib.parse import parse_qs, urlsplit
                        qs = parse_qs(urlsplit(self.path).query)
                        misheard_term = unquote((qs.get("misheard_term") or [""])[0])
                    vocab_raw = unquote(self.headers.get("X-Vocab", ""))
                    vocab_list = [w.strip() for w in vocab_raw.split(",") if w.strip()] if vocab_raw else []
                    res = mlx_executor.submit(
                        state.capture_correction,
                        body,
                        corrected,
                        lang,
                        mode,
                        vocab_list,
                        app_bundle=app_bundle,
                        sample_kind=sample_kind,
                        style=style,
                        context=context,
                        misheard_term=misheard_term,
                    ).result()
                    self._send_json(200, res)
                elif self.path == "/train_personal":
                    self._send_json(200, state.trigger_personal_training())
                elif self.path == "/rag_clear":
                    self._send_json(200, state.clear_acoustic_rag())
                elif self.path == "/download":
                    payload = json.loads(body.decode("utf-8")) if body else {}
                    repo_id = payload.get("repo_id", "").strip()
                    dest_dir = payload.get("dest_dir", "").strip()
                    if not repo_id or not dest_dir:
                        self._send_json(400, {"error": "repo_id and dest_dir required"})
                        return
                    self._send_json(200, state.download_hf(repo_id, dest_dir))
                else:
                    self._send_json(404, {"error": "not_found"})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18432)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument(
        "--personal-dir",
        default=str(Path.home() / "Library/Application Support/Idiolect/personal_lora"),
    )
    parser.add_argument("--idle-sleep", type=int, default=300)
    parser.add_argument("--auto-train-threshold", type=int, default=8)
    args = parser.parse_args()

    state = MLXRuntimeState(
        args.model_dir,
        personal_dir=args.personal_dir,
        idle_sleep_seconds=args.idle_sleep,
        auto_train_threshold=args.auto_train_threshold,
    )
    server_holder = {}
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port),
        make_handler(state, shutdown_cb=lambda: server_holder["server"].shutdown()),
    )
    server_holder["server"] = server
    print(f"[IdiolectMLX] Daemon listening on http://127.0.0.1:{args.port} (model={args.model_dir})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
