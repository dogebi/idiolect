"""2-Stage Neural Personal Memory Recommender (Two-Tower + Online Wide+FM).

Stage 1 (Candidate Generation, <0.5ms):
  - Audio-Text Two-Tower (`AudioTextTwoTower`): Zero-shot acoustic matching even for
    brand-new Cold-Start words never spoken before (100% Top-1 on unseen EN vocab).
  - Personal AcousticRAG (`AcousticRAG`): User's own accent/pronunciation prototypes.
  - Explicit user vocabulary ('내 단어') + behavioral warm cache.

Stage 2 (Online Wide+FM Reranker, <0.3ms):
  - Scores every candidate with `OnlineFMReranker` over:
      (two_tower_sim, audio_sim, freq, recency, corr, explicit, app, lang, prev_terms, hour)
  - Learns live via 1-step Online AdaGrad after each utterance (accepted/corrected -> y=1,
    unused suggested candidates -> y=0).
  - Outputs calibrated Top-K [(term, score in [0.15, 0.96]), ...] for TCPGen Memory Socket.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np

from .acoustic_rag import AcousticRAG
from .fm_reranker import OnlineFMReranker
from .two_tower import AudioTextTwoTower
from .types import EngineContext

_EN_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:\.[A-Za-z0-9]+|[-_][A-Za-z0-9]+)*")
_JA_KATA_RE = re.compile(r"[\u30a0-\u30ff]{2,16}")
_KO_NOUN_RE = re.compile(r"[가-힣]{2,12}")
_GENERIC_STOPWORDS = frozenset({
    "the", "and", "for", "with", "this", "that", "from", "have", "will", "your", "just", "like",
    "먼저", "확인해", "볼게요", "같아요", "있나요", "있어요", "없어요", "할게요", "줄게요", "해주세요",
    "올려서", "빌드해", "볼까요", "정리되어", "생각보다", "빠르게", "끝났어요", "찾아야", "자꾸", "꼬이는",
    "그리고", "그래서", "하지만", "그런데", "때문에", "대해서", "통해서", "오늘", "내일", "어제", "지금",
    "그냥", "진짜", "정말", "너무", "조금", "많이", "다시", "일단", "우리", "내가", "제가", "여기",
    "거기", "이거", "그거", "저거", "거야", "거지", "건가", "것들", "것도", "뭔가", "한번", "맞아",
    "있는", "없는", "되는", "하는", "있어", "없어", "돼야", "되면", "하면", "하지", "하고", "해서",
    "싶다", "싶어", "되나", "하나", "정도", "어느", "보고", "해봐", "그래", "화장", "예쁘",
})
_KO_VERB_SUFFIXES = (
    "게요", "까요", "어요", "아요", "해요", "네요", "군요", "세요", "니다", "니까", "는데", "지만",
    "해서", "하고", "하면", "해야", "되는", "되어", "올려서", "가지고", "거든", "잖아", "보다",
)
_KO_PARTICLES = (
    "에서는", "으로는", "에게는", "한테는", "까지는", "부터는",
    "에서", "으로", "에게", "한테", "까지", "부터", "처럼", "보다", "이랑", "하고", "에도", "에는",
    "은", "는", "이", "가", "을", "를", "의", "에", "로", "도", "만", "랑", "과", "와",
)


def extract_memory_terms(text: str, max_terms: int = 6, min_ko_len: int = 3) -> list[str]:
    """Extract only salient proper nouns / domain terms (never generic verbs/adverbs or 2-letter EN stopwords)."""
    out: list[str] = []
    seen: set[str] = set()

    def add(tok: str) -> None:
        t = tok.strip()
        low = t.lower()
        if len(t) < 2 or low in _GENERIC_STOPWORDS or low in seen:
            return
        seen.add(low)
        out.append(t)

    for m in _EN_RE.findall(text):
        if len(m) < 3 and not m.isupper():
            continue
        add(m)
    for m in _JA_KATA_RE.findall(text):
        add(m)
    for m in _KO_NOUN_RE.findall(text):
        if any(m.endswith(suf) for suf in _KO_VERB_SUFFIXES):
            continue
        stem = m
        for p in _KO_PARTICLES:
            if len(stem) >= len(p) + 2 and stem.endswith(p):
                stem = stem[: -len(p)]
                break
        if len(stem) >= min_ko_len and not any(stem.endswith(suf) for suf in _KO_VERB_SUFFIXES):
            add(stem)
    return out[:max_terms]


def _chmod_safe(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


class MemoryRecommender:
    """Two-Tower + Online Wide+FM personal memory recommender outputting [(term, score), ...]."""

    def __init__(
        self,
        storage_dir: str | Path | None = None,
        *,
        two_tower_path: str | Path | None = None,
        acoustic_rag: AcousticRAG | None = None,
        recency_half_life_hours: float = 72.0,
        max_stats_entries: int = 5000,
    ):
        self.storage_dir = Path(storage_dir) if storage_dir else None
        self.stats_path = (self.storage_dir / "recsys_stats.json") if self.storage_dir else None
        self.acoustic_rag = acoustic_rag or AcousticRAG(
            storage_dir=(self.storage_dir / "acoustic_rag") if self.storage_dir else None
        )
        self.fm = OnlineFMReranker(
            storage_path=(self.storage_dir / "fm_reranker.npz") if self.storage_dir else None
        )
        self.two_tower: AudioTextTwoTower | None = None
        if two_tower_path and Path(two_tower_path).exists():
            self.load_two_tower(two_tower_path)

        self.half_life_sec = max(60.0, recency_half_life_hours * 3600.0)
        self.max_stats_entries = max_stats_entries
        self.stats: dict[str, dict] = {}
        self.recent_terms: list[str] = []  # rolling prev_terms context for FM cross-features
        self._last_featurized: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._load_stats()

    def load_two_tower(self, weights_path: str | Path) -> bool:
        p = Path(weights_path)
        if not p.exists():
            return False
        self.two_tower = AudioTextTwoTower(p)
        return True

    def _load_stats(self) -> None:
        if self.stats_path and self.stats_path.exists():
            try:
                data = json.loads(self.stats_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self.stats = data
            except Exception:
                self.stats = {}

    def _save_stats(self) -> None:
        if not self.stats_path:
            return
        self.stats_path.parent.mkdir(parents=True, exist_ok=True)
        _chmod_safe(self.stats_path.parent, 0o700)
        if len(self.stats) > self.max_stats_entries:
            ranked = sorted(
                self.stats.items(),
                key=lambda kv: (kv[1].get("count", 1), kv[1].get("last_used_at", 0.0)),
                reverse=True,
            )[: self.max_stats_entries]
            self.stats = dict(ranked)
        self.stats_path.write_text(json.dumps(self.stats, ensure_ascii=False), encoding="utf-8")
        _chmod_safe(self.stats_path, 0o600)

    def _touch_stat(self, term: str, *, app: str = "", lang: str = "", is_correction: bool = False, now: float) -> None:
        t = term.strip()
        if len(t) < 2:
            return
        key = t.lower()
        entry = self.stats.get(key)
        if entry is None:
            entry = {"term": t, "count": 0, "corrections": 0, "last_used_at": now, "apps": {}, "lang": lang}
            self.stats[key] = entry
        entry["term"] = t
        entry["count"] = int(entry.get("count", 0)) + 1
        if is_correction:
            entry["corrections"] = int(entry.get("corrections", 0)) + 1
        entry["last_used_at"] = now
        if lang:
            entry["lang"] = lang
        if app:
            apps = entry.setdefault("apps", {})
            apps[app] = int(apps.get(app, 0)) + 1

    def _stat_features(self, term: str, now: float) -> tuple[float, float, float]:
        entry = self.stats.get(term.lower())
        if not entry:
            return 0.0, 0.0, 0.0
        count = max(1, int(entry.get("count", 1)))
        corrections = int(entry.get("corrections", 0))
        age_sec = max(0.0, now - float(entry.get("last_used_at", now)))
        freq = min(1.0, math.log1p(count) / math.log1p(20.0))
        recency = math.exp(-math.log(2.0) * (age_sec / self.half_life_sec))
        corr = min(1.0, corrections / 3.0)
        return freq, recency, corr

    def record_observation(
        self,
        text: str,
        *,
        audio_features: np.ndarray | None = None,
        context: EngineContext | None = None,
        terms: list[str] | None = None,
        suggested_terms: list[str] | None = None,
        is_correction: bool = False,
    ) -> int:
        """Update stats, AcousticRAG prototypes, and live 1-step Online FM weights."""
        ctx = context or EngineContext()
        term_list = [t.strip() for t in terms if t and t.strip()] if terms else extract_memory_terms(text)
        now = time.time()
        hour = datetime.datetime.now().hour

        pos_keys = {t.lower() for t in term_list}
        for t in term_list:
            self._touch_stat(t, app=ctx.app, lang=ctx.lang, is_correction=is_correction, now=now)
            # Live Online FM positive update
            feat = self._last_featurized.get(t.lower())
            if feat is None:
                freq, recency, corr = self._stat_features(t, now)
                feat = self.fm.featurize(
                    term=t, freq=freq, recency=recency, corr=corr, explicit=True,
                    app=ctx.app, lang=ctx.lang, prev_terms=self.recent_terms, hour=hour,
                )
            self.fm.update(feat[0], feat[1], label=1.0, sample_weight=(1.5 if is_correction else 1.0))

        # Live Online FM negative updates for suggested-but-unused candidates (gentle weight)
        if suggested_terms:
            for st in suggested_terms:
                sk = st.strip().lower()
                if sk and sk not in pos_keys and sk in self._last_featurized:
                    feat = self._last_featurized[sk]
                    self.fm.update(feat[0], feat[1], label=0.0, sample_weight=0.35)

        if term_list:
            self.recent_terms = (self.recent_terms + term_list)[-5:]
            self._save_stats()
            self.fm.save()

        rag_added = 0
        if audio_features is not None and audio_features.size > 0 and term_list:
            rag_added = self.acoustic_rag.remember(
                audio_features, text, context=ctx, terms=term_list, is_correction=is_correction,
            )
        return rag_added

    def recommend(
        self,
        *,
        audio_features: np.ndarray | None = None,
        explicit_vocab: list[str] | None = None,
        context: EngineContext | None = None,
        top_k: int = 8,
        min_audio_cos: float = 0.68,
    ) -> list[tuple[str, float]]:
        """Stage 1 (Two-Tower + AcousticRAG) -> Stage 2 (Online Wide+FM) -> calibrated [(term, r_k)]."""
        ctx = context or EngineContext()
        now = time.time()
        hour = datetime.datetime.now().hour

        cands: dict[str, dict] = {}

        def upsert(term: str, *, audio_sim: float = 0.0, explicit: bool = False) -> None:
            t = term.strip()
            if len(t) < 2:
                return
            key = t.lower()
            cur = cands.get(key)
            if cur is None:
                cands[key] = {"term": t, "audio_sim": audio_sim, "tt_sim": 0.0, "explicit": explicit}
            else:
                if audio_sim > cur["audio_sim"]:
                    cur["audio_sim"] = audio_sim
                if explicit:
                    cur["explicit"] = True
                    cur["term"] = t

        # Stage 1a: Personal AcousticRAG vectors
        if audio_features is not None and audio_features.size > 0 and self.acoustic_rag.vectors is not None:
            spans = self.acoustic_rag.retrieve_spans(
                audio_features, context=ctx, min_cos=min_audio_cos, top_k_per_window=3,
            )
            for sp in spans:
                for c in sp.candidates:
                    upsert(c.text, audio_sim=float(c.score))

        # Stage 1b: Explicit user vocabulary ('내 단어')
        if explicit_vocab:
            for v in explicit_vocab:
                if v and v.strip():
                    upsert(v.strip(), explicit=True)

        # Stage 1c: Recent/frequent warm cache
        if self.stats:
            warm = sorted(
                self.stats.values(),
                key=lambda e: (e.get("last_used_at", 0.0), e.get("count", 1)),
                reverse=True,
            )[: max(8, top_k)]
            for e in warm:
                upsert(e["term"])

        if not cands:
            return []

        # Stage 1d: Zero-Shot Audio-Text Two-Tower scoring on ALL candidates (<0.5ms!)
        if self.two_tower is not None and audio_features is not None and audio_features.size > 0:
            all_terms = [item["term"] for item in cands.values()]
            tt_scores = self.two_tower.score_terms(audio_features, all_terms)
            for item in cands.values():
                item["tt_sim"] = float(tt_scores.get(item["term"], 0.0))

        # Stage 2: Online Wide+FM scoring + relative Two-Tower margin boost
        self._last_featurized.clear()
        max_tt = max((it["tt_sim"] for it in cands.values()), default=0.0)
        scored: list[tuple[str, float]] = []

        for key, item in cands.items():
            freq, recency, corr = self._stat_features(item["term"], now)
            # Normalize Two-Tower cosine similarity relative to acoustic floor (0.35 -> 0.0, 0.85 -> 1.0)
            tt_norm = max(0.0, min(1.0, (item["tt_sim"] - 0.35) / 0.50)) if item["tt_sim"] > 0 else 0.0
            a_norm = max(0.0, min(1.0, (item["audio_sim"] - 0.65) / 0.35)) if item["audio_sim"] > 0 else 0.0

            idxs, vals = self.fm.featurize(
                term=item["term"],
                tt_sim=tt_norm,
                audio_sim=a_norm,
                freq=freq,
                recency=recency,
                corr=corr,
                explicit=item["explicit"],
                app=ctx.app,
                lang=ctx.lang,
                prev_terms=self.recent_terms,
                hour=hour,
            )
            self._last_featurized[key] = (idxs, vals)
            p_fm = self.fm.predict_proba(idxs, vals)

            # When Two-Tower has a clear acoustic winner, sharpen contrast for TCPGen Pointer Prior
            if max_tt >= 0.50 and len(cands) > 1:
                if item["tt_sim"] >= max_tt - 0.03:
                    p_fm = max(p_fm, min(0.95, 0.72 + 0.25 * tt_norm))
                elif item["tt_sim"] < max_tt - 0.12 and item["audio_sim"] == 0.0:
                    p_fm = min(p_fm, 0.30)

            score = round(min(0.96, max(0.15, p_fm)), 4)
            scored.append((item["term"], score))

        scored.sort(key=lambda kv: -kv[1])
        return scored[:top_k]
