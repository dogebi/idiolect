"""Zero-shot Personal Phoneme Lexicon for multilingual orthographic candidate retrieval.

Allows registering custom terms via text alone (`register_term("PostgreSQL", aliases=["포스트그레스큐엘"])`)
and immediately retrieving multilingual orthographic variants from raw phoneme strings or noisy
ASR drafts — including space-split loanwords ("포스트 그레스 큐 엘" -> "PostgreSQL").
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .phoneme import detect_script_lang, to_phonemes, weighted_phoneme_similarity
from .types import Candidate, CandidateSpan, EngineContext


class PersonalPhonemeLexicon:
    def __init__(self, storage_path: str | Path | None = None):
        self.storage_path = Path(storage_path) if storage_path else None
        # Each entry: {"text": str, "lang": str, "phonemes": list[str], "app": str, "count": int}
        self.entries: list[dict] = []
        if self.storage_path is not None and self.storage_path.exists():
            self._load()

    def _load(self) -> None:
        assert self.storage_path is not None
        try:
            self.entries = json.loads(self.storage_path.read_text(encoding="utf-8"))
        except Exception:
            self.entries = []

    def _save(self) -> None:
        if self.storage_path is None:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage_path.write_text(json.dumps(self.entries, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            os.chmod(self.storage_path, 0o600)
        except OSError:
            pass

    def register_term(
        self,
        text: str,
        *,
        lang: str = "",
        aliases: list[str] | None = None,
        context: EngineContext | None = None,
    ) -> dict:
        term = text.strip()
        if not term:
            raise ValueError("term must be non-empty")
        ctx = context or EngineContext()
        resolved_lang = lang or ctx.lang or detect_script_lang(term)

        ph_set: list[str] = []
        for s in [term] + list(aliases or []):
            p = to_phonemes(s)
            if p and p not in ph_set:
                ph_set.append(p)

        for e in self.entries:
            if e["text"] == term and e["app"] == ctx.app:
                for p in ph_set:
                    if p not in e["phonemes"]:
                        e["phonemes"].append(p)
                e["count"] = e.get("count", 1) + 1
                self._save()
                return e

        entry = {
            "text": term,
            "lang": resolved_lang,
            "phonemes": ph_set,
            "app": ctx.app,
            "count": 1,
        }
        self.entries.append(entry)
        self._save()
        return entry

    def match_phonemes(
        self,
        query_phonemes: str,
        *,
        context: EngineContext | None = None,
        min_sim: float = 0.62,
        top_k: int = 5,
    ) -> list[Candidate]:
        """Rank all registered orthographic variants matching a single phoneme span."""
        if not query_phonemes or not self.entries:
            return []
        ctx = context or EngineContext()
        scored: list[tuple[float, Candidate]] = []
        for e in self.entries:
            best_sim = 0.0
            for ph in e["phonemes"]:
                # Fast length-ratio prefilter
                if max(len(query_phonemes), len(ph)) > 0:
                    ratio = min(len(query_phonemes), len(ph)) / max(len(query_phonemes), len(ph))
                    if ratio < 0.42:
                        continue
                sim = weighted_phoneme_similarity(query_phonemes, ph)
                if sim > best_sim:
                    best_sim = sim
            if best_sim < min_sim:
                continue
            bonus = 0.0
            if ctx.app and e["app"] == ctx.app:
                bonus += 0.15
            if ctx.lang and e["lang"] == ctx.lang:
                bonus += 0.08
            raw_score = best_sim + bonus
            scored.append(
                (
                    raw_score,
                    Candidate(
                        text=e["text"],
                        lang=e["lang"],
                        score=round(min(1.0, raw_score), 4),
                        source="personal_phoneme",
                    ),
                )
            )

        scored.sort(key=lambda item: -item[0])
        # Deduplicate by exact text keeping highest score
        dedup: list[Candidate] = []
        seen: set[str] = set()
        for _, c in scored:
            if c.text not in seen:
                seen.add(c.text)
                dedup.append(c)
            if len(dedup) >= top_k:
                break
        return dedup

    def scan_text(
        self,
        draft_text: str,
        *,
        context: EngineContext | None = None,
        min_sim: float = 0.66,
        max_ngram: int = 5,
        top_k: int = 4,
    ) -> list[CandidateSpan]:
        """Scan a noisy ASR draft across 1..max_ngram space-insensitive spans and suggest candidates."""
        tokens = [t for t in draft_text.strip().split() if t]
        if not tokens or not self.entries:
            return []

        spans: list[CandidateSpan] = []
        seen_top: set[str] = set()
        n = len(tokens)
        for i in range(n):
            best_span: CandidateSpan | None = None
            best_score = 0.0
            for w in range(1, min(max_ngram, n - i) + 1):
                chunk = " ".join(tokens[i : i + w])
                q_ph = to_phonemes(chunk)
                if len(q_ph) < 3:
                    continue
                cands = self.match_phonemes(q_ph, context=context, min_sim=min_sim, top_k=top_k)
                if cands and cands[0].score > best_score:
                    best_score = cands[0].score
                    best_span = CandidateSpan(phonemes=q_ph, candidates=cands)
            if best_span is not None:
                top_key = best_span.candidates[0].text.lower()
                if top_key not in seen_top:
                    seen_top.add(top_key)
                    spans.append(best_span)
        return spans
