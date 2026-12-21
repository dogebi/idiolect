"""Unified PhoneticEngine: narrows spoken/phonemic spans to Top-K multilingual orthographic candidates.

Combines three complementary signals into a single `list[CandidateSpan]` interface:
  1. Zero-Extra-Encoder Acoustic RAG (reuses any ASR model's [T, D] audio encoder features)
  2. Zero-Shot Personal Phoneme Lexicon (matches text-registered terms via weighted UPA similarity)
  3. Optional pluggable P2G model callback (phonemes -> open-vocabulary multilingual candidates)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from .acoustic_rag import AcousticRAG
from .lexicon import PersonalPhonemeLexicon
from .phoneme import to_phonemes
from .types import Candidate, CandidateSpan, EngineContext

P2GCallback = Callable[[str, EngineContext, int], list[Candidate]]


class PhoneticEngine:
    def __init__(
        self,
        storage_dir: str | Path | None = None,
        *,
        p2g_model: P2GCallback | None = None,
        max_rag_entries: int = 4000,
    ):
        base = Path(storage_dir) if storage_dir else None
        self.acoustic_rag = AcousticRAG(
            storage_dir=(base / "acoustic_rag") if base else None,
            max_entries=max_rag_entries,
        )
        self.lexicon = PersonalPhonemeLexicon(
            storage_path=(base / "phoneme_lexicon.json") if base else None,
        )
        self.p2g_model = p2g_model

    def register_term(
        self,
        text: str,
        *,
        lang: str = "",
        aliases: list[str] | None = None,
        context: EngineContext | None = None,
    ) -> dict:
        """Register a custom term (text-only) for immediate zero-shot multilingual matching."""
        return self.lexicon.register_term(text, lang=lang, aliases=aliases, context=context)

    def observe(
        self,
        chosen_text: str,
        *,
        audio_features: np.ndarray | None = None,
        spoken_phonemes: str | None = None,
        context: EngineContext | None = None,
        terms: list[str] | None = None,
        is_correction: bool = True,
    ) -> dict:
        """Record an accepted or user-corrected utterance to evolve both Acoustic RAG and Phoneme Lexicon."""
        rag_added = 0
        if audio_features is not None:
            rag_added = self.acoustic_rag.remember(
                audio_features,
                chosen_text,
                context=context,
                terms=terms,
                is_correction=is_correction,
            )
        if spoken_phonemes and terms:
            for t in terms:
                self.lexicon.register_term(t, aliases=[spoken_phonemes], context=context)
        return {"rag_added": rag_added, "lexicon_size": len(self.lexicon.entries)}

    def suggest(
        self,
        *,
        audio_features: np.ndarray | None = None,
        phonemes: str | None = None,
        draft_text: str | None = None,
        context: EngineContext | None = None,
        top_k: int = 5,
        min_audio_cos: float = 0.72,
        min_phoneme_sim: float = 0.64,
    ) -> list[CandidateSpan]:
        """Return ranked multilingual orthographic candidate spans for downstream ASR / LLM refiners."""
        ctx = context or EngineContext()
        spans: list[CandidateSpan] = []

        # 1. Zero-Extra-Encoder Acoustic RAG (audio encoder [T, D] -> temporal spans)
        if audio_features is not None:
            spans.extend(
                self.acoustic_rag.retrieve_spans(
                    audio_features,
                    context=ctx,
                    min_cos=min_audio_cos,
                    top_k_per_window=top_k,
                )
            )

        # 2. Direct phoneme query -> Personal Lexicon + optional P2G model
        if phonemes:
            q_ph = to_phonemes(phonemes) if any(not c.isascii() for c in phonemes) else phonemes.lower().strip()
            cands = self.lexicon.match_phonemes(q_ph, context=ctx, min_sim=min_phoneme_sim, top_k=top_k)
            if self.p2g_model is not None:
                cands = self._merge_candidates(cands, self.p2g_model(q_ph, ctx, top_k), top_k)
            if cands:
                spans.append(CandidateSpan(phonemes=q_ph, candidates=cands))

        # 3. Noisy draft text scan (handles space-split loanwords like "포스트 그레스 큐 엘" -> "PostgreSQL")
        if draft_text:
            spans.extend(
                self.lexicon.scan_text(
                    draft_text,
                    context=ctx,
                    min_sim=min_phoneme_sim,
                    top_k=top_k,
                )
            )

        return spans

    @staticmethod
    def _merge_candidates(a: list[Candidate], b: list[Candidate], top_k: int) -> list[Candidate]:
        best: dict[str, Candidate] = {}
        for c in list(a) + list(b):
            prev = best.get(c.text)
            if prev is None or c.score > prev.score:
                best[c.text] = c
        return sorted(best.values(), key=lambda c: -c.score)[:top_k]
