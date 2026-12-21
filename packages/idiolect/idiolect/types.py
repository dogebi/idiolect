from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EngineContext:
    """Optional caller context used to rank orthographic variants (e.g. IDE -> Docker, Chat -> 도커)."""

    app: str = ""
    lang: str = ""
    extra: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Candidate:
    """A single orthographic candidate suggested for a spoken/phonemic span."""

    text: str
    lang: str
    score: float
    source: str  # "acoustic_rag" | "personal_phoneme" | "p2g"


@dataclass(frozen=True)
class CandidateSpan:
    """A time-aligned or phonemic span paired with ranked multilingual orthographic candidates."""

    phonemes: str
    candidates: list[Candidate]
    start_sec: float | None = None
    end_sec: float | None = None

    def top_terms(self, limit: int = 3) -> list[str]:
        return [c.text for c in self.candidates[:limit]]
