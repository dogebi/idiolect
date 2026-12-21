#!/usr/bin/env python3
"""Shared utilities, prompt schema, text cleaners, and metrics for Idiolect-ASR training."""

import re
from pathlib import Path
from typing import Iterable

DEFAULT_MODEL_ID = "mlx-community/Qwen3-ASR-0.6B-bf16"

LORA_CONFIG_DEFAULT = {
    "rank": 8,
    "scale": 1.0,
    "dropout": 0.05,
    "keys": [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
    ],
}


def format_system_prompt(
    mode: str = "clean",
    vocab: Iterable[str] | None = None,
    style: str | None = None,
    ctx: str | None = None,
) -> str:
    """
    Canonical system_prompt used identically in training and Idiolect app inference.
      mode=clean      : remove fillers/stutters/self-repairs + smart punctuation
      style=casual    : optional messenger style (preserves natural laughter -> ㅋㅋ/haha/笑)
      ctx=...         : optional previous sentence context for seamless continuity
      vocab=...       : top-K terms retrieved from Acoustic RAG & local dictionary
    """
    parts = [f"mode={mode}"]
    if style and style.strip():
        parts.append(f"style={style.strip()}")
    if ctx and ctx.strip():
        parts.append("ctx=" + ctx.strip()[:120])
    cleaned_vocab = [v.strip() for v in (vocab or []) if v and v.strip()]
    if cleaned_vocab:
        parts.append("vocab=" + ", ".join(cleaned_vocab))
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# KsponSpeech raw transcript parser & deterministic Korean filler cleaner
# ---------------------------------------------------------------------------
_DUAL_RE = re.compile(r"\(([^()]+)\)/\(([^()]+)\)")
_TAG_RE = re.compile(r"\b[blnou]/|[/*+]")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Strictly unambiguous Korean hesitation fillers only (never strips content words like 그/이제/약간/뭐!)
_KO_LEADING_FILLERS = {
    "어", "어어", "음", "음음", "으음", "아", "아아",
    "저기", "저기요", "그니까", "그러니까", "어디보자",
}
_KO_MID_FILLERS = {
    "어", "어어", "음", "음음", "으음", "그니까", "그러니까", "저기",
}
_KO_QUESTION_ENDINGS = (
    "까요", "나요", "가요", "지요", "죠", "는지", "은지", "인지", "던지",
    "니", "냐", "어때", "어때요", "있어", "있어요", "없어", "없어요",
    "먹지", "할까", "될까", "볼까", "갈까", "줄래", "줄래요", "실래요",
)
_KO_INTERROGATIVES = ("뭐", "무엇", "누구", "누가", "언제", "어디", "어떻게", "왜", "얼마나", "몇", "어느", "무슨")


def parse_kspon_orthographic(raw: str) -> str:
    """Convert KsponSpeech dual transcription `(철자)/(발음)` + tags into raw spoken text."""
    text = raw.strip()
    # Keep first group (orthographic form) in (orthographic)/(phonetic)
    text = _DUAL_RE.sub(r"\1", text)
    text = _TAG_RE.sub(" ", text)
    text = re.sub(r"[()]", "", text)
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def apply_korean_smart_punctuation(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    if text[-1] in ".?!…":
        return text
    is_q = any(text.endswith(end) for end in _KO_QUESTION_ENDINGS) or (
        any(w in text.split() for w in _KO_INTERROGATIVES) and text.endswith(("지", "야", "요", "까", "나"))
    )
    return text + ("?" if is_q else ".")


def clean_kspon_transcript(raw_spoken: str) -> str:
    """Remove conservative Korean spoken fillers & consecutive exact word repetitions + add punctuation."""
    tokens = raw_spoken.split()
    if not tokens:
        return ""

    # 1. Strip leading fillers
    while len(tokens) > 1 and tokens[0] in _KO_LEADING_FILLERS:
        tokens.pop(0)

    # 2. Strip mid-utterance hesitation fillers & immediate exact duplicates ("그 그 사람" -> "그 사람")
    cleaned: list[str] = []
    for tok in tokens:
        if tok in _KO_MID_FILLERS:
            continue
        if cleaned and cleaned[-1] == tok:
            continue
        cleaned.append(tok)

    if not cleaned:
        return ""
    return apply_korean_smart_punctuation(" ".join(cleaned))


# ---------------------------------------------------------------------------
# Evaluation Metrics (WER for English, CER for Korean)
# ---------------------------------------------------------------------------
EN_FILLER_RE = re.compile(r"\b(uh|um|uhm|er|erm|you know)\b", re.IGNORECASE)
KO_FILLER_RE = re.compile(r"(^|\s)(어|음|저기|일단|그냥|그니까|그러니까)(\s|$)")
JA_FILLER_RE = re.compile(r"(えーと|えっと|あのー|あのう|えーっと|まあ、)")
ZH_FILLER_RE = re.compile(r"(^|[，。,\s])(那个|呃|嗯|就是说)([，。,\s]|$)")


def normalize_tokens(text: str, language: str) -> list[str]:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s가-힣\u3040-\u30ff\u4e00-\u9fff]", "", text)
    if language in ("Korean", "Japanese", "Chinese"):
        return list(re.sub(r"\s+", "", text))
    return text.split()


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    n, m = len(ref), len(hyp)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            temp = dp[j]
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = temp
    return dp[m]


def error_rate(ref_text: str, hyp_text: str, language: str) -> float:
    ref = normalize_tokens(ref_text, language)
    hyp = normalize_tokens(hyp_text, language)
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance(ref, hyp) / len(ref)


def has_filler(text: str, language: str) -> bool:
    if language == "English":
        return bool(EN_FILLER_RE.search(text))
    if language == "Japanese":
        return bool(JA_FILLER_RE.search(text))
    if language == "Chinese":
        return bool(ZH_FILLER_RE.search(text))
    return bool(KO_FILLER_RE.search(text))
