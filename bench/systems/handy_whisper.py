"""Handy-equivalent open-source local ASR baseline: Whisper Large-v3-Turbo (1.61 GB, no Audio RAG)."""

from __future__ import annotations

import numpy as np
from mlx_audio.stt import load as load_stt


class HandyWhisperTurbo:
    """Whisper Large-v3-Turbo baseline representing Handy / generic local Whisper dictation apps."""

    model_id = "mlx-community/whisper-large-v3-turbo"

    def __init__(self, model_id: str | None = None):
        self.model = load_stt(model_id or self.model_id)
        if getattr(self.model, "_processor", None) is None:
            from transformers import WhisperProcessor
            self.model._processor = WhisperProcessor.from_pretrained("openai/whisper-large-v3-turbo")
        self.last_timings: dict = {}

    def reset(self, seed: int = 0) -> None:
        pass

    def enroll(self, terms: list[str]) -> None:
        pass

    def feedback(self, output: str, corrected: str, ctx: dict) -> None:
        pass

    def transcribe(self, audio: np.ndarray, sr: int, ctx: dict) -> str:
        if audio.size < 1600 or float(np.max(np.abs(audio))) <= 0.001:
            self.last_timings = {"raw": ""}
            return ""
        lang = ctx.get("lang", "Korean")
        lcode = {"Korean": "ko", "English": "en", "Japanese": "ja", "Chinese": "zh"}.get(lang, "ko")
        res = self.model.generate(audio.astype(np.float32), language=lcode)
        out = (res.text if hasattr(res, "text") else str(res)).strip()
        self.last_timings = {"raw": out}
        return out
