"""Bench adapters: Rust DSP → frozen encoder → CTC head (greedy) → Rust polish. No personalization yet.

  --system bench/systems/ctc_head.py:CTCCohere
  --system bench/systems/ctc_head.py:CTCQwen
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from idiolect_app import MODELS, ROOT, AppHarness, RustCore, daemon  # noqa: E402

sys.path.insert(0, str(ROOT / "training/idiolect-ctc"))
import ctc  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

QWEN_DIR = ROOT / "training/idiolect-asr/export/idiolect-asr-0.6b-koen-v0.6-8bit"
PAD = np.zeros(int(16000 * 0.22), np.float32)


class CTCSystem(AppHarness):
    encoder: str
    personal = False

    def reset(self, state_dir: Path) -> None:
        if getattr(self, "core", None):
            self.core.close()
        self.core = RustCore(state_dir / "idiolect.sqlite3")
        if not hasattr(self, "head"):  # stateless across episodes: load once
            self.state = daemon.MLXRuntimeState(str(self.model_dir), str(state_dir / "personal"), auto_train_threshold=10**6, idle_sleep_seconds=10**9)
            self.state.ensure_loaded_locked()
            self.head, self.vocab, _ = ctc.load(ROOT / f"training/idiolect-ctc/checkpoints/ctc_{self.encoder}")
            self.tok = AutoTokenizer.from_pretrained(str(QWEN_DIR))
        self.last_timings = {}

    def _encode(self, audio: np.ndarray) -> np.ndarray:
        a = np.concatenate([PAD, audio, PAD])
        if self.encoder == "qwen":
            return np.array(self.state._extract_audio_h16_and_features_locked(a)[1].astype(mx.float32))
        return self.state._extract_cohere_encoder_locked(a)

    def transcribe(self, audio: np.ndarray, sr: int, ctx: dict) -> str:
        app = ctx.get("app", "")
        t0 = time.perf_counter()
        pcm = self.core.compact_pcm(audio)
        if pcm.size < 1600:
            return ""
        t1 = time.perf_counter()
        h = self._encode(pcm)
        t2 = time.perf_counter()
        lg = np.array(self.head(mx.array(h[None]), mx.array([h.shape[0]]))[0])
        raw = self.tok.decode(self.vocab.decode(ctc.greedy(lg))).strip()
        t3 = time.perf_counter()
        out = self.core(cmd="polish", raw_text=raw, bundle_id=app, polish_enabled=True)["report"]["cleaned_text"] if raw else ""
        self.last_timings = {"dsp_ms": round((t1 - t0) * 1000, 2), "enc_ms": round((t2 - t1) * 1000, 1),
                             "ctc_ms": round((t3 - t2) * 1000, 1), "raw": raw}
        return out

    def feedback(self, output: str, corrected: str, ctx: dict) -> None:
        pass


class CTCCohere(CTCSystem):
    encoder = "cohere"
    model_dir = MODELS / "cohere-transcribe-2.0-nano-8bit"


class CTCQwen(CTCSystem):
    encoder = "qwen"
    model_dir = QWEN_DIR
