#!/usr/bin/env python3
"""Probe: draft-free term retrieval on Qwen's audio encoder.

Each dictionary term is spoken by TTS (Korean + English voice), encoded by the frozen Qwen audio tower, and
matched against the utterance's encoder frames by sliding cosine (template slides over the utterance, a few
time-stretch factors). Prints recall@5 on bench/episodes/real_self_v1.jsonl vocab episode.

  experiments/cohere-nano-bench/.venv/bin/python bench/probe_audio_retrieval.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(BENCH))
import idiolect_asr_daemon as daemon  # noqa: E402
from run import load_wav  # noqa: E402

VOICES = ("Yuna", "Samantha")
STRETCH = (0.8, 1.0, 1.25)


def tts_pcm(text: str, voice: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        aiff, wav = Path(d) / "t.aiff", Path(d) / "t.wav"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(wav)], check=True)
        a = load_wav(wav)
    keep = np.where(np.abs(a) > 0.02)[0]  # trim TTS lead/tail silence
    return a[keep[0]: keep[-1] + 1] if keep.size else a


class Encoder:
    def __init__(self, model_dir: Path):
        self.state = daemon.MLXRuntimeState(str(model_dir), tempfile.mkdtemp(), idle_sleep_seconds=10**9)
        self.state.ensure_loaded_locked()

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        m = self.state.model
        inp, mask, _ = m._preprocess_audio(audio.astype(np.float32))
        af = np.array(m.get_audio_features(inp, mask).astype(daemon.mx.float32))
        af = af.reshape(-1, af.shape[-1])
        return af / (np.linalg.norm(af, axis=1, keepdims=True) + 1e-8)


def stretch(t: np.ndarray, f: float) -> np.ndarray:
    n = max(2, int(round(len(t) * f)))
    return t[np.linspace(0, len(t) - 1, n).round().astype(int)]


def score(q: np.ndarray, templates: list[np.ndarray]) -> float:
    best = -1.0
    for tpl in templates:
        for f in STRETCH:
            t = stretch(tpl, f)
            if len(t) > len(q):
                continue
            sims = q @ t.T  # [Tq, Tt]
            L = len(t)
            # diagonal mean cosine for every offset
            diag = np.array([np.trace(sims[o: o + L]) / L for o in range(len(q) - L + 1)])
            best = max(best, float(diag.max()))
    return best


def main() -> None:
    enc = Encoder(ROOT / "training/idiolect-asr/export/idiolect-asr-0.6b-koen-v0.6-8bit")
    ep = next(json.loads(l) for l in (BENCH / "episodes/real_self_v1.jsonl").read_text().splitlines() if '"id": "vocab"' in l)
    terms = [t["text"] for t in ep["enroll"]]
    tpl = {t: [enc(tts_pcm(t, v)) for v in VOICES] for t in terms}
    hits = n = 0
    for u in ep["utterances"]:
        q = enc(load_wav(Path(u["audio"])))
        ranked = sorted(terms, key=lambda t: -score(q, tpl[t]))[:5]
        for t in u["terms"]:
            n += 1
            hits += t in ranked
        print(u["id"], u["terms"], "→", ranked)
    print(f"recall@5 = {hits}/{n} = {hits / n:.3f}")


if __name__ == "__main__":
    main()
