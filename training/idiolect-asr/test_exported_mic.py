#!/usr/bin/env python3
"""
Interactive microphone test for the exported fused MLX 8-bit/4-bit Idiolect-ASR model.

Supports live toggling of:
  - Language: Korean ('k') / English ('e')
  - Mode: clean / structured ('s')
  - Live Vocab Context: 'v React Query, Supabase, Idiolect' (or 'v' to clear)

Usage:
  ./experiments/qwen3-asr-refine/.venv/bin/python training/idiolect-asr/test_exported_mic.py
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import sounddevice as sd
import soundfile as sf
from mlx_audio.stt import load as load_stt

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import format_system_prompt

DEFAULT_EXPORT = SCRIPT_DIR / "export" / "idiolect-asr-0.6b-koen-quick-8bit"


def record_until_enter(sr: int = 16000) -> np.ndarray:
    chunks: list[np.ndarray] = []

    def callback(indata, frames, time_info, status):
        chunks.append(indata.copy())

    with sd.InputStream(samplerate=sr, channels=1, dtype="float32", callback=callback):
        input("  🔴 녹음 중... 말하고 끝나면 [Enter] > ")

    if not chunks:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(chunks, axis=0).reshape(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="?", help="Optional wav file path instead of live mic")
    parser.add_argument("--model-dir", default=str(DEFAULT_EXPORT))
    parser.add_argument("--lang", default="Korean", choices=["Korean", "English"])
    parser.add_argument("--mode", default="clean", choices=["clean", "structured"])
    parser.add_argument("--vocab", default="React Query, Supabase, Idiolect, FastAPI, Kubernetes")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        print(f"[Error] Exported model directory not found: {model_dir}")
        sys.exit(1)

    t0 = time.perf_counter()
    print(f"추출된 8-bit MLX 모델 로딩 중 ({model_dir.name})...")
    model = load_stt(str(model_dir))
    print(f"준비 완료! ({time.perf_counter() - t0:.1f}s)\n")

    lang = args.lang
    mode = args.mode
    vocab = [v.strip() for v in args.vocab.split(",") if v.strip()]

    if args.audio:
        sys_p = format_system_prompt(mode, vocab)
        t1 = time.perf_counter()
        out = model.generate(args.audio, language=lang, system_prompt=sys_p, temperature=0.0, verbose=False)
        ms = (time.perf_counter() - t1) * 1000.0
        text = (out.text if hasattr(out, "text") else str(out)).strip()
        print(f"[system_prompt] {sys_p}")
        print(f"[Idiolect-ASR 8-bit] ({ms:.0f}ms): {text}")
        return

    print("=== Idiolect-ASR 0.6B (Fused 8-bit MLX) 실시간 마이크 테스트 ===")
    print("  [Enter] 녹음 시작/종료 | 'k' 한국어 | 'e' 영어 | 's' clean/structured 전환")
    print("  'v 단어1, 단어2' 단어장 변경 (빈 'v'는 단어장 비우기) | 'q' 종료\n")

    while True:
        sys_p = format_system_prompt(mode, vocab)
        cmd = input(f"[{lang} | {sys_p}]\n녹음하려면 [Enter] > ").strip()
        low = cmd.lower()
        if low == "q":
            break
        if low == "k":
            lang = "Korean"
            continue
        if low == "e":
            lang = "English"
            continue
        if low == "s":
            mode = "structured" if mode == "clean" else "clean"
            print(f"  -> mode={mode} 로 변경했습니다.\n")
            continue
        if low == "v":
            vocab = []
            print("  -> vocab을 비웠습니다.\n")
            continue
        if low.startswith("v "):
            vocab = [w.strip() for w in cmd[2:].split(",") if w.strip()]
            print(f"  -> vocab={vocab}\n")
            continue

        audio = record_until_enter(sr=16000)
        dur = len(audio) / 16000.0
        if dur < 0.3:
            print("  (녹음이 너무 짧습니다.)\n")
            continue

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            pad = np.zeros(int(16000 * 0.25), dtype=np.float32)
            padded = np.concatenate([pad, audio, pad])
            sf.write(tmp_path, padded, 16000)
            t1 = time.perf_counter()
            out = model.generate(tmp_path, language=lang, system_prompt=sys_p, temperature=0.0, verbose=False)
            ms = (time.perf_counter() - t1) * 1000.0
            text = (out.text if hasattr(out, "text") else str(out)).strip()
            print(f"  ⏱ 녹음 {dur:.1f}s | 추론 {ms:.0f}ms")
            print(f"  ✨ 결과: {text}\n")
        finally:
            Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
