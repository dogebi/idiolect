#!/usr/bin/env python3
"""Record the real_self split: reads bench/record/prompts_v1.tsv, one take per prompt.

  experiments/cohere-nano-bench/.venv/bin/python bench/record/record.py            # resume where you left off
  experiments/cohere-nano-bench/.venv/bin/python bench/record/record.py --only v   # only ids starting with 'v'
  experiments/cohere-nano-bench/.venv/bin/python bench/record/record.py --redo a03

Keys per prompt: Enter = start/stop, r = redo last take, s = skip, q = quit.
Audio → bench/data/real_self_v1/<id>.wav (16 kHz mono int16, gitignored, never used for training).
"""

from __future__ import annotations

import argparse
import queue
import sys
import wave
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
PROMPTS = BENCH / "record/prompts_v1.tsv"
OUT = BENCH / "data/real_self_v1"
SR = 16000


def load_prompts() -> list[dict]:
    rows = []
    for line in PROMPTS.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        cols = (line.split("\t") + [""] * 5)[:5]
        rows.append(dict(zip(["id", "set", "say", "ref", "terms"], cols)))
    return rows


def record_once():
    import numpy as np
    import sounddevice as sd

    q: queue.Queue = queue.Queue()
    with sd.InputStream(samplerate=SR, channels=1, dtype="int16", callback=lambda d, *_: q.put(d.copy())):
        input("  ● 녹음 중… 다 읽었으면 Enter ")
    chunks = []
    while not q.empty():
        chunks.append(q.get())
    return np.concatenate(chunks)[:, 0] if chunks else np.zeros(0, np.int16)


def save(path: Path, pcm) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def main() -> None:
    import numpy as np
    import sounddevice as sd

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="id prefix filter, e.g. a / t / v / c")
    ap.add_argument("--redo", nargs="*", default=[])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [r for r in load_prompts() if r["id"].startswith(a.only)]
    todo = [r for r in rows if r["id"] in a.redo or not (OUT / f"{r['id']}.wav").exists()]
    print(f"마이크: {sd.query_devices(kind='input')['name']}  ·  남은 문장 {len(todo)}/{len(rows)}")
    print("평소 말투·속도로 읽어 주세요. 말버릇(clean) 문장은 적힌 '어/음'도 자연스럽게.\n")
    for i, r in enumerate(todo, 1):
        while True:
            print(f"[{i}/{len(todo)}] {r['id']} ({r['set']})\n    {r['say']}")
            cmd = input("  Enter=시작  s=건너뛰기  q=종료 > ").strip().lower()
            if cmd == "q":
                return
            if cmd == "s":
                break
            pcm = record_once()
            sec = len(pcm) / SR
            peak = int(np.abs(pcm).max()) if pcm.size else 0
            warn = "  ⚠ 너무 짧음" if sec < 0.8 else ("  ⚠ 소리가 작음" if peak < 1500 else "")
            print(f"  {sec:.1f}s, peak {peak}{warn}")
            if peak == 0:  # mic delivered pure zeros (device hiccup); never save it
                print("  ✗ 무음만 녹음됨, 다시 녹음합니다")
                continue
            if input("  저장=Enter  다시=r > ").strip().lower() == "r":
                continue
            save(OUT / f"{r['id']}.wav", pcm)
            break
    print(f"\n완료. {len(list(OUT.glob('*.wav')))}개 녹음됨 → {OUT}")
    print("에피소드 만들기: python3 bench/build_real_self.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\n중단 (저장된 녹음은 유지됨)")
