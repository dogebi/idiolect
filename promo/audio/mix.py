# /// script
# dependencies = ["numpy", "soundfile"]
# ///
"""Mix narration (voice/lines.json) over the soundtrack with ducking.

Run: uv run promo/audio/mix.py promo/out/soundtrack.wav promo/out/voice/lines.json promo/out/mix.wav
"""
import json
import sys

import numpy as np
import soundfile as sf

SR = 48000
bed, sr = sf.read(sys.argv[1], always_2d=True)
assert sr == SR
bed = bed.T  # (2, N)
N = bed.shape[1]
voice = np.zeros(N)

for ln in json.load(open(sys.argv[2])):
    v, vsr = sf.read(ln["file"])
    if v.ndim > 1:
        v = v.mean(axis=1)
    # resample to 48k by linear interpolation; speed up (≤1.15×) only if the line overruns its window
    window = ln["end"] - ln["start"]
    speed = min(1.15, max(1.0, (len(v) / vsr) / window))
    n_out = int(len(v) / vsr / speed * SR)
    v = np.interp(np.linspace(0, len(v) - 1, n_out), np.arange(len(v)), v)
    # trim leading silence so the line starts on time
    nz = np.flatnonzero(np.abs(v) > 0.01)
    if len(nz):
        v = v[max(0, nz[0] - int(0.03 * SR)) :]
    i = int(ln["start"] * SR)
    v = v[: N - i]
    voice[i : i + len(v)] += v / (np.max(np.abs(v)) + 1e-9) * 0.8
    if speed > 1.0 or len(v) / SR > window:
        print(f"note: '{ln['text']}' {len(v)/SR:.2f}s in {window:.1f}s window (speed {speed:.2f})")

# ducking: bed drops ~8dB under speech, 80ms attack / 400ms release
env = np.abs(voice) > 0.02
gain = np.ones(N)
g = 1.0
att, rel = np.exp(-1 / (0.08 * SR)), np.exp(-1 / (0.4 * SR))
target_low = 0.4
for i in range(N):
    tgt = target_low if env[i] else 1.0
    c = att if tgt < g else rel
    g = tgt + (g - tgt) * c
    gain[i] = g

mix = bed * gain + voice[None, :] * 0.9
mix /= max(1.0, np.max(np.abs(mix)) / 0.95)
sf.write(sys.argv[3], mix.T, SR, subtype="PCM_16")
print(sys.argv[3], f"{N/SR:.2f}s")
