# /// script
# dependencies = ["numpy"]
# ///
"""Synthesize the promo soundtrack (BGM + UI sound effects) from scratch: no samples, no licensed audio.

Run: uv run promo/audio/gen_audio.py promo/out/soundtrack.wav
SFX times follow the scene frames in promo/src/Root.tsx and Scenes.tsx (30fps); change them together.
"""
import sys
import wave

import numpy as np

SR = 48000
DUR = 56.0
N = int(SR * DUR)
BPM = 96
BEAT = 60 / BPM
rng = np.random.default_rng(7)


def t_(d):
    return np.arange(int(SR * d)) / SR


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def env_adsr(n, a, r, sustain=1.0):
    e = np.full(n, sustain)
    na, nr = int(SR * a), int(SR * r)
    na, nr = min(na, n), min(nr, n)
    e[:na] = np.linspace(0, sustain, na)
    e[n - nr :] *= np.linspace(1, 0, nr)
    return e


def add(buf, sig, at, gain=1.0, pan=0.0):
    i = int(at * SR)
    if i >= N:
        return
    sig = sig[: N - i] * gain
    l, r = np.sqrt((1 - pan) / 2), np.sqrt((1 + pan) / 2)
    buf[0, i : i + len(sig)] += sig * l
    buf[1, i : i + len(sig)] += sig * r


def lowpass(x, cutoff):
    # one-pole, good enough for softening
    a = np.exp(-2 * np.pi * cutoff / SR)
    y = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc = (1 - a) * x[i] + a * acc
        y[i] = acc
    return y


music = np.zeros((2, N))
sfx = np.zeros((2, N))

# ---------------------------------------------------------------- music
# D major, 2 bars per chord (5s): Dmaj9 – Bm9 – Gmaj9 – Asus4/A
CHORDS = [
    [50, 57, 61, 64, 66],  # D A C# E F#
    [47, 54, 57, 61, 62],  # B F# A C# D
    [43, 50, 54, 57, 59],  # G D F# A B
    [45, 52, 57, 59, 64],  # A E A B E
]
BAR = 4 * BEAT
CH_LEN = 2 * BAR


def pad_note(freq, d):
    t = t_(d)
    s = sum(np.sin(2 * np.pi * freq * k * t + rng.random()) / k**1.6 for k in (1, 2, 3))
    s += 0.6 * np.sin(2 * np.pi * freq * 1.003 * t)  # slow chorus
    return s * env_adsr(len(t), 1.6, 1.8)


ch_start = 0.0
ci = 0
while ch_start < DUR - 1:
    notes = CHORDS[ci % 4] if ch_start < 49 else CHORDS[0]
    d = min(CH_LEN + 1.5, DUR - ch_start)
    for m in notes:
        add(music, pad_note(hz(m), d), ch_start, 0.045, pan=rng.uniform(-0.4, 0.4))
    # soft sub
    add(music, np.sin(2 * np.pi * hz(notes[0] - 12) * t_(d)) * env_adsr(int(SR * d), 0.8, 1.5), ch_start, 0.07)
    ch_start += CH_LEN
    ci += 1


def pluck(freq, d=0.9):
    t = t_(d)
    s = np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * freq * 2 * t) * np.exp(-t * 9)
    return s * np.exp(-t * 5.5) * env_adsr(len(t), 0.004, 0.05)


# eighth-note arpeggio from the dictation scene (3s) until the outro, thinner during the dream scene
t = 3.0
k = 0
while t < 51.0:
    chord = CHORDS[int(t // CH_LEN) % 4]
    pattern = [chord[1] + 12, chord[3] + 12, chord[2] + 12, chord[4] + 12]
    dream = 27.0 <= t < 37.0
    if not (dream and k % 2):
        add(music, pluck(hz(pattern[k % 4])), t, 0.07 if not dream else 0.05, pan=0.35 if k % 2 else -0.35)
    t += BEAT / 2
    k += 1

# off-beat shaker (noise burst), scenes 2–6 except dream
t = 3.0 + BEAT / 2
while t < 51.0:
    if not 27.0 <= t < 37.0:
        n = rng.standard_normal(int(SR * 0.06)) * np.exp(-t_(0.06) * 60)
        n = n - lowpass(n, 5000)  # keep it airy
        add(music, n, t, 0.05, pan=0.2)
    t += BEAT

# outro resolve: bell-ish D chord
for i, m in enumerate([62, 66, 69, 74]):
    tt = t_(4.5)
    bell = (np.sin(2 * np.pi * hz(m) * tt) + 0.3 * np.sin(2 * np.pi * hz(m) * 2.76 * tt) * np.exp(-tt * 3)) * np.exp(-tt * 0.9)
    add(music, bell, 51.2 + i * 0.09, 0.09, pan=-0.3 + i * 0.2)

# fades
fade_in = np.clip(np.arange(N) / (SR * 1.5), 0, 1)
fade_out = np.clip((N - np.arange(N)) / (SR * 3.0), 0, 1)
music *= fade_in * fade_out

# ---------------------------------------------------------------- sfx
def click(d=0.035, tone=2400, decay=140):
    t = t_(d)
    n = rng.standard_normal(len(t)) * np.exp(-t * decay)
    return 0.6 * n + 0.5 * np.sin(2 * np.pi * tone * t) * np.exp(-t * decay * 1.5)


def blip(f0, f1, d=0.14, g=1.0):
    t = t_(d)
    f = np.linspace(f0, f1, len(t))
    ph = 2 * np.pi * np.cumsum(f) / SR
    return g * np.sin(ph) * np.exp(-t * 18) * env_adsr(len(t), 0.004, 0.03)


def chime(midis, gap=0.08):
    out = np.zeros(int(SR * (0.9 + gap * len(midis))))
    for i, m in enumerate(midis):
        tt = t_(0.9)
        s = (np.sin(2 * np.pi * hz(m) * tt) + 0.25 * np.sin(2 * np.pi * hz(m) * 3 * tt) * np.exp(-tt * 8)) * np.exp(-tt * 4.5)
        j = int(i * gap * SR)
        out[j : j + len(s)] += s
    return out


def whoosh(d=0.6):
    n = rng.standard_normal(int(SR * d))
    n = lowpass(n, 1800)
    e = np.sin(np.linspace(0, np.pi, len(n))) ** 2
    return n * e


def swell(d=1.6, f=hz(81)):
    t = t_(d)
    s = np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * f * 1.5 * t)
    return s * np.sin(np.linspace(0, np.pi, len(t))) ** 2


key_thock = (lambda t: np.sin(2 * np.pi * 170 * t) * np.exp(-t * 45))(t_(0.12)) + np.pad(click(0.03, 1700, 170), (0, int(SR * 0.09)))[: int(SR * 0.12)] * 0.5
key_tick = click(0.03, 3200, 200)

f = lambda frame: frame / 30.0  # noqa: E731  scene frames → seconds
D0, L0, R0, S0, N0, O0 = 90, 480, 810, 1110, 1320, 1530  # scene starts (Root.tsx)

def woof():
    """Small-dog bark: glottal pulse train with a fast pitch rise-fall, two formants, noisy attack."""
    d = 0.24
    t = t_(d)
    f0 = 420 + 380 * np.sin(np.pi * np.clip(t / 0.16, 0, 1)) ** 0.7 * np.exp(-t * 4)
    ph = 2 * np.pi * np.cumsum(f0) / SR
    src = sum(np.sin(k * ph) / k for k in range(1, 14))
    form = np.zeros_like(src)
    for fc, bw, g in ((900, 260, 1.0), (1900, 400, 0.55), (3100, 600, 0.25)):
        # two-pole resonator
        r = np.exp(-np.pi * bw / SR)
        b1, b2 = 2 * r * np.cos(2 * np.pi * fc / SR), -r * r
        y1 = y2 = 0.0
        out = np.empty_like(src)
        for i, x in enumerate(src):
            y = x + b1 * y1 + b2 * y2
            out[i] = y
            y2, y1 = y1, y
        form += g * out / np.max(np.abs(out))
    noise = rng.standard_normal(len(t)) * np.exp(-t * 70)
    env = np.minimum(1, t / 0.006) * np.exp(-np.maximum(0, t - 0.05) * 22)
    return (form + 0.5 * noise) * env


# Intro: dog greeting, bark at frame 14 (Scenes.tsx BARK)
add(sfx, woof(), f(14), 0.42)

# Dictation: press 36, release 214, done 232
add(sfx, key_thock, f(D0 + 36), 0.55)
add(sfx, blip(520, 880, 0.16), f(D0 + 37), 0.22)  # notch opens
add(sfx, key_tick, f(D0 + 244), 0.35)
add(sfx, blip(700, 500, 0.12), f(D0 + 245), 0.14)  # refining
add(sfx, chime([74, 81]), f(D0 + 262), 0.22)  # done
add(sfx, whoosh(0.7), f(D0 + 326), 0.06)  # zoom out

# Learn: select 40, type 70/80, learned 104, map 176, pull 216
add(sfx, key_tick, f(L0 + 40), 0.25)
add(sfx, key_tick, f(L0 + 70), 0.35, pan=0.1)
add(sfx, key_tick, f(L0 + 80), 0.35, pan=-0.1)
add(sfx, chime([74, 78, 81, 86], 0.07), f(L0 + 104), 0.2)  # learned
add(sfx, whoosh(0.8), f(L0 + 172), 0.07)
add(sfx, swell(1.4, hz(69)), f(L0 + 216), 0.06)

# Dream: menu zoom 10, progress 40–110, cards 118/152/186, check 198
add(sfx, whoosh(0.9), f(R0 + 8), 0.06)
add(sfx, swell(2.4, hz(74)), f(R0 + 40), 0.05)
for i, fr in enumerate((118, 152, 186)):
    add(sfx, blip(660 + 110 * i, 990 + 110 * i, 0.12), f(R0 + fr), 0.16, pan=-0.4 + 0.4 * i)
add(sfx, chime([81, 86]), f(R0 + 198), 0.17)

# Studio: window in 6, rows 40+14i
add(sfx, whoosh(0.6), f(S0 + 4), 0.06)
for i in range(4):
    add(sfx, key_tick, f(S0 + 40 + i * 14), 0.14)

# Numbers: cards 16+12i, bars 84
for i in range(3):
    add(sfx, blip(600, 900, 0.1), f(N0 + 16 + i * 12), 0.14, pan=-0.4 + 0.4 * i)
add(sfx, swell(1.5, hz(62)), f(N0 + 84), 0.06)

# ---------------------------------------------------------------- mix
mix = music + sfx
peak = np.max(np.abs(mix))
mix = mix / peak * 0.89
pcm = (np.clip(mix, -1, 1).T * 32767).astype("<i2")

out = sys.argv[1] if len(sys.argv) > 1 else "soundtrack.wav"
with wave.open(out, "wb") as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes(pcm.tobytes())
assert abs(len(pcm) / SR - DUR) < 0.01
print(out, f"{len(pcm) / SR:.2f}s")
