"""Korean narration for the promo with Qwen3-TTS (CustomVoice, speaker Sohee) via mlx-audio.

Run in a venv with mlx-audio + soundfile installed:
  python promo/audio/gen_voice.py promo/out/voice
Takes can't be auditioned by ear here, so each line gets TAKES takes and an automatic pick:
  1) Whisper transcript closest to the script (pronunciation), then
  2) the brightest delivery: higher median pitch, more pitch movement, faster speech (avoids flat/"sulky" takes).
Writes lineNN.wav plus lines.json. Start times follow promo/src/Root.tsx scene starts.
"""
import json
import os
import re
import sys

import numpy as np
import soundfile as sf
from mlx_audio.stt.utils import load_model as load_stt
from mlx_audio.tts.utils import load_model

MODEL = os.environ.get("QWEN_TTS_MODEL", "mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-8bit")
STT = "mlx-community/whisper-large-v3-turbo-asr-fp16"
TAKES = 4
# One instruct for every narrator line so the mood stays the same from line to line.
BRIGHT = "새로 찾은 앱을 친구에게 신나게 소개하듯, 밝고 경쾌하게 미소 띤 목소리로 조금 빠르게 말해 주세요. 처음부터 끝까지 같은 기분으로, 끊어 읽지 마세요."
CASUAL = "혼잣말로 메모를 받아 적게 하듯 편하고 자연스러운 말투로, 보통 빠르기로 말해 주세요."

# (start sec, window end sec, text, instruct). Scenes: intro 0 (bark 0.47s), dictation 3, learn 16, dream 27, studio 37, numbers 44, outro 51.
LINES = [
    (1.5, 4.4, "말만 하세요. 적는 건 제가 할게요.", BRIGHT),
    (4.6, 11.2, "음… 목요일에, 어… 슈퍼베이스로 배포할게요.", CASUAL),
    (12.3, 15.9, "어, 음 같은 추임새는 빼고, 깔끔하게.", BRIGHT),
    (16.3, 19.6, "틀린 단어는 한 번만 고쳐 주세요.", BRIGHT),
    (22.3, 26.8, "다음부턴 알아서 맞게 적어요.", BRIGHT),
    (27.4, 31.7, "맥을 쉬게 두는 동안엔, 내 발음이랑 말투를 조용히 익히고요.", BRIGHT),
    (32.2, 36.8, "더 나아질 때만 반영해요.", BRIGHT),
    (37.4, 43.8, "기록이랑 단어장도 한눈에 보이고요.", BRIGHT),
    (44.4, 50.8, "목소리는 맥 밖으로 안 나가요. 빠르고, 정확하게.", BRIGHT),
    (51.5, 55.6, "이디오렉트. 지금 무료로 써 보세요.", BRIGHT),
]


def norm(s):
    return re.sub(r"[^가-힣a-zA-Z0-9]", "", s).lower()


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def f0_track(a, sr):
    """Autocorrelation pitch per 40ms frame over voiced frames (75–400 Hz)."""
    hop, win = int(0.02 * sr), int(0.04 * sr)
    lo, hi = int(sr / 400), int(sr / 75)
    rms_all = np.sqrt(np.mean(a**2)) + 1e-9
    out = []
    for s in range(0, len(a) - win, hop):
        x = a[s : s + win] - a[s : s + win].mean()
        if np.sqrt(np.mean(x**2)) < 0.5 * rms_all:
            continue
        ac = np.correlate(x, x, "full")[win - 1 :]
        if ac[0] <= 0:
            continue
        lag = lo + int(np.argmax(ac[lo:hi]))
        if ac[lag] / ac[0] > 0.45:
            out.append(sr / lag)
    return np.array(out)


def brightness(a, sr, text):
    nz = np.flatnonzero(np.abs(a) > 0.01)
    span = (nz[-1] - nz[0]) / sr if len(nz) else 1.0
    f0 = f0_track(a, sr)
    if len(f0) < 5:
        return 0.0, span
    semis = 12 * np.log2(f0 / 100.0)
    rate = len(norm(text)) / span  # syllables per second
    return float(np.median(semis) + 0.6 * np.std(semis) + 1.2 * rate), span


out_dir = sys.argv[1] if len(sys.argv) > 1 else "voice"
os.makedirs(out_dir, exist_ok=True)
# ONLY=1,2 regenerates just those lines and keeps the rest of lines.json
ONLY = {int(x) for x in os.environ["ONLY"].split(",")} if os.environ.get("ONLY") else None
old = {m["file"]: m for m in json.load(open(os.path.join(out_dir, "lines.json")))} if ONLY else {}
tts = load_model(MODEL)
stt = load_stt(STT)
sr = tts.sample_rate
manifest = []
for i, (start, end, text, instruct) in enumerate(LINES):
    if ONLY is not None and i not in ONLY:
        manifest.append(old[os.path.join(out_dir, f"line{i:02d}.wav")])
        continue
    takes = []
    for k in range(TAKES):
        res = list(tts.generate_custom_voice(text=text, speaker="Sohee", language="Korean", instruct=instruct))
        audio = np.concatenate([np.array(r.audio) for r in res]).astype(np.float32)
        tmp = os.path.join(out_dir, f"line{i:02d}_take{k}.wav")
        sf.write(tmp, audio, sr)
        heard = stt.generate(tmp, language="ko").text.strip()
        bright, span = brightness(audio, sr, text)
        fits = span <= (end - start) * 1.15  # mix.py can speed up to 1.15×
        takes.append({"cer": cer(text, heard), "bright": bright, "span": span, "fits": fits, "tmp": tmp, "heard": heard})
    # pronunciation first (CER bucketed), then must fit the window, then brightest
    takes.sort(key=lambda t: (round(t["cer"] * 10), not t["fits"], -t["bright"]))
    best = takes[0]
    path = os.path.join(out_dir, f"line{i:02d}.wav")
    os.replace(best["tmp"], path)
    for t in takes[1:]:
        os.remove(t["tmp"])
    manifest.append({"file": path, "start": start, "end": end, "dur": round(best["span"], 3), "text": text, "heard": best["heard"], "cer": round(best["cer"], 3), "bright": round(best["bright"], 2), "all_bright": [round(t["bright"], 2) for t in takes]})
    print(f"{i:02d} {best['span']:5.2f}s/{end - start:4.1f}s cer={best['cer']:.2f} bright={best['bright']:.1f} (takes {[round(t['bright'], 1) for t in takes]})  {text}  ← {best['heard']}", flush=True)
json.dump(manifest, open(os.path.join(out_dir, "lines.json"), "w"), ensure_ascii=False, indent=1)
