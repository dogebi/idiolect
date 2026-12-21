#!/usr/bin/env python3
"""
Step 1: Build balanced Korean + English + Ko-En Code-Switching dataset for Idiolect-ASR.

Sources (all open, gated=False on Hugging Face):
  1. amaai-lab/DisfluencySpeech   (real English disfluent speech -> clean Transcript C)
  2. DragonLine/ksponspeech       (real Korean spontaneous speech -> filler-cleaned + punctuated)
  3. kresnik/zeroth_korean        (real Korean clean speech anchor -> prevents spelling drift/over-deletion)
  4. Multi-voice Ko-En tech/work  (code-switching + vocab= context biasing + mode=structured toggle)

Usage:
  ./experiments/qwen3-asr-refine/.venv/bin/python training/idiolect-asr/1_build_dataset.py --scale v0.1
"""

import argparse
import json
import os
import random
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import librosa
import numpy as np
import soundfile as sf
from datasets import load_dataset

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    apply_korean_smart_punctuation,
    clean_kspon_transcript,
    format_system_prompt,
    parse_kspon_orthographic,
)

DATA_DIR = SCRIPT_DIR / "data"
AUDIO_DIR = DATA_DIR / "audio"

SCALE_PRESETS = {
    "quick": {"en": 200, "kspon": 200, "zeroth": 160, "koen": 90, "itn": 0, "liaison": 0, "eval_each": 12, "structured": True},
    "v0.1": {"en": 900, "kspon": 900, "zeroth": 700, "koen": 200, "itn": 0, "liaison": 0, "eval_each": 20, "structured": True},
    "v0.2": {"en": 1100, "kspon": 1200, "zeroth": 900, "koen": 450, "itn": 0, "liaison": 0, "eval_each": 20, "structured": True},
    "v0.3": {"en": 1100, "kspon": 2200, "zeroth": 900, "koen": 450, "itn": 180, "liaison": 100, "eval_each": 20, "structured": False},
    "full": {"en": 3000, "kspon": 3000, "zeroth": 1800, "koen": 500, "itn": 240, "liaison": 140, "eval_each": 40, "structured": False},
}

# ---------------------------------------------------------------------------
# Ko-En Code-Switching + Bidirectional vocab= Biasing (Train Set A vs Disjoint Eval Set B)
# ---------------------------------------------------------------------------
KOEN_TRAIN_TERMS = [
    ("리액트 쿼리", "React Query"),
    ("리액트", "React"),
    ("타입스크립트", "TypeScript"),
    ("그래프큐엘", "GraphQL"),
    ("포스트그레스큐엘", "PostgreSQL"),
    ("테일윈드", "Tailwind"),
    ("도커", "Docker"),
    ("넥스트제이에스", "Next.js"),
    ("파이토치", "PyTorch"),
    ("파이썬", "Python"),
    ("러스트", "Rust"),
    ("스위프트", "Swift"),
    ("스위프트유아이", "SwiftUI"),
    ("레디스", "Redis"),
    ("바이트", "Vite"),
    ("깃허브", "GitHub"),
    ("깃허브 액션", "GitHub Actions"),
    ("스트라이프", "Stripe"),
    ("버셀", "Vercel"),
    ("프리즈마", "Prisma"),
    ("몽고디비", "MongoDB"),
    ("파이어베이스", "Firebase"),
    ("엘라스틱서치", "Elasticsearch"),
    ("카프카", "Kafka"),
    ("테라폼", "Terraform"),
    ("젠킨스", "Jenkins"),
    ("노션", "Notion"),
    ("슬랙", "Slack"),
    ("피그마", "Figma"),
    ("리니어", "Linear"),
    ("지라", "Jira"),
    ("엑스코드", "Xcode"),
    ("풀리퀘스트", "PR"),
    ("에이피아이", "API"),
    ("제이슨", "JSON"),
    ("웹소켓", "WebSocket"),
    ("오쓰", "OAuth"),
    ("에스큐엘", "SQL"),
    ("유알엘", "URL"),
    ("피디에프", "PDF"),
    ("씨에스브이", "CSV"),
    ("케이피아이", "KPI"),
    ("큐에이", "QA"),
    ("유엑스", "UX"),
    ("유아이", "UI"),
    ("엘엘엠", "LLM"),
    ("로라", "LoRA"),
    ("엠엘엑스", "MLX"),
    ("지피유", "GPU"),
    ("맥북", "MacBook"),
    ("에어팟", "AirPods"),
    ("아이폰", "iPhone"),
    ("맥오에스", "macOS"),
    ("줌", "Zoom"),
    ("유튜브", "YouTube"),
    ("구글 독스", "Google Docs"),
]

# Strictly unseen in training -> measures TRUE zero-shot bidirectional vocab= generalization!
KOEN_UNSEEN_EVAL_TERMS = [
    ("수파베이스", "Supabase"),
    ("쿠버네티스", "Kubernetes"),
    ("패스트에이피아이", "FastAPI"),
    ("클라우드플레어", "Cloudflare"),
    ("앤트로픽", "Anthropic"),
    ("이디오렉트", "Idiolect"),
    ("랭체인", "LangChain"),
    ("주스탠드", "Zustand"),
    ("레이캐스트", "Raycast"),
    ("옵시디언", "Obsidian"),
]

KOEN_TEMPLATES = [
    ("어 {spoken} 설정이 음 자꾸 꼬이는 것 같아요", "{canon} 설정이 자꾸 꼬이는 것 같아요."),
    ("음 일단 {spoken} 쪽 로그를 어 먼저 확인해 볼게요", "{canon} 쪽 로그를 먼저 확인해 볼게요."),
    ("그냥 {spoken} 버전을 어 올려서 다시 빌드해 볼까요", "{canon} 버전을 올려서 다시 빌드해 볼까요?"),
    ("저기 {spoken} 문서가 음 어디에 정리되어 있나요", "{canon} 문서가 어디에 정리되어 있나요?"),
    ("어 {spoken} 연동 테스트가 음 생각보다 빠르게 끝났어요", "{canon} 연동 테스트가 생각보다 빠르게 끝났어요."),
    ("일단 {spoken} 에러 원인부터 어 찾아야 할 것 같아요", "{canon} 에러 원인부터 찾아야 할 것 같아요."),
    ("음 {spoken} 응답 속도가 어 예전보다 훨씬 빨라졌네요", "{canon} 응답 속도가 예전보다 훨씬 빨라졌네요."),
    ("그냥 {spoken} 코드는 어 내일 오전에 리뷰하시죠", "{canon} 코드는 내일 오전에 리뷰하시죠."),
    ("{spoken}에서 바로 테스트해 봤는데 문제없어요", "{canon}에서 바로 테스트해 봤는데 문제없어요."),
    ("어 이번 스프린트에 {spoken} 마이그레이션 끝낼게요", "이번 스프린트에 {canon} 마이그레이션 끝낼게요."),
    ("{spoken} 링크 좀 채팅으로 공유해 주실 수 있나요", "{canon} 링크 좀 채팅으로 공유해 주실 수 있나요?"),
    ("음 {spoken} 대시보드 지표가 어제보다 올랐네요", "{canon} 대시보드 지표가 어제보다 올랐네요."),
    ("오늘 오후에 {spoken} 관련 피드백 정리해서 올릴게요", "오늘 오후에 {canon} 관련 피드백 정리해서 올릴게요."),
    ("어 {spoken} 권한 설정만 풀면 바로 배포 가능해요", "{canon} 권한 설정만 풀면 바로 배포 가능해요."),
    ("{spoken} 캐시 비우고 다시 실행해 보시겠어요", "{canon} 캐시 비우고 다시 실행해 보시겠어요?"),
    ("저기 {spoken} 템플릿 최신 버전으로 업데이트했어요", "{canon} 템플릿 최신 버전으로 업데이트했어요."),
]

# Multi-term natural Ko-En code-switching templates (2 terms in one sentence)
KOEN_MULTI_TEMPLATES = [
    ("어 {s1}에서 수정하고 {s2}로 바로 공유할게요", "{c1}에서 수정하고 {c2}로 바로 공유할게요."),
    ("음 {s1}이랑 {s2} 연동하는 부분 오늘 마무리할게요", "{c1}이랑 {c2} 연동하는 부분 오늘 마무리할게요."),
    ("{s1} 문서 보고 {s2} 설정을 다시 맞췄어요", "{c1} 문서 보고 {c2} 설정을 다시 맞췄어요."),
    ("어 {s1} 빌드 끝나면 {s2} 쪽에 알림 보내주세요", "{c1} 빌드 끝나면 {c2} 쪽에 알림 보내주세요."),
    ("{s1} 데이터를 {s2} 형식으로 내보낼 수 있나요", "{c1} 데이터를 {c2} 형식으로 내보낼 수 있나요?"),
    ("음 일단 {s1} 테스트 통과하면 {s2}에 반영하시죠", "일단 {c1} 테스트 통과하면 {c2}에 반영하시죠."),
    ("{s1} 환경에서 {s2} 속도가 훨씬 잘 나오네요", "{c1} 환경에서 {c2} 속도가 훨씬 잘 나오네요."),
    ("어 {s1} 이슈 정리해서 {s2}에 티켓 올려뒀어요", "{c1} 이슈 정리해서 {c2}에 티켓 올려뒀어요."),
]

# Self-repair + mode=structured (optional toggle) pairs
STRUCTURED_TRAIN_PAIRS = [
    (
        "어 오늘 할 일은 첫째 로그인 버그 수정하고 둘째 배포 스크립트 정리하고 셋째 회의록 공유하는 거예요",
        "- 로그인 버그 수정\n- 배포 스크립트 정리\n- 회의록 공유",
    ),
    (
        "음 준비물은 첫째 노트북 충전기 둘째 신분증 셋째 명함 챙겨오세요",
        "- 노트북 충전기\n- 신분증\n- 명함",
    ),
    (
        "어 회의 안건은 첫째 이번 주 스프린트 회고 둘째 다음 주 일정 조율 셋째 디자인 시안 검토입니다",
        "- 이번 주 스프린트 회고\n- 다음 주 일정 조율\n- 디자인 시안 검토",
    ),
    (
        "일단 확인해야 할 게 첫째 서버 메모리 사용량 둘째 데이터베이스 연결 수 셋째 에러 로그예요",
        "- 서버 메모리 사용량\n- 데이터베이스 연결 수\n- 에러 로그",
    ),
    (
        "어 내일 오전 열 시에 아니 다 지우고 내일 오후 두 시에 미팅 잡을게요",
        "내일 오후 두 시에 미팅 잡을게요.",
    ),
    (
        "음 이번 기능은 수요일까지 아니 다시 말할게요 금요일 오후까지 완료하겠습니다",
        "금요일 오후까지 완료하겠습니다.",
    ),
    (
        "어 장점은 첫째 속도가 빠르고 둘째 메모리를 적게 쓰고 셋째 오프라인에서도 된다는 점이에요",
        "- 속도가 빠름\n- 메모리를 적게 씀\n- 오프라인에서도 동작",
    ),
    (
        "일단 순서는 첫째 데이터 백업 둘째 마이그레이션 실행 셋째 서비스 재시작입니다",
        "1. 데이터 백업\n2. 마이그레이션 실행\n3. 서비스 재시작",
    ),
]

STRUCTURED_EVAL_PAIRS = [
    (
        "어 오늘 체크할 항목은 첫째 API 응답 시간 둘째 캐시 적중률 셋째 오류율이에요",
        "- API 응답 시간\n- 캐시 적중률\n- 오류율",
    ),
    (
        "음 화요일 오전에 아니 다 취소하고 목요일 오후 세 시에 만나죠",
        "목요일 오후 세 시에 만나죠.",
    ),
]


def discover_korean_voices() -> list[str]:
    out = subprocess.check_output(["say", "-v", "?"], text=True)
    voices = []
    for line in out.splitlines():
        if "ko_KR" in line:
            name = line.split("ko_KR")[0].strip()
            if name and name not in voices:
                voices.append(name)
    if not voices:
        raise RuntimeError("No ko_KR macOS voices found")
    # Put Yuna first if available
    if "Yuna" in voices:
        voices.remove("Yuna")
        voices.insert(0, "Yuna")
    return voices


def synthesize_tts(text: str, wav_path: Path, voice: str, rate: int | None = None) -> None:
    if wav_path.exists():
        return
    aiff = wav_path.with_suffix(".aiff")
    cmd = ["say", "-v", voice]
    if rate is not None:
        cmd.extend(["-r", str(rate)])
    cmd.extend(["-o", str(aiff), text])
    subprocess.run(cmd, check=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(wav_path)],
        check=True,
    )
    aiff.unlink(missing_ok=True)


def apply_eval_noise_and_speed(src_wav: Path, dst_wav: Path, speed: float, snr_db: float, muffle: bool, rng: random.Random) -> None:
    if dst_wav.exists():
        return
    audio, sr = sf.read(str(src_wav), dtype="float32")
    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    if abs(speed - 1.0) > 1e-3:
        n_out = max(160, int(len(audio) / speed))
        audio = np.interp(np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio).astype(np.float32)
    if muffle:
        kernel = np.array([0.2, 0.3, 0.3, 0.2], dtype=np.float32)
        audio = np.convolve(audio, kernel, mode="same").astype(np.float32)
    # Pink-like ambient room noise
    np_rng = np.random.default_rng(rng.randint(0, 2**31 - 1))
    white = np_rng.standard_normal(len(audio)).astype(np.float32)
    pink = np.convolve(white, np.array([0.5, 0.3, 0.15, 0.05], dtype=np.float32), mode="same")
    sig_rms = float(np.sqrt(np.mean(audio ** 2) + 1e-9))
    noise_rms = float(np.sqrt(np.mean(pink ** 2) + 1e-9))
    target_noise = sig_rms / (10.0 ** (snr_db / 20.0))
    noisy = np.clip(audio + pink * (target_noise / noise_rms), -0.98, 0.98).astype(np.float32)
    sf.write(str(dst_wav), noisy, 16000)


def save_wav_16k(arr: np.ndarray, sr: int, path: Path) -> float:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != 16000:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
    sf.write(str(path), arr, 16000)
    return round(len(arr) / 16000.0, 2)


def collect_disfluency_english(n_train: int, n_eval: int) -> tuple[list[dict], list[dict]]:
    print(f"[1/4] Streaming amaai-lab/DisfluencySpeech (target train={n_train}, eval={n_eval})...")
    ds = load_dataset("amaai-lab/DisfluencySpeech", split="train", streaming=True)
    total_need = n_train + n_eval
    need_clean = max(10, int(total_need * 0.15))
    need_disf = total_need - need_clean
    disf, clean = [], []

    for idx, ex in enumerate(ds):
        raw_a = (ex.get("transcript_a") or "").strip()
        clean_c = (ex.get("transcript_c") or "").strip()
        if not raw_a or not clean_c or len(clean_c) < 6:
            continue
        arr = ex["audio"]["array"]
        sr = int(ex["audio"]["sampling_rate"])
        dur = len(arr) / sr
        if dur < 1.0 or dur > 14.0:
            continue

        is_clean = raw_a.lower() == clean_c.lower()
        if is_clean and len(clean) >= need_clean:
            continue
        if (not is_clean) and len(disf) >= need_disf:
            continue

        wav = AUDIO_DIR / f"en_disf_{idx:06d}.wav"
        if not wav.exists():
            dur = save_wav_16k(arr, sr, wav)

        item = {
            "id": wav.stem,
            "source": "disfluency_en",
            "language": "English",
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean"),
            "audio_path": str(wav),
            "raw_text": raw_a,
            "clean_text": clean_c,
            "rejected_text": raw_a if not is_clean else "",
            "is_clean_control": is_clean,
            "duration_s": round(dur, 2),
        }
        (clean if is_clean else disf).append(item)
        if len(disf) >= need_disf and len(clean) >= need_clean:
            break

    n_eval_clean = max(2, int(n_eval * 0.2))
    n_eval_disf = n_eval - n_eval_clean
    eval_items = disf[:n_eval_disf] + clean[:n_eval_clean]
    train_items = disf[n_eval_disf:] + clean[n_eval_clean:]
    print(f"      -> English Disfluency: train={len(train_items)}, eval={len(eval_items)}")
    return train_items, eval_items


def collect_ksponspeech(n_train: int, n_eval: int) -> tuple[list[dict], list[dict]]:
    print(f"[2/4] Streaming DragonLine/ksponspeech (target train={n_train}, eval={n_eval})...")
    ds = load_dataset("DragonLine/ksponspeech", split="train", streaming=True)
    total_need = n_train + n_eval
    need_clean = max(10, int(total_need * 0.2))
    need_disf = total_need - need_clean
    disf, clean = [], []

    for idx, ex in enumerate(ds):
        raw_field = ex.get("transcripts") or ex.get("text") or ""
        raw_spoken = parse_kspon_orthographic(raw_field)
        if len(raw_spoken) < 6 or len(raw_spoken) > 120:
            continue
        cleaned = clean_kspon_transcript(raw_spoken)
        if len(cleaned) < 4:
            continue

        arr = ex["audio"]["array"]
        sr = int(ex["audio"]["sampling_rate"])
        dur = len(arr) / sr
        if dur < 1.2 or dur > 12.0:
            continue

        is_disf = raw_spoken.rstrip(".?!") != cleaned.rstrip(".?!")
        if is_disf and len(disf) >= need_disf:
            continue
        if (not is_disf) and len(clean) >= need_clean:
            continue

        wav = AUDIO_DIR / f"ko_kspon_{idx:06d}.wav"
        if not wav.exists():
            dur = save_wav_16k(arr, sr, wav)

        item = {
            "id": wav.stem,
            "source": "ksponspeech_ko",
            "language": "Korean",
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean"),
            "audio_path": str(wav),
            "raw_text": raw_spoken,
            "clean_text": cleaned,
            "rejected_text": raw_spoken if is_disf else "",
            "is_clean_control": not is_disf,
            "duration_s": round(dur, 2),
        }
        (disf if is_disf else clean).append(item)
        if len(disf) >= need_disf and len(clean) >= need_clean:
            break

    n_eval_clean = max(2, int(n_eval * 0.2))
    n_eval_disf = n_eval - n_eval_clean
    eval_items = disf[:n_eval_disf] + clean[:n_eval_clean]
    train_items = disf[n_eval_disf:] + clean[n_eval_clean:]
    print(f"      -> Korean KsponSpeech: train={len(train_items)}, eval={len(eval_items)}")
    return train_items, eval_items


def collect_zeroth_korean(n_train: int, n_eval: int) -> tuple[list[dict], list[dict]]:
    print(f"[3/4] Streaming kresnik/zeroth_korean (clean anchor train={n_train}, eval={n_eval})...")
    ds = load_dataset("kresnik/zeroth_korean", split="train", streaming=True)
    items = []
    total_need = n_train + n_eval

    for idx, ex in enumerate(ds):
        txt = (ex.get("text") or "").strip()
        if len(txt) < 8 or len(txt) > 110:
            continue
        arr = ex["audio"]["array"]
        sr = int(ex["audio"]["sampling_rate"])
        dur = len(arr) / sr
        if dur < 1.2 or dur > 12.0:
            continue

        wav = AUDIO_DIR / f"ko_zeroth_{idx:06d}.wav"
        if not wav.exists():
            dur = save_wav_16k(arr, sr, wav)

        clean_t = apply_korean_smart_punctuation(txt)
        items.append({
            "id": wav.stem,
            "source": "zeroth_ko_anchor",
            "language": "Korean",
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean"),
            "audio_path": str(wav),
            "raw_text": txt,
            "clean_text": clean_t,
            "rejected_text": "",
            "is_clean_control": True,
            "duration_s": round(dur, 2),
        })
        if len(items) >= total_need:
            break

    eval_items = items[:n_eval]
    train_items = items[n_eval:]
    print(f"      -> Korean Zeroth Anchor: train={len(train_items)}, eval={len(eval_items)}")
    return train_items, eval_items


def build_koen_and_structured(n_train: int, rng: random.Random, include_structured: bool = True) -> tuple[list[dict], list[dict]]:
    voices = discover_korean_voices()
    print(f"[4/4] Synthesizing multi-voice Ko-En + bidirectional vocab= + multi-term samples (voices={voices[:5]}...)...")

    train_items = []
    all_train_en = [c for _, c in KOEN_TRAIN_TERMS]
    all_train_ko = [s for s, _ in KOEN_TRAIN_TERMS]

    # 1) Single-term contrastive bidirectional vocab= pairs (same WAV -> EN vocab & KO vocab!)
    combos = []
    for spoken, canon in KOEN_TRAIN_TERMS:
        for raw_tpl, clean_tpl in KOEN_TEMPLATES:
            combos.append((spoken, canon, raw_tpl, clean_tpl))
    rng.shuffle(combos)

    n_single = max(1, int(n_train * 0.65))
    n_multi = max(1, int(n_train * 0.35))

    for i, (spoken, canon, raw_tpl, clean_tpl) in enumerate(combos[:n_single]):
        voice = voices[i % len(voices)]
        raw_t = raw_tpl.format(spoken=spoken)
        clean_en = clean_tpl.format(canon=canon)
        clean_ko = clean_tpl.format(canon=spoken)
        wav = AUDIO_DIR / f"koen_v2_single_{i:04d}.wav"
        synthesize_tts(raw_t, wav, voice)

        # (a) English-script vocab= (85% with target + distractors, 15% empty vocab for natural default Ko-En)
        if rng.random() < 0.85:
            dist_en = rng.sample([c for c in all_train_en if c != canon], k=rng.randint(2, 4))
            vocab_en = [canon] + dist_en
            rng.shuffle(vocab_en)
        else:
            vocab_en = []

        train_items.append({
            "id": f"{wav.stem}_en",
            "source": "koen_vocab_en_train",
            "language": "Korean",
            "mode": "clean",
            "vocab": vocab_en,
            "system_prompt": format_system_prompt("clean", vocab_en),
            "audio_path": str(wav),
            "raw_text": raw_t,
            "clean_text": clean_en,
            "rejected_text": raw_t,
            "is_clean_control": False,
        })

        # (b) Contrastive Korean-script vocab= on the EXACT SAME audio (teaches respecting user's dictionary script!)
        dist_ko = rng.sample([s for s in all_train_ko if s != spoken], k=rng.randint(2, 4))
        vocab_ko = [spoken] + dist_ko
        rng.shuffle(vocab_ko)
        train_items.append({
            "id": f"{wav.stem}_ko",
            "source": "koen_vocab_ko_train",
            "language": "Korean",
            "mode": "clean",
            "vocab": vocab_ko,
            "system_prompt": format_system_prompt("clean", vocab_ko),
            "audio_path": str(wav),
            "raw_text": raw_t,
            "clean_text": clean_ko,
            "rejected_text": raw_t,
            "is_clean_control": False,
        })

    # 2) Multi-term natural Ko-En code-switching (2 terms per sentence, mixed EN/KO script-following)
    for i in range(n_multi):
        (s1, c1), (s2, c2) = rng.sample(KOEN_TRAIN_TERMS, k=2)
        raw_tpl, clean_tpl = KOEN_MULTI_TEMPLATES[i % len(KOEN_MULTI_TEMPLATES)]
        voice = voices[(i + 1) % len(voices)]
        raw_t = raw_tpl.format(s1=s1, s2=s2)
        wav = AUDIO_DIR / f"koen_v2_multi_{i:04d}.wav"
        synthesize_tts(raw_t, wav, voice)

        # Alternate: 65% both EN, 20% mixed (one EN + one KO per vocab), 15% empty vocab (default EN)
        r = rng.random()
        if r < 0.65:
            dist = rng.sample([c for c in all_train_en if c not in (c1, c2)], k=rng.randint(1, 3))
            vocab = [c1, c2] + dist
            rng.shuffle(vocab)
            clean_t = clean_tpl.format(c1=c1, c2=c2)
        elif r < 0.85:
            # Mixed-script vocab: respect whichever script the user put in their dictionary!
            dist = rng.sample([c for c in all_train_en if c not in (c1, c2)], k=2)
            vocab = [c1, s2] + dist
            rng.shuffle(vocab)
            clean_t = clean_tpl.format(c1=c1, c2=s2)
        else:
            vocab = []
            clean_t = clean_tpl.format(c1=c1, c2=c2)

        train_items.append({
            "id": wav.stem,
            "source": "koen_multi_train",
            "language": "Korean",
            "mode": "clean",
            "vocab": vocab,
            "system_prompt": format_system_prompt("clean", vocab),
            "audio_path": str(wav),
            "raw_text": raw_t,
            "clean_text": clean_t,
            "rejected_text": raw_t,
            "is_clean_control": False,
        })

    # 3) Structured mode training pairs (only if enabled; disabled in v0.3+ to focus 0.6B capacity on clean dictation)
    if include_structured:
        for i, (raw_t, clean_t) in enumerate(STRUCTURED_TRAIN_PAIRS):
            for v_idx in range(min(2, len(voices))):
                voice = voices[(i + v_idx) % len(voices)]
                wav = AUDIO_DIR / f"ko_struct_train_{i:03d}_v{v_idx}.wav"
                synthesize_tts(raw_t, wav, voice)
                train_items.append({
                    "id": wav.stem,
                    "source": "ko_structured",
                    "language": "Korean",
                    "mode": "structured",
                    "vocab": [],
                    "system_prompt": format_system_prompt("structured"),
                    "audio_path": str(wav),
                    "raw_text": raw_t,
                    "clean_text": clean_t,
                    "rejected_text": raw_t,
                    "is_clean_control": False,
                })

    # 4) Held-out UNSEEN bidirectional vocab eval items (Term Set B) + multi-term eval
    eval_items = []
    unseen_en = [c for _, c in KOEN_UNSEEN_EVAL_TERMS]
    unseen_ko = [s for s, _ in KOEN_UNSEEN_EVAL_TERMS]
    for i, (spoken, canon) in enumerate(KOEN_UNSEEN_EVAL_TERMS):
        raw_tpl, clean_tpl = KOEN_TEMPLATES[i % len(KOEN_TEMPLATES)]
        raw_t = raw_tpl.format(spoken=spoken)
        clean_en = clean_tpl.format(canon=canon)
        clean_ko = clean_tpl.format(canon=spoken)
        voice = voices[0]  # Yuna
        wav = AUDIO_DIR / f"koen_eval_unseen_v2_{i:03d}.wav"
        synthesize_tts(raw_t, wav, voice)

        dist_en = [c for c in unseen_en if c != canon][:3]
        vocab_en = sorted([canon] + dist_en)
        eval_items.append({
            "id": f"{wav.stem}_en",
            "source": "koen_unseen_vocab_en",
            "language": "Korean",
            "mode": "clean",
            "vocab": vocab_en,
            "target_vocab": canon,
            "system_prompt": format_system_prompt("clean", vocab_en),
            "audio_path": str(wav),
            "raw_text": raw_t,
            "clean_text": clean_en,
            "rejected_text": raw_t,
            "is_clean_control": False,
        })

        dist_ko = [s for s in unseen_ko if s != spoken][:3]
        vocab_ko = sorted([spoken] + dist_ko)
        eval_items.append({
            "id": f"{wav.stem}_ko",
            "source": "koen_unseen_vocab_ko",
            "language": "Korean",
            "mode": "clean",
            "vocab": vocab_ko,
            "target_vocab": spoken,
            "system_prompt": format_system_prompt("clean", vocab_ko),
            "audio_path": str(wav),
            "raw_text": raw_t,
            "clean_text": clean_ko,
            "rejected_text": raw_t,
            "is_clean_control": False,
        })

    # Multi-term unseen Ko-En eval (5 pairs of strictly unseen terms)
    for i in range(5):
        (s1, c1) = KOEN_UNSEEN_EVAL_TERMS[i * 2]
        (s2, c2) = KOEN_UNSEEN_EVAL_TERMS[i * 2 + 1]
        raw_tpl, clean_tpl = KOEN_MULTI_TEMPLATES[i % len(KOEN_MULTI_TEMPLATES)]
        raw_t = raw_tpl.format(s1=s1, s2=s2)
        clean_t = clean_tpl.format(c1=c1, c2=c2)
        wav = AUDIO_DIR / f"koen_eval_multi_v2_{i:03d}.wav"
        synthesize_tts(raw_t, wav, voices[0])
        vocab = sorted([c1, c2] + [c for c in unseen_en if c not in (c1, c2)][:2])
        eval_items.append({
            "id": wav.stem,
            "source": "koen_unseen_multi",
            "language": "Korean",
            "mode": "clean",
            "vocab": vocab,
            "target_vocab": c1,
            "system_prompt": format_system_prompt("clean", vocab),
            "audio_path": str(wav),
            "raw_text": raw_t,
            "clean_text": clean_t,
            "rejected_text": raw_t,
            "is_clean_control": False,
        })

    if include_structured:
        for i, (raw_t, clean_t) in enumerate(STRUCTURED_EVAL_PAIRS):
            wav = AUDIO_DIR / f"ko_struct_eval_{i:03d}.wav"
            synthesize_tts(raw_t, wav, voices[0])
            eval_items.append({
                "id": wav.stem,
                "source": "ko_structured_eval",
                "language": "Korean",
                "mode": "structured",
                "vocab": [],
                "system_prompt": format_system_prompt("structured"),
                "audio_path": str(wav),
                "raw_text": raw_t,
                "clean_text": clean_t,
                "rejected_text": raw_t,
                "is_clean_control": False,
            })

    print(f"      -> Ko-En + Bidirectional Vocab + Multi-Term (structured={include_structured}): train={len(train_items)}, eval={len(eval_items)}")
    return train_items, eval_items


# ---------------------------------------------------------------------------
# Korean ITN (Numbers/Date/Time/Units/Versions) + Fast Liaison & Self-Repair
# ---------------------------------------------------------------------------
ITN_TRAIN_PAIRS = [
    ("어 내일 오후 세시 반에 미팅 잡을게요", "내일 오후 3시 30분에 미팅 잡을게요."),
    ("오전 아홉시 십오분까지 회의실로 모여주세요", "오전 9시 15분까지 회의실로 모여주세요."),
    ("저녁 여덟시 사십분에 출발하면 딱 맞아요", "저녁 8시 40분에 출발하면 딱 맞아요."),
    ("음 십이월 칠일 오후 두시에 배포할 예정입니다", "12월 7일 오후 2시에 배포할 예정입니다."),
    ("이천이십육년 일월 십오일까지 마감이에요", "2026년 1월 15일까지 마감이에요."),
    ("삼월 이십이일 오전 열한시에 병원 예약했어요", "3월 22일 오전 11시에 병원 예약했어요."),
    ("어 응답 속도가 삼십오 퍼센트 빨라졌어요", "응답 속도가 35% 빨라졌어요."),
    ("정확도가 구십이 점 오 퍼센트까지 올라갔네요", "정확도가 92.5%까지 올라갔네요."),
    ("배터리가 십팔 퍼센트밖에 안 남았어요", "배터리가 18%밖에 안 남았어요."),
    ("할인율 이십 퍼센트 적용하면 얼마인가요", "할인율 20% 적용하면 얼마인가요?"),
    ("모델 크기가 구백육십 메가바이트 정도 됩니다", "모델 크기가 960MB 정도 됩니다."),
    ("메모리는 십육 기가바이트 이상 권장해요", "메모리는 16GB 이상 권장해요."),
    ("평균 지연 시간이 이백 밀리초 이하로 떨어졌어요", "평균 지연 시간이 200ms 이하로 떨어졌어요."),
    ("샘플레이트는 만 육천 헤르츠로 고정했습니다", "샘플레이트는 16,000Hz로 고정했습니다."),
    ("어 버전 영점삼으로 올려서 태그 달아주세요", "버전 0.3으로 올려서 태그 달아주세요."),
    ("이번 릴리즈는 이점일점영 버전입니다", "이번 릴리즈는 2.1.0 버전입니다."),
    ("로컬 서버는 포트 팔공팔공에서 열었어요", "로컬 서버는 포트 8080에서 열었어요."),
    ("개발 서버 포트 삼천번으로 접속해 보세요", "개발 서버 포트 3000번으로 접속해 보세요."),
    ("커피 값이 사천오백 원 나왔어요", "커피 값이 4,500원 나왔어요."),
    ("이번 달 구독료는 만 구천구백 원입니다", "이번 달 구독료는 19,900원입니다."),
    ("예산은 오십만 원 이내로 맞춰주세요", "예산은 50만 원 이내로 맞춰주세요."),
    ("어 전체 열두 개 중에 세 개만 남았어요", "전체 12개 중에 3개만 남았어요."),
    ("테스트 이십오 개 전부 통과했습니다", "테스트 25개 전부 통과했습니다."),
    ("삼 분의 이 이상 찬성하면 바로 진행하죠", "2/3 이상 찬성하면 바로 진행하죠."),
    ("파일 크기가 일점오 기가바이트 넘으면 분할하세요", "파일 크기가 1.5GB 넘으면 분할하세요."),
    ("오전 열시에서 열한시 반 사이는 비어 있어요", "오전 10시에서 11시 30분 사이는 비어 있어요."),
    ("어 칠월 사일부터 구일까지 휴가 예정입니다", "7월 4일부터 9일까지 휴가 예정입니다."),
    ("에러율이 영점오 퍼센트 미만으로 유지되고 있어요", "에러율이 0.5% 미만으로 유지되고 있어요."),
    ("초당 백이십 프레임으로 부드럽게 움직여요", "초당 120프레임으로 부드럽게 움직여요."),
    ("최대 오 분 동안 미사용 시 자동 종료됩니다", "최대 5분 동안 미사용 시 자동 종료됩니다."),
    ("육십사 비트 환경에서만 지원됩니다", "64비트 환경에서만 지원됩니다."),
    ("삼십 초 만에 설치가 끝납니다", "30초 만에 설치가 끝납니다."),
    ("오후 다섯시 정각에 데모 시작할게요", "오후 5시 정각에 데모 시작할게요."),
    ("이천이십오년 사분기 실적 리포트 공유합니다", "2025년 4분기 실적 리포트 공유합니다."),
    ("만 이천 원짜리 점심 메뉴로 시켰어요", "12,000원짜리 점심 메뉴로 시켰어요."),
    ("팔십 점 이상 받아야 통과입니다", "80점 이상 받아야 통과입니다."),
]

ITN_EVAL_PAIRS = [
    ("어 내일 오후 네시 반에 통화 가능하신가요", "내일 오후 4시 30분에 통화 가능하신가요?"),
    ("시월 구일 오전 아홉시 삼십분에 시작합니다", "10월 9일 오전 9시 30분에 시작합니다."),
    ("속도가 사십이 퍼센트 정도 개선됐어요", "속도가 42% 정도 개선됐어요."),
    ("용량은 오백십이 메가바이트로 줄었습니다", "용량은 512MB로 줄었습니다."),
    ("지연 시간이 백오십 밀리초밖에 안 걸려요", "지연 시간이 150ms밖에 안 걸려요."),
    ("버전 일점사점으로 업데이트 완료했어요", "버전 1.4.0으로 업데이트 완료했어요."),
    ("포트 오천사백삼십이 번으로 DB 연결해 주세요", "포트 5432번으로 DB 연결해 주세요."),
    ("총 금액은 삼만 이천오백 원입니다", "총 금액은 32,500원입니다."),
    ("이천이십칠년 이월 말까지 완료 목표예요", "2027년 2월 말까지 완료 목표예요."),
    ("열여덟 개 항목 중에 열다섯 개 끝냈어요", "18개 항목 중에 15개 끝냈어요."),
    ("정확도가 구십팔 점 칠 퍼센트 나왔습니다", "정확도가 98.7% 나왔습니다."),
    ("메모리 삼십이 기가바이트 모델로 주문했어요", "메모리 32GB 모델로 주문했어요."),
]

LIAISON_REPAIR_TRAIN_PAIRS = [
    # Korean liaison / commonly slurred phrases
    ("어학연수 갔다 온 친구가 추천해 줬어요", "어학연수 갔다 온 친구가 추천해 줬어요."),
    ("앱별로 단어장이 따로 관리되니까 훨씬 편하네요", "앱별로 단어장이 따로 관리되니까 훨씬 편하네요."),
    ("어제 올려준 문서 쭉 읽어봤는데 꽤 괜찮더라고요", "어제 올려준 문서 쭉 읽어봤는데 꽤 괜찮더라고요."),
    ("솔직히 이 일정대로는 좀 못하겠어요", "솔직히 이 일정대로는 좀 못하겠어요."),
    ("확인해봤는데 생각보다 금방 고칠 수 있을 것 같아요", "확인해봤는데 생각보다 금방 고칠 수 있을 것 같아요."),
    ("그렇긴 한데 일단 먼저 테스트해보고 결정하죠", "그렇긴 한데 일단 먼저 테스트해보고 결정하죠."),
    ("값어치가 충분히 있으니까 투자할 만해요", "값어치가 충분히 있으니까 투자할 만해요."),
    ("음 주눅 들지 말고 그냥 평소대로 발표해 봐", "주눅 들지 말고 그냥 평소대로 발표해 봐."),
    ("발음이 좀 뭉개져도 문맥으로 알아듣는 게 핵심이에요", "발음이 좀 뭉개져도 문맥으로 알아듣는 게 핵심이에요."),
    ("말을 빨리해도 끊김 없이 바로바로 입력되네요", "말을 빨리해도 끊김 없이 바로바로 입력되네요."),
    ("할 수 있을지 없을지 일단 돌려보고 판단할게요", "할 수 있을지 없을지 일단 돌려보고 판단할게요."),
    ("괜찮으시면 오늘 퇴근 전에 잠깐 얘기 나눌까요", "괜찮으시면 오늘 퇴근 전에 잠깐 얘기 나눌까요?"),
    ("어 근데 그거 원래 그렇게 동작하는 게 맞나요", "근데 그거 원래 그렇게 동작하는 게 맞나요?"),
    ("아까 말씀하신 부분은 이미 반영해 뒀습니다", "아까 말씀하신 부분은 이미 반영해 뒀습니다."),
    # mode=clean natural self-repairs
    ("어 두 시 아니 세 시에 회의 잡을게요", "세 시에 회의 잡을게요."),
    ("음 슬랙으로 말고 메일로 보내주세요", "메일로 보내주세요."),
    ("화요일까지 아니 금요일까지 마무리하겠습니다", "금요일까지 마무리하겠습니다."),
    ("어 다섯 개 말고 열 개로 늘려주세요", "10개로 늘려주세요."),
    ("그거 왼쪽이 아니라 오른쪽 버튼 눌러야 돼요", "그거 오른쪽 버튼 눌러야 돼요."),
    ("음 민수 님 말고 지은 님한테 공유해 주세요", "지은 님한테 공유해 주세요."),
    ("어 내일 오전 아니 오후 두 시로 옮길게요", "내일 오후 2시로 옮길게요."),
    ("일단 보류 아니 바로 배포 진행하시죠", "바로 배포 진행하시죠."),
    ("삼만 원 아니 사만 원으로 수정해 주세요", "40,000원으로 수정해 주세요."),
    ("어 파이썬 말고 러스트로 다시 작성했어요", "러스트로 다시 작성했어요."),
]

LIAISON_REPAIR_EVAL_PAIRS = [
    ("어학연수 다녀온 뒤에 영어가 훨씬 자연스러워졌어요", "어학연수 다녀온 뒤에 영어가 훨씬 자연스러워졌어요."),
    ("앱별로 설정을 나눠두니까 안 헷갈리고 좋네요", "앱별로 설정을 나눠두니까 안 헷갈리고 좋네요."),
    ("다 읽어봤는데 큰 문제 없이 바로 진행해도 될 것 같아요", "다 읽어봤는데 큰 문제 없이 바로 진행해도 될 것 같아요."),
    ("확인해봤는데 오늘 안에 충분히 끝낼 수 있을 것 같아요", "확인해봤는데 오늘 안에 충분히 끝낼 수 있을 것 같아요."),
    ("어 세 시 아니 네 시에 회의 시작할게요", "4시에 회의 시작할게요."),
    ("음 카톡으로 말고 이메일로 전달해 주세요", "이메일로 전달해 주세요."),
    ("수요일까지 아니 목요일 오후까지 제출하겠습니다", "목요일 오후까지 제출하겠습니다."),
    ("어 두 개 말고 다섯 개로 주문해 주세요", "5개로 주문해 주세요."),
]


def build_itn_and_liaison(n_itn: int, n_liaison: int, rng: random.Random, koen_eval_ref: list[dict]) -> tuple[list[dict], list[dict]]:
    if n_itn <= 0 and n_liaison <= 0:
        return [], []
    voices = discover_korean_voices()
    print(f"[5/5] Synthesizing Korean ITN (numbers/units, target={n_itn}) + fast liaison/self-repair (target={n_liaison})...")

    train_items: list[dict] = []
    eval_items: list[dict] = []

    # 1) ITN train across multiple voices & varied speech rates (165 ~ 235 WPM)
    rates = [170, 195, 220, 235]
    idx = 0
    while len(train_items) < n_itn:
        raw_t, clean_t = ITN_TRAIN_PAIRS[idx % len(ITN_TRAIN_PAIRS)]
        voice = voices[idx % len(voices)]
        rate = rates[(idx // len(ITN_TRAIN_PAIRS)) % len(rates)]
        wav = AUDIO_DIR / f"ko_itn_train_{idx:04d}.wav"
        synthesize_tts(raw_t, wav, voice, rate=rate)
        train_items.append({
            "id": wav.stem,
            "source": "ko_itn_train",
            "language": "Korean",
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean"),
            "audio_path": str(wav),
            "raw_text": raw_t,
            "clean_text": clean_t,
            "rejected_text": raw_t,
            "is_clean_control": False,
        })
        idx += 1

    # 2) Fast liaison & mode=clean self-repair train (200 ~ 245 WPM)
    fast_rates = [205, 225, 240]
    l_idx = 0
    l_added = 0
    while l_added < n_liaison:
        raw_t, clean_t = LIAISON_REPAIR_TRAIN_PAIRS[l_idx % len(LIAISON_REPAIR_TRAIN_PAIRS)]
        voice = voices[(l_idx + 2) % len(voices)]
        rate = fast_rates[(l_idx // len(LIAISON_REPAIR_TRAIN_PAIRS)) % len(fast_rates)]
        wav = AUDIO_DIR / f"ko_liaison_train_{l_idx:04d}.wav"
        synthesize_tts(raw_t, wav, voice, rate=rate)
        train_items.append({
            "id": wav.stem,
            "source": "ko_liaison_repair_train",
            "language": "Korean",
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean"),
            "audio_path": str(wav),
            "raw_text": raw_t,
            "clean_text": clean_t,
            "rejected_text": raw_t,
            "is_clean_control": False,
        })
        l_idx += 1
        l_added += 1

    # 3) Held-out ITN eval
    for i, (raw_t, clean_t) in enumerate(ITN_EVAL_PAIRS):
        wav = AUDIO_DIR / f"ko_itn_eval_{i:03d}.wav"
        synthesize_tts(raw_t, wav, voices[0], rate=200)
        eval_items.append({
            "id": wav.stem,
            "source": "ko_itn_eval",
            "language": "Korean",
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean"),
            "audio_path": str(wav),
            "raw_text": raw_t,
            "clean_text": clean_t,
            "rejected_text": raw_t,
            "is_clean_control": False,
        })

    # 4) Held-out fast liaison & self-repair eval
    for i, (raw_t, clean_t) in enumerate(LIAISON_REPAIR_EVAL_PAIRS):
        wav = AUDIO_DIR / f"ko_liaison_eval_{i:03d}.wav"
        synthesize_tts(raw_t, wav, voices[0], rate=225)
        eval_items.append({
            "id": wav.stem,
            "source": "ko_liaison_repair_eval",
            "language": "Korean",
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean"),
            "audio_path": str(wav),
            "raw_text": raw_t,
            "clean_text": clean_t,
            "rejected_text": raw_t,
            "is_clean_control": False,
        })

    # 5) Held-out Noisy + Fast + Muffled robustness eval (4 Ko-En + 4 ITN)
    noisy_candidates = [x for x in koen_eval_ref if x["source"] == "koen_unseen_vocab_en"][:4] + eval_items[:4]
    for i, src_item in enumerate(noisy_candidates):
        dst_wav = AUDIO_DIR / f"ko_noisy_fast_eval_{i:03d}.wav"
        apply_eval_noise_and_speed(Path(src_item["audio_path"]), dst_wav, speed=1.15, snr_db=16.0, muffle=True, rng=rng)
        noisy_copy = dict(src_item)
        noisy_copy["id"] = dst_wav.stem
        noisy_copy["source"] = "ko_noisy_fast_eval"
        noisy_copy["audio_path"] = str(dst_wav)
        eval_items.append(noisy_copy)

    print(f"      -> ITN + Liaison/Repair + NoisyFast: train={len(train_items)}, eval={len(eval_items)}")
    return train_items, eval_items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="v0.1", choices=list(SCALE_PRESETS.keys()))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = SCALE_PRESETS[args.scale]
    rng = random.Random(args.seed)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    en_tr, en_ev = collect_disfluency_english(cfg["en"], cfg["eval_each"])
    ks_tr, ks_ev = collect_ksponspeech(cfg["kspon"], cfg["eval_each"])
    zr_tr, zr_ev = collect_zeroth_korean(cfg["zeroth"], max(10, cfg["eval_each"] // 2))
    ke_tr, ke_ev = build_koen_and_structured(cfg["koen"], rng, include_structured=cfg.get("structured", True))
    itn_tr, itn_ev = build_itn_and_liaison(cfg.get("itn", 0), cfg.get("liaison", 0), rng, ke_ev)

    # Attach random distractor vocab= to 50% of Zeroth, 40% of KsponSpeech, 30% of English, and 35% of ITN/Liaison
    # so the majority of vocab= examples are NEGATIVE controls (prevents forcing vocab hallucination!).
    all_train_distractors = [c for _, c in KOEN_TRAIN_TERMS] + [s for s, _ in KOEN_TRAIN_TERMS]
    for pool, prob in [(zr_tr, 0.50), (ks_tr, 0.40), (en_tr, 0.30), (itn_tr, 0.35)]:
        for item in pool:
            if rng.random() < prob:
                dist = rng.sample(all_train_distractors, k=rng.randint(2, 5))
                item["vocab"] = dist
                item["system_prompt"] = format_system_prompt("clean", dist)

    # Also attach distractor vocab= to half of Zeroth eval items to measure anti-hallucination!
    eval_distractors = ["React Query", "Supabase", "Idiolect", "FastAPI", "Kubernetes"]
    for item in zr_ev[: len(zr_ev) // 2]:
        item["vocab"] = eval_distractors
        item["system_prompt"] = format_system_prompt("clean", eval_distractors)

    train_all = en_tr + ks_tr + zr_tr + ke_tr + itn_tr
    rng.shuffle(train_all)
    eval_all = en_ev + ks_ev + zr_ev + ke_ev + itn_ev

    manifest = {
        "scale": args.scale,
        "counts": {
            "train": len(train_all),
            "eval": len(eval_all),
            "by_source_train": {
                s: sum(1 for x in train_all if x["source"] == s)
                for s in sorted({x["source"] for x in train_all})
            },
            "by_source_eval": {
                s: sum(1 for x in eval_all if x["source"] == s)
                for s in sorted({x["source"] for x in eval_all})
            },
        },
        "train": train_all,
        "eval": eval_all,
    }
    manifest_path = DATA_DIR / f"manifest_{args.scale}.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] Saved {manifest_path}")
    print(json.dumps(manifest["counts"], indent=2))
    os._exit(0)  # Clean fast exit without HF streaming thread teardown hang


if __name__ == "__main__":
    main()
