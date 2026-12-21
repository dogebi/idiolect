#!/usr/bin/env python3
"""
Build `manifest_v0.6.json` — Next-gen ~25,500-sample 4-language dataset tailored
to Idiolect's Acoustic RAG + Context + Messenger Laughter architecture.

Reuses all 14,197 audio clips from `manifest_v0.5-global.json` and adds:
  1. Real Human Speech expansion (~9,100 new train + 40 new real eval):
     - KO: KsponSpeech +2,800 (with `l/` laughter -> `style=casual` ㅋㅋ pairs!)
           + Zeroth +600 + FLEURS ko_kr 1,000 (eval +20)
     - EN: DisfluencySpeech +900 + MushanW/GLOBE (multi-accent) 1,000 (eval +20)
     - JA: Common Voice 17.0 ja +1,000 + FLEURS ja_jp +500
     - ZH: AISHELL-1 +1,000 + FLEURS cmn_hans_cn +500
  2. Architecture-aligned synthetic sets (~1,900 new train + 40 new eval):
     - Hard-Negative Phonetic RAG `vocab=` (e.g., vocab=발화, 바라 / Vite, 바이트 / 하자, 화자)
     - 2-Turn Continuity Context (`ctx=<prev sentence>`)

Usage:
  ./experiments/qwen3-asr-refine/.venv/bin/python training/idiolect-asr/build_v06.py --workers 6
"""

import argparse
import concurrent.futures
import json
import os
import random
import re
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
    clean_kspon_transcript,
    format_system_prompt,
    parse_kspon_orthographic,
)

DATA_DIR = SCRIPT_DIR / "data"
REAL_AUDIO_DIR = DATA_DIR / "audio" / "v06_real"
SYNTH_AUDIO_DIR = DATA_DIR / "audio" / "v06_synth"
V05_MANIFEST = DATA_DIR / "manifest_v0.5-global.json"
OUT_MANIFEST = DATA_DIR / "manifest_v0.6.json"


# ---------------------------------------------------------------------------
# Audio & Text Helpers
# ---------------------------------------------------------------------------
def save_hf_audio_16k(audio_dict: dict, out_wav: Path, overwrite: bool = True) -> bool:
    if not overwrite and out_wav.exists() and out_wav.stat().st_size > 1000:
        return True
    arr = np.asarray(audio_dict["array"], dtype=np.float32)
    sr = int(audio_dict["sampling_rate"])
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != 16000:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
    dur = len(arr) / 16000.0
    if dur < 0.7 or dur > 22.0:
        return False
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), arr, 16000, subtype="PCM_16")
    return True


def synthesize_one(task: tuple[str, str, int, Path]) -> str:
    text, voice, rate, out_wav = task
    if out_wav.exists() and out_wav.stat().st_size > 1000:
        return str(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    tmp_aiff = out_wav.with_suffix(".aiff")
    try:
        subprocess.run(
            ["say", "-v", voice, "-r", str(rate), "-o", str(tmp_aiff), text],
            check=True,
            timeout=15,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        # Fallback to reliable primary voice if secondary macOS TTS voice hangs
        fallback_voice = "Kyoko" if "일본어" in voice else ("Tingting" if "중국어" in voice else ("Yuna" if "한국어" in voice else "Samantha"))
        subprocess.run(
            ["say", "-v", fallback_voice, "-r", "195", "-o", str(tmp_aiff), text],
            check=True,
            timeout=20,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(tmp_aiff), str(out_wav)],
        check=True,
        timeout=15,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    tmp_aiff.unlink(missing_ok=True)
    return str(out_wav)


def clean_zh_text(text: str) -> str:
    text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text.strip())
    text = re.sub(r"\s+", " ", text).strip()
    if text and text[-1] not in "。？！.?!":
        text += "。"
    return text


def clean_ja_text(text: str) -> str:
    text = re.sub(r"(?<=[\u3040-\u30ff\u4e00-\u9fff])\s+(?=[\u3040-\u30ff\u4e00-\u9fff])", "", text.strip())
    text = re.sub(r"\s+", " ", text).strip()
    if text and text[-1] not in "。？！.?!":
        text += "。"
    return text


def clean_en_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    if text and text[-1] not in ".?!":
        text += "."
    return text


def clean_ko_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    if text and text[-1] not in ".?!":
        text += "."
    return text


# ---------------------------------------------------------------------------
# Real Human Speech Expansion (offset past v0.5 counts to avoid duplicates!)
# ---------------------------------------------------------------------------
def collect_kspon_extra(skip_n: int, take_n: int) -> list[dict]:
    print(f"[Real] Streaming DragonLine/ksponspeech shard 1..2, take={take_n} (with l/ laughter casual mode)...", flush=True)
    ds = load_dataset(
        "DragonLine/ksponspeech",
        data_files=["data/train-00001-of-00107.parquet", "data/train-00002-of-00107.parquet"],
        split="train",
        streaming=True,
    )
    items = []
    for row in ds:
        raw = (row.get("transcripts") or row.get("text") or "").strip()
        if not raw:
            continue
        has_laugh = "l/" in raw
        parsed = parse_kspon_orthographic(raw)
        clean = clean_kspon_transcript(parsed)
        if len(clean) < 4:
            continue
        wav = REAL_AUDIO_DIR / f"ko_kspon_v06_{len(items):05d}.wav"
        if not save_hf_audio_16k(row["audio"], wav):
            continue

        if has_laugh:
            # Teach BOTH casual (ㅋㅋ) and formal (no ㅋㅋ) so formal mode never leaks ㅋㅋ!
            casual_text = clean.rstrip(".?!") + " ㅋㅋ"
            items.append({
                "id": wav.stem + "_casual",
                "source": "ksponspeech_ko_laughter_casual",
                "language": "Korean",
                "mode": "clean",
                "vocab": [],
                "system_prompt": format_system_prompt("clean", style="casual"),
                "audio_path": str(wav),
                "raw_text": raw,
                "clean_text": casual_text,
                "rejected_text": raw,
                "is_clean_control": False,
            })
            items.append({
                "id": wav.stem + "_formal",
                "source": "ksponspeech_ko_laughter_formal",
                "language": "Korean",
                "mode": "clean",
                "vocab": [],
                "system_prompt": format_system_prompt("clean", style="formal"),
                "audio_path": str(wav),
                "raw_text": raw,
                "clean_text": clean,
                "rejected_text": raw,
                "is_clean_control": True,
            })
        else:
            items.append({
                "id": wav.stem,
                "source": "ksponspeech_ko_v06",
                "language": "Korean",
                "mode": "clean",
                "vocab": [],
                "system_prompt": format_system_prompt("clean"),
                "audio_path": str(wav),
                "raw_text": raw,
                "clean_text": clean,
                "rejected_text": raw,
                "is_clean_control": False,
            })

        if len(items) % 250 == 0:
            print(f"       kspon_v06: {len(items)}/{take_n}", flush=True)
        if len(items) >= take_n:
            break
    print(f"       -> ksponspeech_v06: {len(items)}", flush=True)
    return items


def collect_zeroth_extra(skip_n: int, take_n: int) -> list[dict]:
    print(f"[Real] Streaming kresnik/zeroth_korean skip={skip_n}, take={take_n}...", flush=True)
    ds = load_dataset("kresnik/zeroth_korean", split="train", streaming=True).skip(skip_n)
    items = []
    for row in ds:
        txt = clean_ko_text(row.get("text") or "")
        if len(txt) < 4:
            continue
        wav = REAL_AUDIO_DIR / f"ko_zeroth_v06_{len(items):05d}.wav"
        if not save_hf_audio_16k(row["audio"], wav):
            continue
        items.append({
            "id": wav.stem,
            "source": "zeroth_ko_v06",
            "language": "Korean",
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean"),
            "audio_path": str(wav),
            "raw_text": txt,
            "clean_text": txt,
            "rejected_text": txt,
            "is_clean_control": True,
        })
        if len(items) >= take_n:
            break
    print(f"       -> zeroth_ko_v06: {len(items)}")
    return items


def collect_fleurs_extra(lang_cfg: str, language: str, skip_n: int, take_n: int, eval_n: int, prefix: str) -> tuple[list[dict], list[dict]]:
    split_name = "validation" if skip_n > 0 else "train"
    print(f"[Real] Streaming google/fleurs ({lang_cfg}, {split_name}) take={take_n}, eval={eval_n}...", flush=True)
    cleaner = {"Korean": clean_ko_text, "English": clean_en_text, "Japanese": clean_ja_text, "Chinese": clean_zh_text}[language]
    tr_items = []
    ds_tr = load_dataset("google/fleurs", lang_cfg, split=split_name, streaming=True)
    for row in ds_tr:
        raw = (row.get("raw_transcription") or row.get("transcription") or "").strip()
        if len(raw) < 4:
            continue
        wav = REAL_AUDIO_DIR / f"{prefix}_fleurs_v06_tr_{len(tr_items):05d}.wav"
        if not save_hf_audio_16k(row["audio"], wav):
            continue
        clean = cleaner(raw)
        tr_items.append({
            "id": wav.stem,
            "source": f"{prefix}_fleurs_v06",
            "language": language,
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean"),
            "audio_path": str(wav),
            "raw_text": raw,
            "clean_text": clean,
            "rejected_text": raw,
            "is_clean_control": True,
        })
        if len(tr_items) >= take_n:
            break

    ev_items = []
    if eval_n > 0:
        ds_ev = load_dataset("google/fleurs", lang_cfg, split="test", streaming=True)
        for row in ds_ev:
            raw = (row.get("raw_transcription") or row.get("transcription") or "").strip()
            if len(raw) < 4:
                continue
            wav = REAL_AUDIO_DIR / f"{prefix}_fleurs_v06_ev_{len(ev_items):05d}.wav"
            if not save_hf_audio_16k(row["audio"], wav):
                continue
            clean = cleaner(raw)
            ev_items.append({
                "id": wav.stem,
                "source": f"{prefix}_fleurs_v06_eval",
                "language": language,
                "mode": "clean",
                "vocab": [],
                "system_prompt": format_system_prompt("clean"),
                "audio_path": str(wav),
                "raw_text": raw,
                "clean_text": clean,
                "rejected_text": raw,
                "is_clean_control": True,
            })
            if len(ev_items) >= eval_n:
                break
    print(f"       -> {prefix}_fleurs_v06: train={len(tr_items)}, eval={len(ev_items)}")
    return tr_items, ev_items


def collect_disfluency_extra(skip_n: int, take_n: int) -> list[dict]:
    print(f"[Real] Streaming amaai-lab/DisfluencySpeech skip={skip_n}, take={take_n}...", flush=True)
    ds = load_dataset("amaai-lab/DisfluencySpeech", split="train", streaming=True).skip(skip_n)
    items = []
    for row in ds:
        clean = clean_en_text(row.get("transcript_c") or "")
        raw = (row.get("transcript_a") or clean).strip()
        if len(clean) < 5:
            continue
        wav = REAL_AUDIO_DIR / f"en_disfl_v06_{len(items):05d}.wav"
        if not save_hf_audio_16k(row["audio"], wav):
            continue
        items.append({
            "id": wav.stem,
            "source": "disfluency_en_v06",
            "language": "English",
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean"),
            "audio_path": str(wav),
            "raw_text": raw,
            "clean_text": clean,
            "rejected_text": raw,
            "is_clean_control": False,
        })
        if len(items) >= take_n:
            break
    print(f"       -> disfluency_en_v06: {len(items)}")
    return items


def collect_globe_en(take_n: int, eval_n: int) -> tuple[list[dict], list[dict]]:
    print(f"[Real] Streaming MushanW/GLOBE (multi-accent EN) train={take_n}, eval={eval_n}...")
    tr_items, ev_items = [], []
    for split, target_n, bucket, tag in [("train", take_n, tr_items, "en_globe_real"), ("test", eval_n, ev_items, "en_globe_real_eval")]:
        ds = load_dataset("MushanW/GLOBE", split=split, streaming=True)
        for row in ds:
            txt = clean_en_text(row.get("transcript") or "")
            if len(txt) < 6 or len(txt) > 180:
                continue
            wav = REAL_AUDIO_DIR / f"en_globe_{split}_{len(bucket):05d}.wav"
            if not save_hf_audio_16k(row["audio"], wav):
                continue
            bucket.append({
                "id": wav.stem,
                "source": tag,
                "language": "English",
                "mode": "clean",
                "vocab": [],
                "system_prompt": format_system_prompt("clean"),
                "audio_path": str(wav),
                "raw_text": txt,
                "clean_text": txt,
                "rejected_text": txt,
                "is_clean_control": True,
            })
            if len(bucket) >= target_n:
                break
    print(f"       -> en_globe_real: train={len(tr_items)}, eval={len(ev_items)}")
    return tr_items, ev_items


def collect_cv_ja_extra(skip_n: int, take_n: int) -> list[dict]:
    print(f"[Real] Streaming fixie-ai/common_voice_17_0 (ja, validation) take={take_n}...", flush=True)
    ds = load_dataset("fixie-ai/common_voice_17_0", "ja", split="validation", streaming=True)
    items = []
    for row in ds:
        sent = (row.get("sentence") or "").strip()
        if len(sent) < 4 or len(sent) > 120:
            continue
        wav = REAL_AUDIO_DIR / f"ja_cv_v06_{len(items):05d}.wav"
        if not save_hf_audio_16k(row["audio"], wav):
            continue
        clean = clean_ja_text(sent)
        items.append({
            "id": wav.stem,
            "source": "ja_cv_v06",
            "language": "Japanese",
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean"),
            "audio_path": str(wav),
            "raw_text": sent,
            "clean_text": clean,
            "rejected_text": sent,
            "is_clean_control": True,
        })
        if len(items) >= take_n:
            break
    print(f"       -> ja_cv_v06: {len(items)}")
    return items


def collect_aishell_extra(skip_n: int, take_n: int) -> list[dict]:
    print(f"[Real] Streaming carlot/aishell1 shard 1, take={take_n}...", flush=True)
    ds = load_dataset(
        "carlot/aishell1",
        data_files=["data/train-00001-of-00035-f621cabb0b748abb.parquet"],
        split="train",
        streaming=True,
    )
    items = []
    for row in ds:
        raw = (row.get("transcription") or "").strip()
        if len(raw) < 4:
            continue
        wav = REAL_AUDIO_DIR / f"zh_aishell_v06_{len(items):05d}.wav"
        if not save_hf_audio_16k(row["audio"], wav):
            continue
        clean = clean_zh_text(raw)
        items.append({
            "id": wav.stem,
            "source": "zh_aishell_v06",
            "language": "Chinese",
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean"),
            "audio_path": str(wav),
            "raw_text": raw,
            "clean_text": clean,
            "rejected_text": raw,
            "is_clean_control": True,
        })
        if len(items) >= take_n:
            break
    print(f"       -> zh_aishell_v06: {len(items)}")
    return items


# ---------------------------------------------------------------------------
# Hard-Negative Phonetic RAG Pairs (both confusable terms passed in vocab=!)
# Format: (language, spoken_text, clean_text, target_term, hard_negative_term)
# ---------------------------------------------------------------------------
HARD_NEG_TRAIN = [
    # Korean homophones / near-homophones
    ("Korean", "방금 말한 발화를 자동으로 저장해줘.", "방금 말한 발화를 자동으로 저장해줘.", "발화", "바라"),
    ("Korean", "창밖을 바라보면서 잠깐 쉬었어.", "창밖을 바라보면서 잠깐 쉬었어.", "바라", "발화"),
    ("Korean", "이 기능에 하자가 있어서 수정해야 돼.", "이 기능에 하자가 있어서 수정해야 돼.", "하자", "화자"),
    ("Korean", "화자 적응 모델을 백그라운드에서 학습해.", "화자 적응 모델을 백그라운드에서 학습해.", "화자", "하자"),
    ("Korean", "바이트로 프론트엔드 빌드를 띄워줘.", "Vite로 프론트엔드 빌드를 띄워줘.", "Vite", "바이트"),
    ("Korean", "패킷 크기가 8바이트로 고정돼 있어.", "패킷 크기가 8바이트로 고정돼 있어.", "바이트", "Vite"),
    ("Korean", "데이터베이스 쿼리 속도를 최적화했어.", "데이터베이스 쿼리 속도를 최적화했어.", "쿼리", "코리"),
    ("Korean", "서버에 부하가 몰려서 응답이 느려졌어.", "서버에 부하가 몰려서 응답이 느려졌어.", "부하", "부화"),
    ("Korean", "카드 결제가 정상적으로 승인됐어.", "카드 결제가 정상적으로 승인됐어.", "결제", "결재"),
    ("Korean", "팀장님께 휴가 결재를 올렸어.", "팀장님께 휴가 결재를 올렸어.", "결재", "결제"),
    ("Korean", "신규 기능 개발을 이번 주에 마칠게.", "신규 기능 개발을 이번 주에 마칠게.", "개발", "개별"),
    ("Korean", "사용자별로 개별 설정을 저장해.", "사용자별로 개별 설정을 저장해.", "개별", "개발"),
    ("Korean", "연산 속도가 기존보다 2배 빨라졌어.", "연산 속도가 기존보다 2배 빨라졌어.", "연산", "연상"),
    ("Korean", "반드시 테스트를 통과해야 머지돼.", "반드시 테스트를 통과해야 머지돼.", "반드시", "반듯이"),
    ("Korean", "포스트그레스큐엘 인덱스를 새로 만들었어.", "PostgreSQL 인덱스를 새로 만들었어.", "PostgreSQL", "포스트"),
    ("Korean", "패스트에이피아이로 서버를 열었어.", "FastAPI로 서버를 열었어.", "FastAPI", "파스타"),
    ("Korean", "점심으로 크림 파스타 먹으러 가자.", "점심으로 크림 파스타 먹으러 가자.", "파스타", "FastAPI"),
    ("Korean", "클라우드플레어 워커스에 배포했어.", "Cloudflare Workers에 배포했어.", "Cloudflare", "클라우드"),
    # English homophones
    ("English", "Clear the browser cache before reloading the page.", "Clear the browser cache before reloading the page.", "cache", "cash"),
    ("English", "I only have twenty dollars in cash right now.", "I only have $20 in cash right now.", "cash", "cache"),
    ("English", "Please write a unit test for the parser.", "Please write a unit test for the parser.", "write", "right"),
    ("English", "Turn right at the next intersection.", "Turn right at the next intersection.", "right", "write"),
    ("English", "We should cite the original benchmark paper.", "We should cite the original benchmark paper.", "cite", "site"),
    ("English", "The documentation site is live on GitHub Pages.", "The documentation site is live on GitHub Pages.", "site", "cite"),
    ("English", "Assign the admin role to the new engineer.", "Assign the admin role to the new engineer.", "role", "roll"),
    ("English", "Let's roll out the update to ten percent of users.", "Let's roll out the update to 10% of users.", "roll", "role"),
    # Japanese homophones
    ("Japanese", "データ科学の手法をモデルに応用しました。", "データ科学の手法をモデルに応用しました。", "科学", "化学"),
    ("Japanese", "新しい化学反応の実験結果をまとめました。", "新しい化学反応の実験結果をまとめました。", "化学", "科学"),
    ("Japanese", "公式ドキュメントの手順通りに実行しました。", "公式ドキュメントの手順通りに実行しました。", "公式", "工事"),
    ("Japanese", "駅前の道路工事が来週終わる予定です。", "駅前の道路工事が来週終わる予定です。", "工事", "公式"),
    ("Japanese", "バイトで開発サーバーを起動しました。", "Viteで開発サーバーを起動しました。", "Vite", "バイト"),
    ("Japanese", "データのサイズは16バイトです。", "データのサイズは16バイトです。", "バイト", "Vite"),
    # Chinese homophones
    ("Chinese", "请在公式文档里查一下这个参数。", "请在公式文档里查一下这个参数。", "公式", "公司"),
    ("Chinese", "我们公司下周要发布新版本。", "我们公司下周要发布新版本。", "公司", "公式"),
    ("Chinese", "这个接口的权限已经配置好了。", "这个接口的权限已经配置好了。", "权限", "全线"),
    ("Chinese", "系统全线升级后延迟降低了不少。", "系统全线升级后延迟降低了不少。", "全线", "权限"),
]

# Strictly held-out Hard-Negative Eval
HARD_NEG_EVAL = [
    ("Korean", "오늘 녹음된 발화 데이터를 분석해줘.", "오늘 녹음된 발화 데이터를 분석해줘.", "발화", "바라"),
    ("Korean", "제품에 하자가 있으면 바로 교환해줘.", "제품에 하자가 있으면 바로 교환해줘.", "하자", "화자"),
    ("Korean", "화자별 음성 특징을 로컬에 저장해.", "화자별 음성 특징을 로컬에 저장해.", "화자", "하자"),
    ("Korean", "바이트 설정 파일에서 포트를 바꿨어.", "Vite 설정 파일에서 포트를 바꿨어.", "Vite", "바이트"),
    ("Korean", "헤더 크기가 32바이트를 넘으면 안 돼.", "헤더 크기가 32바이트를 넘으면 안 돼.", "바이트", "Vite"),
    ("Korean", "결제 모듈에서 타임아웃이 났어.", "결제 모듈에서 타임아웃이 났어.", "결제", "결재"),
    ("English", "Warm up the model cache on startup.", "Warm up the model cache on startup.", "cache", "cash"),
    ("English", "Check the production site status after deployment.", "Check the production site status after deployment.", "site", "cite"),
    ("Japanese", "公式リリースノートを公開しました。", "公式リリースノートを公開しました。", "公式", "工事"),
    ("Japanese", "バイトのビルド時間を短縮しました。", "Viteのビルド時間を短縮しました。", "Vite", "バイト"),
    ("Chinese", "请确认一下管理员的权限设置。", "请确认一下管理员的权限设置。", "权限", "全线"),
    ("Chinese", "我们公司正在测试离线语音模型。", "我们公司正在测试离线语音模型。", "公司", "公式"),
]

# 2-Turn Continuity Context (`ctx=`) pairs: (language, prev_ctx, spoken_text, clean_text)
CTX_TRAIN = [
    ("Korean", "어제 Supabase 마이그레이션을 끝냈어.", "거기 인덱스 설정도 같이 확인해줘.", "거기 인덱스 설정도 같이 확인해줘."),
    ("Korean", "지금 FastAPI 서버 로그를 보고 있어.", "응답 속도가 50밀리초 아래로 떨어졌어.", "응답 속도가 50ms 아래로 떨어졌어."),
    ("Korean", "이번 주에 Idiolect 0.6 버전을 준비 중이야.", "발음 검색 기능이 생각보다 훨씬 빨라.", "발음 검색 기능이 생각보다 훨씬 빨라."),
    ("Korean", "방금 프론트엔드 빌드를 Vite로 바꿨어.", "바이트가 웹팩보다 훨씬 빠르네.", "Vite가 Webpack보다 훨씬 빠르네."),
    ("Korean", "점심 메뉴로 파스타집을 예약해뒀어.", "파스타 말고 리조또도 하나 시키자.", "파스타 말고 리조또도 하나 시키자."),
    ("Korean", "내일 화자 적응 테스트를 진행할 거야.", "화자 데이터가 20개쯤 모이면 바로 돌려보자.", "화자 데이터가 20개쯤 모이면 바로 돌려보자."),
    ("Korean", "방금 받은 모니터에 미세한 하자가 있어.", "하자 사진 찍어서 고객센터에 보내야겠어.", "하자 사진 찍어서 고객센터에 보내야겠어."),
    ("English", "We just migrated our backend to Cloudflare Workers.", "The cold start latency dropped below ten milliseconds.", "The cold start latency dropped below 10 milliseconds."),
    ("English", "I'm updating the PostgreSQL connection pool settings.", "Let's cap the max connections at fifty.", "Let's cap the max connections at 50."),
    ("English", "We're shipping Idiolect 0.6 next week.", "Idiolect now supports four languages in one model.", "Idiolect now supports 4 languages in one model."),
    ("Japanese", "さっきViteの設定ファイルを更新しました。", "バイトのホットリロードがとても速いです。", "Viteのホットリロードがとても速いです。"),
    ("Japanese", "新しいオフライン音声モデルをテストしています。", "ローカル環境でも遅延が100ミリ秒ほどです。", "ローカル環境でも遅延が100ミリ秒ほどです。"),
    ("Chinese", "我们刚把数据库迁移到了PostgreSQL。", "查询延迟从三百毫秒降到了二十毫秒。", "查询延迟从300毫秒降到了20毫秒。"),
    ("Chinese", "正在准备下一个多语言离线版本。", "现在四个语言都共用同一个模型文件。", "现在四个语言都共用同一个模型文件。"),
]

CTX_EVAL = [
    ("Korean", "방금 Vite로 프로젝트 템플릿을 새로 만들었어.", "바이트 개발 서버가 1초 만에 뜨네.", "Vite 개발 서버가 1초 만에 뜨네."),
    ("Korean", "오늘 새로 산 키보드에 하자가 발견됐어.", "하자 접수하고 내일 반품할게.", "하자 접수하고 내일 반품할게."),
    ("English", "We switched the local cache to SQLite.", "Let's clear the cache before running the benchmark.", "Let's clear the cache before running the benchmark."),
    ("Japanese", "今Viteのプラグインを整理しています。", "バイトのビルドがすごく軽くなりました。", "Viteのビルドがすごく軽くなりました。"),
    ("Chinese", "我们公司下周要更新离线听写引擎。", "公司内部已经先测试了一周。", "公司内部已经先测试了一周。"),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    v05 = json.loads(V05_MANIFEST.read_text(encoding="utf-8"))
    base_train = list(v05["train"])
    base_eval = list(v05["eval"])
    print(f"[Base v0.5] Loaded train={len(base_train)}, eval={len(base_eval)}")

    # 1. Real Human Speech Expansion (~9,100 new train + 40 new eval)
    ks_extra = collect_kspon_extra(skip_n=2300, take_n=2800)
    zr_extra = collect_zeroth_extra(skip_n=950, take_n=600)
    ko_fl_tr, ko_fl_ev = collect_fleurs_extra("ko_kr", "Korean", skip_n=0, take_n=1000, eval_n=20, prefix="ko")
    en_ds_extra = collect_disfluency_extra(skip_n=1200, take_n=900)
    en_gl_tr, en_gl_ev = collect_globe_en(take_n=1000, eval_n=20)
    ja_cv_extra = collect_cv_ja_extra(skip_n=1600, take_n=1000)
    ja_fl_extra, _ = collect_fleurs_extra("ja_jp", "Japanese", skip_n=1050, take_n=500, eval_n=0, prefix="ja")
    zh_ai_extra = collect_aishell_extra(skip_n=1600, take_n=1000)
    zh_fl_extra, _ = collect_fleurs_extra("cmn_hans_cn", "Chinese", skip_n=1050, take_n=500, eval_n=0, prefix="zh")

    # 2. Hard-Negative RAG + 2-Turn Context Synthetic Expansion
    SYNTH_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    voices_by_lang = {
        "Korean": ["Yuna", "Eddy (한국어(한국))", "Flo (한국어(한국))"],
        "English": ["Samantha", "Daniel", "Karen", "Moira"],
        "Japanese": ["Kyoko", "Eddy (일본어(일본))", "Flo (일본어(일본))"],
        "Chinese": ["Tingting", "Meijia", "Eddy (중국어(중국 본토))"],
    }
    synth_tasks: list[tuple[str, str, int, Path]] = []
    synth_train: list[dict] = []
    synth_eval: list[dict] = []

    # Hard-Negative train: 36 pairs x 14 voice/rate variants = 504
    for i, (lang, spoken, clean, target, hneg) in enumerate(HARD_NEG_TRAIN):
        vpool = voices_by_lang[lang]
        for v_idx in range(14):
            voice = vpool[0] if v_idx < 8 else vpool[1 + (v_idx % (len(vpool) - 1))]
            rate = [170, 185, 200, 215, 230, 175, 195, 210, 225, 180, 190, 205, 220, 235][v_idx]
            wav = SYNTH_AUDIO_DIR / f"hn_tr_{i:03d}_v{v_idx:02d}.wav"
            synth_tasks.append((spoken, voice, rate, wav))
            vocab = [target, hneg]
            rng.shuffle(vocab)
            synth_train.append({
                "id": wav.stem,
                "source": "hard_negative_rag_train",
                "language": lang,
                "mode": "clean",
                "vocab": vocab,
                "target_vocab": target,
                "system_prompt": format_system_prompt("clean", vocab=vocab),
                "audio_path": str(wav),
                "raw_text": spoken,
                "clean_text": clean,
                "rejected_text": spoken,
                "is_clean_control": False,
            })

    # Hard-Negative eval: 12 strictly held-out pairs
    for i, (lang, spoken, clean, target, hneg) in enumerate(HARD_NEG_EVAL):
        voice = voices_by_lang[lang][0]
        wav = SYNTH_AUDIO_DIR / f"hn_ev_{i:03d}.wav"
        synth_tasks.append((spoken, voice, 195, wav))
        vocab = [hneg, target]  # Put hard negative FIRST to test true context disambiguation!
        synth_eval.append({
            "id": wav.stem,
            "source": "hard_negative_rag_eval",
            "language": lang,
            "mode": "clean",
            "vocab": vocab,
            "target_vocab": target,
            "system_prompt": format_system_prompt("clean", vocab=vocab),
            "audio_path": str(wav),
            "raw_text": spoken,
            "clean_text": clean,
            "rejected_text": spoken,
            "is_clean_control": False,
        })

    # 2-Turn Context (`ctx=`) train: 14 pairs x 12 variants = 168
    for i, (lang, ctx_txt, spoken, clean) in enumerate(CTX_TRAIN):
        vpool = voices_by_lang[lang]
        for v_idx in range(12):
            voice = vpool[0] if v_idx < 7 else vpool[1 + (v_idx % (len(vpool) - 1))]
            rate = [175, 190, 205, 220, 185, 200, 215, 230, 180, 195, 210, 225][v_idx]
            wav = SYNTH_AUDIO_DIR / f"ctx_tr_{i:03d}_v{v_idx:02d}.wav"
            synth_tasks.append((spoken, voice, rate, wav))
            synth_train.append({
                "id": wav.stem,
                "source": "ctx_continuity_train",
                "language": lang,
                "mode": "clean",
                "vocab": [],
                "system_prompt": format_system_prompt("clean", ctx=ctx_txt),
                "audio_path": str(wav),
                "raw_text": spoken,
                "clean_text": clean,
                "rejected_text": spoken,
                "is_clean_control": False,
            })

    # 2-Turn Context (`ctx=`) eval: 5 held-out pairs
    for i, (lang, ctx_txt, spoken, clean) in enumerate(CTX_EVAL):
        voice = voices_by_lang[lang][0]
        wav = SYNTH_AUDIO_DIR / f"ctx_ev_{i:03d}.wav"
        synth_tasks.append((spoken, voice, 195, wav))
        synth_eval.append({
            "id": wav.stem,
            "source": "ctx_continuity_eval",
            "language": lang,
            "mode": "clean",
            "vocab": [],
            "system_prompt": format_system_prompt("clean", ctx=ctx_txt),
            "audio_path": str(wav),
            "raw_text": spoken,
            "clean_text": clean,
            "rejected_text": spoken,
            "is_clean_control": False,
        })

    print(f"[Synth] Synthesizing {len(synth_tasks)} Hard-Negative RAG & Context clips with {args.workers} workers...")
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(synthesize_one, synth_tasks):
            done += 1
            if done % 150 == 0 or done == len(synth_tasks):
                print(f"        synthesized {done}/{len(synth_tasks)}")

    # Attach 35% distractor vocab controls to new real-speech pools
    distractor_pool = ["Docker", "React", "Supabase", "Vite", "PostgreSQL", "FastAPI", "Kubernetes", "Idiolect", "발화", "하자", "결제", "公式"]
    for pool in [ks_extra, zr_extra, ko_fl_tr, en_ds_extra, en_gl_tr, ja_cv_extra, ja_fl_extra, zh_ai_extra, zh_fl_extra]:
        for item in pool:
            if not item.get("vocab") and "style=" not in item.get("system_prompt", "") and rng.random() < 0.35:
                dist = rng.sample(distractor_pool, k=rng.randint(2, 4))
                item["vocab"] = dist
                item["system_prompt"] = format_system_prompt("clean", vocab=dist)

    train_all = (
        base_train
        + ks_extra
        + zr_extra
        + ko_fl_tr
        + en_ds_extra
        + en_gl_tr
        + ja_cv_extra
        + ja_fl_extra
        + zh_ai_extra
        + zh_fl_extra
        + synth_train
    )
    rng.shuffle(train_all)
    eval_all = base_eval + ko_fl_ev + en_gl_ev + synth_eval

    manifest = {
        "scale": "v0.6",
        "counts": {
            "train": len(train_all),
            "eval": len(eval_all),
            "by_language_train": {
                lang: sum(1 for x in train_all if x["language"] == lang)
                for lang in sorted({x["language"] for x in train_all})
            },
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
    OUT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] Wrote {OUT_MANIFEST}")
    print(json.dumps(manifest["counts"], indent=2))
    os._exit(0)


if __name__ == "__main__":
    main()
