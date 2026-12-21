#!/usr/bin/env python3
"""
Stream curated multilingual real-speech bonus samples from Hugging Face (no full archive download!)
and export 16kHz mono WAVs + JSONL ready for `build_v07_harness_absorb.py --aihub-jsonl`.

Sources (all public, non-gated):
  - distil-whisper/earnings22 (chunked, test): 1,000 EN tech/business earnings calls (acronyms & proper nouns)
  - edinburghcstr/ami (ihm, validation):       800 EN real multi-speaker meeting speech
  - CAiRE/ASCEND (train):                    1,000 ZH-EN real code-switching dialogue (prioritizes mixed!)
  - Bingsu/KSS_Dataset (train):                800 KO clean natural Korean speech
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from datasets import Audio, load_dataset

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "training" / "idiolect-asr" / "data"
AUDIO_DIR = DATA_DIR / "audio_hf_v07"
OUT_JSONL = DATA_DIR / "hf_v07_extra.jsonl"

SR = 16000


def clean_text_basic(txt: str) -> str:
    txt = re.sub(r"\s+", " ", (txt or "").strip())
    # Strip bracketed noise tags like [laughter], <inaudible>
    txt = re.sub(r"\[[^\]]*\]|<[^>]*>", "", txt).strip()
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def save_wav_16k(audio_dict: dict, out_path: Path) -> float:
    arr = np.asarray(audio_dict["array"], dtype=np.float32)
    sr = int(audio_dict["sampling_rate"])
    if arr.ndim > 1:
        arr = arr.mean(axis=-1)
    if sr != SR:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=SR).astype(np.float32)
    dur = len(arr) / SR
    if dur < 1.2 or dur > 18.0:
        return 0.0
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak < 1e-3:
        return 0.0
    if peak > 0.98:
        arr = arr * (0.95 / peak)
    sf.write(str(out_path), arr, SR, subtype="PCM_16")
    return dur


def fetch_source(
    tag: str,
    repo: str,
    cfg: str | None,
    split: str,
    text_key: str,
    language: str,
    target_n: int,
    *,
    prefer_mixed: bool = False,
) -> list[dict]:
    print(f"[HF] Streaming {tag} ({repo}, target={target_n})...", flush=True)
    t0 = time.perf_counter()
    ds = (
        load_dataset(repo, cfg, split=split, streaming=True, trust_remote_code=True)
        if cfg
        else load_dataset(repo, split=split, streaming=True, trust_remote_code=True)
    )
    ds = ds.cast_column("audio", Audio(sampling_rate=SR))

    rows: list[dict] = []
    seen_texts: set[str] = set()
    for idx, item in enumerate(ds):
        if len(rows) >= target_n:
            break
        if idx > target_n * 8:
            break
        raw_txt = item.get(text_key, "")
        txt = clean_text_basic(raw_txt)
        if len(txt) < 6 or len(txt) > 220:
            continue
        if prefer_mixed:
            lang_field = str(item.get("language", "")).lower()
            has_en = any("a" <= c.lower() <= "z" for c in txt)
            has_zh = any("\u4e00" <= c <= "\u9fff" for c in txt)
            # Prioritize genuine ZH-EN mixed utterances for the first 70%
            if len(rows) < int(target_n * 0.70) and not (lang_field == "mixed" or (has_en and has_zh)):
                continue
            row_lang = "Chinese" if has_zh else "English"
        else:
            row_lang = language

        low = txt.lower()
        if low in seen_texts:
            continue
        sample_id = f"{tag}_{len(rows):05d}"
        wav_path = AUDIO_DIR / f"{sample_id}.wav"
        try:
            dur = save_wav_16k(item["audio"], wav_path)
        except Exception:
            continue
        if dur <= 0.0:
            continue
        seen_texts.add(low)
        rows.append({
            "id": sample_id,
            "source": tag,
            "audio_path": str(wav_path),
            "language": row_lang,
            "clean_text": txt,
            "vocab": [],
        })
        if len(rows) % 250 == 0:
            print(f"     {tag}: {len(rows)}/{target_n} ({time.perf_counter()-t0:.1f}s)", flush=True)

    print(f"[HF] Done {tag}: {len(rows)} samples in {time.perf_counter()-t0:.1f}s", flush=True)
    return rows


def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    all_rows.extend(fetch_source("hf_en_earnings22", "distil-whisper/earnings22", "chunked", "test", "transcription", "English", 1000))
    all_rows.extend(fetch_source("hf_en_ami", "edinburghcstr/ami", "ihm", "validation", "text", "English", 800))
    all_rows.extend(fetch_source("hf_zhen_ascend", "CAiRE/ASCEND", None, "train", "transcription", "Chinese", 1000, prefer_mixed=True))
    all_rows.extend(fetch_source("hf_ko_kss", "Bingsu/KSS_Dataset", None, "train", "original_script", "Korean", 800))

    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[HF] Total exported: {len(all_rows):,} samples -> {OUT_JSONL}", flush=True)


if __name__ == "__main__":
    main()
