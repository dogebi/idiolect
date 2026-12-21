#!/usr/bin/env python3
"""
Build `manifest_v0.5-global.json` — Production-scale 4-language (KO/EN/JA/ZH)
training & real-speech evaluation dataset (~14,700 train / ~203 eval).

Real Human Speech (~10,700 train + 100 new real-speech eval):
  - KO: KsponSpeech (2,200) + Zeroth (900) [reused from v0.3]
  - EN: DisfluencySpeech (1,100 reused) + FLEURS en_us (1,500 train / 20 test)
  - JA: Common Voice 17.0 ja (1,500 train / 20 test) + FLEURS ja_jp (1,000 train / 20 test)
  - ZH: AISHELL-1 (1,500 train / 20 test) + FLEURS cmn_hans_cn (1,000 train / 20 test)

Expanded Synthetic (~4,000 train, strictly disjoint from eval_multilingual.py):
  - KO: Ko-En bidirectional/multi (741) + ITN (180) + Liaison/Repair (100) [reused]
  - EN: Self-repair/ITN (450) + Technical/Proper-noun vocab= (550)
  - JA: Self-repair/ITN (450) + Bidirectional EN<->Katakana vocab= (600)
  - ZH: Self-repair/ITN (450) + Zh-En code-switching vocab= (550)

Usage:
  ./experiments/qwen3-asr-refine/.venv/bin/python training/idiolect-asr/build_global_v05.py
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

from common import format_system_prompt

DATA_DIR = SCRIPT_DIR / "data"
REAL_AUDIO_DIR = DATA_DIR / "audio" / "global_v05_real"
SYNTH_AUDIO_DIR = DATA_DIR / "audio" / "global_v05_synth"
V03_MANIFEST = DATA_DIR / "manifest_v0.3.json"
OUT_MANIFEST = DATA_DIR / "manifest_v0.5-global.json"

# Strictly forbidden from training (reserved for `eval_multilingual.py` unseen evaluation)
EVAL_FORBIDDEN_TERMS = {
    "Cloudflare", "Supabase", "PostgreSQL", "Kubernetes", "Idiolect", "GraphQL", "PyTorch", "GitHub",
    "Docker", "React", "TypeScript", "Slack", "Redis", "Notion",
    "ドッカー", "リアクト", "タイプスクリプト", "ギットハブ", "スラック", "クバネティス", "レディス", "ノーション",
}


# ---------------------------------------------------------------------------
# Audio Helpers
# ---------------------------------------------------------------------------
def save_hf_audio_16k(audio_dict: dict, out_wav: Path) -> bool:
    if out_wav.exists() and out_wav.stat().st_size > 1000:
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
    subprocess.run(
        ["say", "-v", voice, "-r", str(rate), "-o", str(tmp_aiff), text],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(tmp_aiff), str(out_wav)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    tmp_aiff.unlink(missing_ok=True)
    return str(out_wav)


def clean_zh_text(text: str) -> str:
    # Remove spaces inserted between Chinese characters in AISHELL / FLEURS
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


# ---------------------------------------------------------------------------
# Real Human Speech Collectors (HF Streaming, train & test splits disjoint)
# ---------------------------------------------------------------------------
def collect_fleurs(lang_cfg: str, language: str, n_train: int, n_eval: int, prefix: str) -> tuple[list[dict], list[dict]]:
    print(f"[Real] Streaming google/fleurs ({lang_cfg}) train={n_train}, eval={n_eval}...")
    cleaner = {"English": clean_en_text, "Japanese": clean_ja_text, "Chinese": clean_zh_text}[language]
    results = []
    for split, target_n, src_tag in [("train", n_train, f"{prefix}_fleurs_real"), ("test", n_eval, f"{prefix}_fleurs_real_eval")]:
        ds = load_dataset("google/fleurs", lang_cfg, split=split, streaming=True)
        items = []
        for idx, row in enumerate(ds):
            if len(items) >= target_n:
                break
            raw = (row.get("raw_transcription") or row.get("transcription") or "").strip()
            if len(raw) < 4:
                continue
            clean = cleaner(raw)
            wav = REAL_AUDIO_DIR / f"{prefix}_fleurs_{split}_{len(items):05d}.wav"
            if not save_hf_audio_16k(row["audio"], wav):
                continue
            items.append({
                "id": wav.stem,
                "source": src_tag,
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
            if len(items) % 300 == 0:
                print(f"       {prefix}_fleurs_{split}: {len(items)}/{target_n}")
        print(f"       -> {src_tag}: {len(items)}")
        results.append(items)
    return results[0], results[1]


def collect_cv_ja(n_train: int, n_eval: int) -> tuple[list[dict], list[dict]]:
    print(f"[Real] Streaming fixie-ai/common_voice_17_0 (ja) train={n_train}, eval={n_eval}...")
    results = []
    for split, target_n, src_tag in [("train", n_train, "ja_cv_real"), ("test", n_eval, "ja_cv_real_eval")]:
        ds = load_dataset("fixie-ai/common_voice_17_0", "ja", split=split, streaming=True)
        items = []
        for row in ds:
            if len(items) >= target_n:
                break
            sent = (row.get("sentence") or "").strip()
            if len(sent) < 4 or len(sent) > 120:
                continue
            clean = clean_ja_text(sent)
            wav = REAL_AUDIO_DIR / f"ja_cv_{split}_{len(items):05d}.wav"
            if not save_hf_audio_16k(row["audio"], wav):
                continue
            items.append({
                "id": wav.stem,
                "source": src_tag,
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
            if len(items) % 300 == 0:
                print(f"       ja_cv_{split}: {len(items)}/{target_n}")
        print(f"       -> {src_tag}: {len(items)}")
        results.append(items)
    return results[0], results[1]


def collect_aishell_zh(n_train: int, n_eval: int) -> tuple[list[dict], list[dict]]:
    print(f"[Real] Streaming carlot/aishell1 train={n_train}, eval={n_eval}...")
    results = []
    for split, target_n, src_tag in [("train", n_train, "zh_aishell_real"), ("test", n_eval, "zh_aishell_real_eval")]:
        ds = load_dataset("carlot/aishell1", split=split, streaming=True)
        items = []
        for row in ds:
            if len(items) >= target_n:
                break
            raw = (row.get("transcription") or "").strip()
            if len(raw) < 4:
                continue
            clean = clean_zh_text(raw)
            wav = REAL_AUDIO_DIR / f"zh_aishell_{split}_{len(items):05d}.wav"
            if not save_hf_audio_16k(row["audio"], wav):
                continue
            items.append({
                "id": wav.stem,
                "source": src_tag,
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
            if len(items) % 300 == 0:
                print(f"       zh_aishell_{split}: {len(items)}/{target_n}")
        print(f"       -> {src_tag}: {len(items)}")
        results.append(items)
    return results[0], results[1]


# ---------------------------------------------------------------------------
# Expanded Synthetic Pools (EN / JA / ZH, 100% eval-disjoint)
# ---------------------------------------------------------------------------
EN_REPAIR_PAIRS = [
    ("Um, let's push the sprint demo to Thursday, actually no, Friday morning at ten.", "Let's push the sprint demo to Friday morning at 10."),
    ("Uh, can you send the deck to Emily, wait no, send it to David instead?", "Can you send the deck to David instead?"),
    ("So, um, we need about twenty, sorry, thirty minutes to finish the migration.", "We need about 30 minutes to finish the migration."),
    ("Uh, I think we should, you know, archive the old repo before Monday.", "I think we should archive the old repo before Monday."),
    ("Well, um, the build time dropped from four minutes to, uh, forty five seconds.", "The build time dropped from 4 minutes to 45 seconds."),
    ("Let's book the conference room on the third floor, actually make it the fifth floor.", "Let's book the conference room on the fifth floor."),
    ("Um, please update the pricing page to nineteen dollars, no wait, twenty nine dollars.", "Please update the pricing page to $29."),
    ("Uh, basically, we caught a memory leak in the audio capture loop.", "Basically, we caught a memory leak in the audio capture loop."),
    ("Can we meet at two thirty, sorry, three fifteen after the standup?", "Can we meet at 3:15 after the standup?"),
    ("Um, I'm gonna, uh, merge this branch once the integration tests turn green.", "I'm gonna merge this branch once the integration tests turn green."),
    ("Uh, don't email the client yet, actually let's review the contract first.", "Let's review the contract first."),
    ("So, like, the conversion rate went up by twelve percent, wait, fifteen percent this quarter.", "The conversion rate went up by 15% this quarter."),
    ("Um, let's grab lunch at the Thai place, no wait, let's just order ramen.", "Let's just order ramen."),
    ("Uh, make sure you, you know, rotate the staging keys before the audit.", "Make sure you rotate the staging keys before the audit."),
    ("We shipped version one point four, actually one point five yesterday evening.", "We shipped version 1.5 yesterday evening."),
    ("Um, could you check if the webhook retries after, uh, three failures?", "Could you check if the webhook retries after 3 failures?"),
    ("Uh, I booked two seats, no make that three seats for the workshop.", "I booked 3 seats for the workshop."),
    ("Well, uh, the model footprint is around nine hundred megabytes on disk.", "The model footprint is around 900MB on disk."),
    ("Um, let's switch the default theme to light mode, actually keep it automatic.", "Let's keep the default theme automatic."),
    ("Uh, remember to, um, clear the build cache before running the benchmark.", "Remember to clear the build cache before running the benchmark."),
    ("So, uh, the webinar starts at nine AM, wait no, ten AM Pacific time.", "The webinar starts at 10 AM Pacific time."),
    ("Um, I'll write the postmortem tonight, actually tomorrow morning first thing.", "I'll write the postmortem tomorrow morning first thing."),
    ("Uh, we saw zero crashes across five hundred active sessions today.", "We saw zero crashes across 500 active sessions today."),
    ("Let's rename the module to indexer, no wait, call it retriever instead.", "Let's call the module retriever instead."),
    ("Um, did you, uh, get a chance to test the Bluetooth microphone fix?", "Did you get a chance to test the Bluetooth microphone fix?"),
    ("Uh, the server is running on port three thousand, sorry, port eight thousand eighty.", "The server is running on port 8080."),
    ("So, um, let's cut the release branch today and, uh, announce it on Tuesday.", "Let's cut the release branch today and announce it on Tuesday."),
    ("Well, uh, we reduced CPU usage by forty percent on Apple Silicon.", "We reduced CPU usage by 40% on Apple Silicon."),
    ("Um, send the feedback summary to the design team, actually to product too.", "Send the feedback summary to the design team and to product too."),
    ("Uh, I'll be out of office on Monday, wait no, Tuesday afternoon.", "I'll be out of office on Tuesday afternoon."),
    ("Um, our retention rate hit sixty two percent, sorry, sixty eight percent last month.", "Our retention rate hit 68% last month."),
    ("Uh, let's set the timeout to five seconds, no make it ten seconds.", "Let's set the timeout to 10 seconds."),
    ("So, um, please attach the Q3 report, wait no, the Q4 forecast instead.", "Please attach the Q4 forecast instead."),
    ("Uh, we need, you know, at least two reviewers before merging to main.", "We need at least 2 reviewers before merging to main."),
    ("Well, um, the cold start takes about three hundred, actually two hundred milliseconds.", "The cold start takes about 200 milliseconds."),
    ("Um, call Alex at four, no wait, four thirty Eastern.", "Call Alex at 4:30 Eastern."),
    ("Uh, the invoice total is one thousand two hundred, sorry, one thousand five hundred dollars.", "The invoice total is $1,500."),
    ("So, uh, let's pause the ad campaign until, um, next Wednesday.", "Let's pause the ad campaign until next Wednesday."),
    ("Um, delete the temporary folder, actually no, move it to backup first.", "Move the temporary folder to backup first."),
    ("Uh, the battery lasts about eight hours, wait, ten hours on a single charge.", "The battery lasts about 10 hours on a single charge."),
    ("Well, um, I prefer the dark sidebar, actually let's make it follow macOS.", "Let's make the sidebar follow macOS."),
    ("Um, we onboarded forty, no fifty enterprise accounts this week.", "We onboarded 50 enterprise accounts this week."),
    ("Uh, can you, you know, export the table as CSV instead of PDF?", "Can you export the table as CSV instead of PDF?"),
    ("So, um, the flight lands at seven PM, sorry, seven forty five PM.", "The flight lands at 7:45 PM."),
    ("Uh, let's test on macOS fourteen, actually fifteen point two as well.", "Let's test on macOS 15.2 as well."),
]

EN_VOCAB_TERMS = [
    "Vercel", "Prisma", "Terraform", "Kafka", "Tailwind", "Next.js", "Vite", "Stripe",
    "Figma", "Linear", "Jira", "Xcode", "FastAPI", "SQLite", "WebSocket", "OAuth",
    "Anthropic", "OpenAI", "HuggingFace", "Datadog", "Sentry", "Grafana", "Prometheus",
    "Nginx", "Caddy", "Pydantic", "Uvicorn", "Alembic", "Celery", "RabbitMQ",
    "DuckDB", "ClickHouse", "Snowflake", "BigQuery", "Airflow", "Playwright",
    "Vitest", "Turborepo", "Biome", "Cargo", "Rustup", "SwiftUI", "AppKit", "CoreAudio",
    "TensorRT", "ONNX", "llama.cpp", "vLLM", "Triton", "Ray", "Modal", "Fly.io",
    "PostHog", "Mixpanel", "Amplitude", "Segment", "Twilio", "Resend", "Clerk", "Auth0",
    "Zustand", "Redux", "SvelteKit", "Astro", "Remix", "Deno", "Bun", "esbuild",
    "Polars", "NumPy", "SciPy", "Pandas", "LangGraph", "Qdrant", "Milvus", "Weaviate",
]

EN_VOCAB_TEMPLATES = [
    "We deployed the new preview environment on {term} this morning.",
    "Please check the {term} configuration before merging the branch.",
    "The team migrated our analytics pipeline to {term} last week.",
    "Can you share the {term} documentation link in the channel?",
    "We noticed a latency spike in {term} right after the update.",
    "Make sure {term} is installed locally before running the test suite.",
    "Have you benchmarked {term} against our current production setup?",
    "Let's add {term} support in the next minor release.",
]

JA_REPAIR_PAIRS = [
    ("えーと、次回の打ち合わせは火曜日、いや、水曜日の10時にしましょう。", "次回の打ち合わせは水曜日の10時にしましょう。"),
    ("あのー、見積書は田中さんじゃなくて、佐藤さんに送ってください。", "見積書は佐藤さんに送ってください。"),
    ("えっと、バグの修正は、えーと、今日中に終わる予定です。", "バグの修正は今日中に終わる予定です。"),
    ("まあ、まずはテスト環境で、あのー、動作確認をしてみます。", "まずはテスト環境で動作確認をしてみます。"),
    ("えーと、予算は20万円、いや30万円で申請しておきました。", "予算は30万円で申請しておきました。"),
    ("あのー、会議室は3階じゃなくて、5階を予約しました。", "会議室は5階を予約しました。"),
    ("えっと、レスポンス速度が500ミリ秒から、えーと、80ミリ秒まで下がりました。", "レスポンス速度が500ミリ秒から80ミリ秒まで下がりました。"),
    ("えーと、明日の朝9時、いや9時半からスタンドアップを始めましょう。", "明日の朝9時半からスタンドアップを始めましょう。"),
    ("あのー、ドキュメントのリンクを、えっと、チャットに貼っておきます。", "ドキュメントのリンクをチャットに貼っておきます。"),
    ("えーと、リリースノートは英語だけじゃなくて、日本語も用意しましょう。", "リリースノートは英語だけじゃなくて日本語も用意しましょう。"),
    ("えっと、参加者は10名、じゃなくて12名に増えました。", "参加者は12名に増えました。"),
    ("あのー、ログイン画面のエラーは、えーと、キャッシュが原因でした。", "ログイン画面のエラーはキャッシュが原因でした。"),
    ("えーと、ビルドが失敗したので、いや、依存関係を更新して再実行します。", "依存関係を更新して再実行します。"),
    ("まあ、えっと、今週末までにプロトタイプを完成させたいです。", "今週末までにプロトタイプを完成させたいです。"),
    ("あのー、電話じゃなくて、チャットで連絡してもらえると助かります。", "チャットで連絡してもらえると助かります。"),
    ("えーと、新機能の公開は来週の月曜日、やっぱり火曜日にずらしましょう。", "新機能の公開は来週の火曜日にずらしましょう。"),
    ("えっと、メモリ使用量が半分くらい、えーと、約40%削減できました。", "メモリ使用量が約40%削減できました。"),
    ("あのー、デザイン案はAパターンじゃなくて、Bパターンで進めます。", "デザイン案はBパターンで進めます。"),
    ("えーと、テストケースを3つ、いや5つ追加しておきました。", "テストケースを5つ追加しておきました。"),
    ("えっと、マイクの入力設定を、あのー、もう一度確認してみてください。", "マイクの入力設定をもう一度確認してみてください。"),
    ("あのー、昨日の障害レポートは、えーと、共有フォルダに保存しました。", "昨日の障害レポートは共有フォルダに保存しました。"),
    ("えーと、ファイル名はdraftじゃなくて、finalに変更してください。", "ファイル名はfinalに変更してください。"),
    ("えっと、午後のレビューは2時、いや3時からに調整できますか。", "午後のレビューは3時からに調整できますか。"),
    ("あのー、オフライン環境でも、えーと、問題なく動作することを確認しました。", "オフライン環境でも問題なく動作することを確認しました。"),
    ("えーと、タイムアウトは5秒、いや10秒に伸ばしておきましょう。", "タイムアウトは10秒に伸ばしておきましょう。"),
    ("あのー、請求書の金額は5万円じゃなくて、6万円でした。", "請求書の金額は6万円でした。"),
    ("えっと、今週のユーザー数は、えーと、3000人を超えました。", "今週のユーザー数は3000人を超えました。"),
    ("えーと、CSVじゃなくて、Excel形式で書き出してください。", "Excel形式で書き出してください。"),
    ("あのー、来月の出張は大阪、いや福岡に変更になりました。", "来月の出張は福岡に変更になりました。"),
    ("えっと、サーバーのポート番号は3000じゃなくて、8080です。", "サーバーのポート番号は8080です。"),
    ("えーと、モデルのサイズは約960メガバイト、えっと、1ギガ未満です。", "モデルのサイズは約960MB、1GB未満です。"),
    ("あのー、権限設定は一度だけ、えーと、許可すれば大丈夫です。", "権限設定は一度だけ許可すれば大丈夫です。"),
    ("えーと、ブランチ名はdevじゃなくて、releaseにしてください。", "ブランチ名はreleaseにしてください。"),
    ("えっと、明日のランチはラーメン、やっぱりカレーにしましょう。", "明日のランチはカレーにしましょう。"),
    ("あのー、通知はメールじゃなくて、プッシュ通知に切り替えました。", "通知はプッシュ通知に切り替えました。"),
    ("えーと、レビュー担当は鈴木さん、いや高橋さんにお願いします。", "レビュー担当は高橋さんにお願いします。"),
]

JA_VOCAB_PAIRS = [
    ("バーセル", "Vercel", "バーセル"),
    ("プリズマ", "Prisma", "プリズマ"),
    ("テラフォーム", "Terraform", "テラフォーム"),
    ("カフカ", "Kafka", "カフカ"),
    ("テイルウィンド", "Tailwind", "テイルウィンド"),
    ("ネクストジェイエス", "Next.js", "ネクストジェイエス"),
    ("バイト", "Vite", "バイト"),
    ("ストライプ", "Stripe", "ストライプ"),
    ("フィグマ", "Figma", "フィグマ"),
    ("リニア", "Linear", "リニア"),
    ("ジラ", "Jira", "ジラ"),
    ("エックスコード", "Xcode", "エックスコード"),
    ("ファストエーピーアイ", "FastAPI", "ファストエーピーアイ"),
    ("エスキューライト", "SQLite", "エスキューライト"),
    ("ウェブソケット", "WebSocket", "ウェブソケット"),
    ("オーオース", "OAuth", "オーオース"),
    ("データドッグ", "Datadog", "データドッグ"),
    ("セントリー", "Sentry", "セントリー"),
    ("グラファナ", "Grafana", "グラファナ"),
    ("プロメテウス", "Prometheus", "プロメテウス"),
    ("エンジンエックス", "Nginx", "エンジンエックス"),
    ("パイソン", "Python", "パイソン"),
    ("ラスト", "Rust", "ラスト"),
    ("スイフト", "Swift", "スイフト"),
    ("スイフトユーアイ", "SwiftUI", "スイフトユーアイ"),
    ("モンゴディービー", "MongoDB", "モンゴディービー"),
    ("ファイアベース", "Firebase", "ファイアベース"),
    ("エラスティックサーチ", "Elasticsearch", "エラスティックサーチ"),
    ("ジェンキンス", "Jenkins", "ジェンキンス"),
    ("プレイライト", "Playwright", "プレイライト"),
    ("アンソロピック", "Anthropic", "アンソロピック"),
    ("オープンエーアイ", "OpenAI", "オープンエーアイ"),
    ("ハギングフェイス", "HuggingFace", "ハギングフェイス"),
    ("ダックディービー", "DuckDB", "ダックディービー"),
    ("スノーフレーク", "Snowflake", "スノーフレーク"),
    ("ビッグクエリ", "BigQuery", "ビッグクエリ"),
    ("エアフロー", "Airflow", "エアフロー"),
    ("ポストホッグ", "PostHog", "ポストホッグ"),
    ("トゥイリオ", "Twilio", "トゥイリオ"),
    ("オースゼロ", "Auth0", "オースゼロ"),
    ("アストロ", "Astro", "アストロ"),
    ("ディーノ", "Deno", "ディーノ"),
    ("ポーラーズ", "Polars", "ポーラーズ"),
    ("パンダス", "Pandas", "パンダス"),
    ("クドラント", "Qdrant", "クドラント"),
    ("ミルバス", "Milvus", "ミルバス"),
    ("カーゴ", "Cargo", "カーゴ"),
    ("アップキット", "AppKit", "アップキット"),
    ("コアオーディオ", "CoreAudio", "コアオーディオ"),
    ("バイテスト", "Vitest", "バイテスト"),
]

JA_VOCAB_TEMPLATES = [
    "{term}の設定ファイルを見直しました。",
    "{term}のログを確認してもらえますか。",
    "新しいプロジェクトでは{term}を採用する予定です。",
    "{term}のバージョンを最新にアップデートしました。",
    "{term}のドキュメントをチームに共有しておきます。",
    "{term}のビルドエラーを修正しました。",
    "{term}のパフォーマンスをベンチマークしてみましょう。",
    "ローカル環境に{term}をインストールしておいてください。",
]

ZH_REPAIR_PAIRS = [
    ("那个，下周的评审会改到周二，不对，改到周三上午十点吧。", "下周的评审会改到周三上午十点吧。"),
    ("呃，麻烦把合同发给小李，不是，发给王总吧。", "麻烦把合同发给王总吧。"),
    ("嗯，这个线上问题我们，那个，今天下班前一定修好。", "这个线上问题我们今天下班前一定修好。"),
    ("那个，预算大概是两万，不对，三万块钱左右。", "预算大概是三万块钱左右。"),
    ("呃，会议室不要订三楼了，直接订五楼那个大一点的。", "会议室直接订五楼那个大一点的。"),
    ("嗯，页面加载时间从三秒，那个，降到了五百毫秒。", "页面加载时间从3秒降到了500毫秒。"),
    ("那个，明天早上九点，不对，九点半开始站会吧。", "明天早上九点半开始站会吧。"),
    ("呃，需求文档我已经，嗯，发到项目群里了。", "需求文档我已经发到项目群里了。"),
    ("那个，测试账号创建了三个，不对，五个。", "测试账号创建了5个。"),
    ("嗯，登录报错其实是因为，那个，本地缓存过期了。", "登录报错其实是因为本地缓存过期了。"),
    ("呃，不要发短信了，直接微信联系我就行。", "直接微信联系我就行。"),
    ("那个，新版本发布推迟到下周一，算了，周二上午吧。", "新版本发布推迟到下周二上午吧。"),
    ("嗯，内存占用比之前减少了，呃，大概百分之四十。", "内存占用比之前减少了大概40%。"),
    ("那个，设计稿不用第一版了，直接用第二版。", "设计稿直接用第二版。"),
    ("呃，我又补充了四个，不对，六个单元测试。", "我又补充了6个单元测试。"),
    ("嗯，麻烦确认一下，那个，麦克风权限是不是已经打开了。", "麻烦确认一下麦克风权限是不是已经打开了。"),
    ("那个，昨天的故障复盘报告已经，呃，上传到共享目录了。", "昨天的故障复盘报告已经上传到共享目录了。"),
    ("呃，接口端口不是三千，改成八零八零了。", "接口端口改成8080了。"),
    ("嗯，下午的评审两点，不对，三点开始可以吗？", "下午的评审三点开始可以吗？"),
    ("那个，离线模式下我们也，呃，完整测试了一遍。", "离线模式下我们也完整测试了一遍。"),
    ("呃，把分支名字改成release，不对，改成hotfix吧。", "把分支名字改成hotfix吧。"),
    ("嗯，今天活跃用户突破了，那个，五千人。", "今天活跃用户突破了5000人。"),
    ("那个，周报先别发，等数据核对完再发。", "周报等数据核对完再发。"),
    ("呃，我们把模型体积压缩到了，嗯，九百兆左右。", "我们把模型体积压缩到了900MB左右。"),
    ("那个，超时时间设成五秒，不对，十秒吧。", "超时时间设成10秒吧。"),
    ("呃，不要导出PDF了，直接导出CSV表格。", "直接导出CSV表格。"),
    ("嗯，下个月出差不去上海了，改成去深圳。", "下个月出差改成去深圳。"),
    ("那个，这次更新修复了，呃，三个严重的闪退问题。", "这次更新修复了3个严重的闪退问题。"),
    ("呃，通知方式不要用邮件，改成企业微信推送。", "通知方式改成企业微信推送。"),
    ("嗯，代码评审麻烦找张工，不对，找陈工看一下。", "代码评审麻烦找陈工看一下。"),
    ("那个，安装包大小控制在，嗯，一G以内就行。", "安装包大小控制在1GB以内就行。"),
    ("呃，中午不吃面了，算了，去吃火锅吧。", "中午去吃火锅吧。"),
    ("嗯，这个接口的QPS已经，那个，提升到两千了。", "这个接口的QPS已经提升到2000了。"),
    ("那个，价格从九十九改成，不对，改成七十九块。", "价格改成79块。"),
    ("呃，把旧的临时文件全删了，不对，先备份一下。", "把旧的临时文件先备份一下。"),
    ("嗯，我们已经在，那个，苹果芯片上跑通了全部测试。", "我们已经在苹果芯片上跑通了全部测试。"),
]

ZH_VOCAB_TERMS = [
    "Vercel", "Prisma", "Terraform", "Kafka", "Tailwind", "Next.js", "Vite", "Stripe",
    "Figma", "Linear", "Jira", "Xcode", "FastAPI", "SQLite", "WebSocket", "OAuth",
    "Datadog", "Sentry", "Grafana", "Prometheus", "Nginx", "Python", "Rust", "Swift",
    "SwiftUI", "MongoDB", "Firebase", "Elasticsearch", "Jenkins", "Playwright",
    "Anthropic", "OpenAI", "HuggingFace", "DuckDB", "ClickHouse", "Snowflake", "BigQuery",
    "Airflow", "PostHog", "Twilio", "Auth0", "Astro", "Deno", "Bun", "Polars",
    "Pandas", "Qdrant", "Milvus", "Cargo", "AppKit", "CoreAudio", "Vitest", "vLLM",
    "ONNX", "Triton",
]

ZH_VOCAB_TEMPLATES = [
    "请帮忙检查一下{term}的配置文件。",
    "我们已经把后端服务迁移到{term}上了。",
    "能不能把{term}的接口文档发到群里？",
    "刚才在{term}的日志里发现了一个超时错误。",
    "新项目准备统一使用{term}来开发。",
    "升级{term}到最新版本之后性能提升很明显。",
    "请在本地先安装好{term}再跑测试。",
    "我们下周打算对{term}做一次性能压测。",
]


def assert_eval_disjoint():
    all_terms = set(EN_VOCAB_TERMS) | set(ZH_VOCAB_TERMS)
    for sp, en, kt in JA_VOCAB_PAIRS:
        all_terms.update([sp, en, kt])
    overlap = all_terms & EVAL_FORBIDDEN_TERMS
    if overlap:
        raise ValueError(f"Train/Eval leakage detected! Overlapping terms: {overlap}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    assert_eval_disjoint()
    rng = random.Random(args.seed)

    if not V03_MANIFEST.exists():
        raise FileNotFoundError(f"Missing base manifest: {V03_MANIFEST}")

    v03 = json.loads(V03_MANIFEST.read_text(encoding="utf-8"))
    base_train = list(v03["train"])
    base_eval = list(v03["eval"])
    print(f"[Base v0.3] Loaded train={len(base_train)}, eval={len(base_eval)}")

    # 1. Collect Real Human Speech (EN / JA / ZH)
    en_fl_tr, en_fl_ev = collect_fleurs("en_us", "English", n_train=1500, n_eval=20, prefix="en")
    ja_cv_tr, ja_cv_ev = collect_cv_ja(n_train=1500, n_eval=20)
    ja_fl_tr, ja_fl_ev = collect_fleurs("ja_jp", "Japanese", n_train=1000, n_eval=20, prefix="ja")
    zh_ai_tr, zh_ai_ev = collect_aishell_zh(n_train=1500, n_eval=20)
    zh_fl_tr, zh_fl_ev = collect_fleurs("cmn_hans_cn", "Chinese", n_train=1000, n_eval=20, prefix="zh")

    # Attach 40% negative distractor vocab= controls to real human speech
    # so the model NEVER hallucinates vocab terms when not spoken!
    en_dist_pool = list(EN_VOCAB_TERMS)
    ja_dist_pool = [en for _, en, _ in JA_VOCAB_PAIRS] + [kt for _, _, kt in JA_VOCAB_PAIRS]
    zh_dist_pool = list(ZH_VOCAB_TERMS)

    for pool, dpool in [
        (en_fl_tr, en_dist_pool),
        (ja_cv_tr, ja_dist_pool),
        (ja_fl_tr, ja_dist_pool),
        (zh_ai_tr, zh_dist_pool),
        (zh_fl_tr, zh_dist_pool),
    ]:
        for item in pool:
            if rng.random() < 0.40:
                dist = rng.sample(dpool, k=rng.randint(2, 5))
                item["vocab"] = dist
                item["system_prompt"] = format_system_prompt("clean", dist)

    # Also attach distractor vocab= to half of each real eval split (anti-hallucination check)
    eval_distractors = ["Cloudflare", "Supabase", "Idiolect", "FastAPI", "Kubernetes"]
    for ev_pool in [en_fl_ev, ja_cv_ev, ja_fl_ev, zh_ai_ev, zh_fl_ev]:
        for item in ev_pool[: len(ev_pool) // 2]:
            item["vocab"] = eval_distractors
            item["system_prompt"] = format_system_prompt("clean", eval_distractors)

    # 2. Build Expanded Synthetic Training Data (~3,050 new synthetic examples)
    SYNTH_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    en_voices = ["Samantha", "Daniel", "Karen", "Moira"]
    ja_voices = ["Kyoko", "Eddy (일본어(일본))", "Flo (일본어(일본))"]
    zh_voices = ["Tingting", "Meijia", "Eddy (중국어(중국 본토))"]

    synth_items: list[dict] = []
    synth_tasks: list[tuple[str, str, int, Path]] = []

    def queue_synth(
        item_id: str,
        source: str,
        language: str,
        spoken_text: str,
        clean_text: str,
        vocab: list[str],
        voice: str,
        rate: int,
        wav_path: Path | None = None,
    ):
        wp = wav_path or (SYNTH_AUDIO_DIR / f"{item_id}.wav")
        if wav_path is None:
            synth_tasks.append((spoken_text, voice, rate, wp))
        synth_items.append({
            "id": item_id,
            "source": source,
            "language": language,
            "mode": "clean",
            "vocab": vocab,
            "system_prompt": format_system_prompt("clean", vocab if vocab else None),
            "audio_path": str(wp),
            "raw_text": spoken_text,
            "clean_text": clean_text,
            "rejected_text": spoken_text,
            "is_clean_control": False,
        })

    # EN self-repair: 45 pairs x 8 variants = 360
    for i, (raw_t, clean_t) in enumerate(EN_REPAIR_PAIRS):
        for v_idx in range(8):
            voice = en_voices[(i + v_idx) % len(en_voices)]
            rate = [170, 185, 200, 215, 230, 175, 205, 225][v_idx]
            dist = rng.sample(EN_VOCAB_TERMS, k=rng.randint(2, 4)) if rng.random() < 0.35 else []
            queue_synth(f"en_rep_{i:03d}_v{v_idx}", "en_selfrepair_train", "English", raw_t, clean_t, dist, voice, rate)

    # EN vocab: 76 terms x 6 templates = 456
    for i, term in enumerate(EN_VOCAB_TERMS):
        for j, tpl in enumerate(rng.sample(EN_VOCAB_TEMPLATES, k=6)):
            sent = tpl.format(term=term)
            voice = en_voices[(i + j) % len(en_voices)]
            rate = [175, 190, 205, 220, 185, 210][j]
            vocab = [term] + rng.sample([t for t in EN_VOCAB_TERMS if t != term], k=rng.randint(2, 4))
            rng.shuffle(vocab)
            queue_synth(f"en_voc_{i:03d}_{j}", "en_vocab_train", "English", sent, sent, vocab, voice, rate)

    # JA self-repair: 36 pairs x 10 variants = 360
    for i, (raw_t, clean_t) in enumerate(JA_REPAIR_PAIRS):
        for v_idx in range(10):
            voice = "Kyoko" if v_idx < 6 else ja_voices[1 + (v_idx % 2)]
            rate = [170, 185, 200, 215, 230, 195, 175, 205, 220, 190][v_idx]
            dist = rng.sample(ja_dist_pool, k=rng.randint(2, 4)) if rng.random() < 0.35 else []
            queue_synth(f"ja_rep_{i:03d}_v{v_idx}", "ja_selfrepair_train", "Japanese", raw_t, clean_t, dist, voice, rate)

    # JA bidirectional vocab: 50 pairs x 5 templates x 2 scripts = 500
    ja_en_pool = [en for _, en, _ in JA_VOCAB_PAIRS]
    ja_kt_pool = [kt for _, _, kt in JA_VOCAB_PAIRS]
    for i, (spoken_kt, en_term, kt_term) in enumerate(JA_VOCAB_PAIRS):
        for j, tpl in enumerate(rng.sample(JA_VOCAB_TEMPLATES, k=5)):
            spoken_sent = tpl.format(term=spoken_kt)
            en_sent = tpl.format(term=en_term)
            kt_sent = tpl.format(term=kt_term)
            voice = "Kyoko" if j < 3 else ja_voices[1 + ((i + j) % 2)]
            rate = [175, 195, 215, 185, 205][j]
            shared_wav = SYNTH_AUDIO_DIR / f"ja_voc_audio_{i:03d}_{j}.wav"
            synth_tasks.append((spoken_sent, voice, rate, shared_wav))

            v_en = [en_term] + rng.sample([t for t in ja_en_pool if t != en_term], k=rng.randint(2, 4))
            rng.shuffle(v_en)
            queue_synth(f"ja_voc_en_{i:03d}_{j}", "ja_vocab_en_train", "Japanese", spoken_sent, en_sent, v_en, voice, rate, wav_path=shared_wav)

            v_kt = [kt_term] + rng.sample([t for t in ja_kt_pool if t != kt_term], k=rng.randint(2, 4))
            rng.shuffle(v_kt)
            queue_synth(f"ja_voc_kt_{i:03d}_{j}", "ja_vocab_kata_train", "Japanese", spoken_sent, kt_sent, v_kt, voice, rate, wav_path=shared_wav)

    # ZH self-repair: 36 pairs x 10 variants = 360
    for i, (raw_t, clean_t) in enumerate(ZH_REPAIR_PAIRS):
        for v_idx in range(10):
            voice = "Tingting" if v_idx < 6 else zh_voices[1 + (v_idx % 2)]
            rate = [170, 185, 200, 215, 230, 195, 175, 205, 220, 190][v_idx]
            dist = rng.sample(ZH_VOCAB_TERMS, k=rng.randint(2, 4)) if rng.random() < 0.35 else []
            queue_synth(f"zh_rep_{i:03d}_v{v_idx}", "zh_selfrepair_train", "Chinese", raw_t, clean_t, dist, voice, rate)

    # ZH code-switching vocab: 55 terms x 8 templates = 440
    for i, term in enumerate(ZH_VOCAB_TERMS):
        for j, tpl in enumerate(ZH_VOCAB_TEMPLATES):
            sent = tpl.format(term=term)
            voice = "Tingting" if j < 5 else zh_voices[1 + ((i + j) % 2)]
            rate = [175, 190, 205, 220, 185, 200, 215, 195][j]
            vocab = [term] + rng.sample([t for t in ZH_VOCAB_TERMS if t != term], k=rng.randint(2, 4))
            rng.shuffle(vocab)
            queue_synth(f"zh_voc_{i:03d}_{j}", "zh_vocab_train", "Chinese", sent, sent, vocab, voice, rate)

    print(f"[Synth] Synthesizing {len(synth_tasks)} unique audio clips ({len(synth_items)} train examples) with {args.workers} workers...")
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(synthesize_one, synth_tasks):
            done += 1
            if done % 250 == 0 or done == len(synth_tasks):
                print(f"        synthesized {done}/{len(synth_tasks)}")

    train_all = base_train + en_fl_tr + ja_cv_tr + ja_fl_tr + zh_ai_tr + zh_fl_tr + synth_items
    rng.shuffle(train_all)
    eval_all = base_eval + en_fl_ev + ja_cv_ev + ja_fl_ev + zh_ai_ev + zh_fl_ev

    manifest = {
        "scale": "v0.5-global",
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
