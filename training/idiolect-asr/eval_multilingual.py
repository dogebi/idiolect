#!/usr/bin/env python3
"""
Fixed Multilingual Held-Out Benchmark (EN / JA / ZH) for Idiolect-ASR.

Measures whether a single 0.6B model can absorb multilingual `mode=clean`
(filler removal + self-repair) and `vocab=` script/term biasing without
forgetting across languages.

Usage:
  ./experiments/qwen3-asr-refine/.venv/bin/python training/idiolect-asr/eval_multilingual.py
  ./experiments/qwen3-asr-refine/.venv/bin/python training/idiolect-asr/eval_multilingual.py --models stock v0.3 /path/to/multi-v0.4
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import mlx.core as mx
from mlx_audio.stt import load as load_stt

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import DEFAULT_MODEL_ID, format_system_prompt

DATA_DIR = SCRIPT_DIR / "data"
AUDIO_DIR = DATA_DIR / "audio" / "eval_multi"
MANIFEST_PATH = DATA_DIR / "eval_multilingual.jsonl"
REPORT_PATH = DATA_DIR / "eval_multilingual_report.json"

V03_LOCAL_PATH = SCRIPT_DIR / "export" / "idiolect-asr-0.6b-koen-v0.3-8bit"


# ---------------------------------------------------------------------------
# Held-out Multilingual Eval Cases (NEVER use these sentences in training!)
# ---------------------------------------------------------------------------
EN_CLEAN_CASES = [
    (
        "Um, let's schedule the design review for Tuesday, actually no, make it Wednesday at 2 PM.",
        "Let's schedule the design review for Wednesday at 2 PM.",
        "Samantha",
    ),
    (
        "Uh, I think we should, you know, deploy the hotfix before the weekend.",
        "I think we should deploy the hotfix before the weekend.",
        "Daniel",
    ),
    (
        "So, um, send the invoice to Sarah, wait no, send it to Marcus instead.",
        "Send the invoice to Marcus instead.",
        "Samantha",
    ),
    (
        "Well, uh, the latency dropped from fifty milliseconds to, uh, twelve milliseconds.",
        "The latency dropped from 50 milliseconds to 12 milliseconds.",
        "Daniel",
    ),
    (
        "Can you, um, double check the staging logs and, uh, ping me when it's ready?",
        "Can you double check the staging logs and ping me when it's ready?",
        "Samantha",
    ),
    (
        "I ordered three, no wait, four monitors for the new office.",
        "I ordered four monitors for the new office.",
        "Daniel",
    ),
    (
        "Um, basically, we need to refactor the auth middleware before launching version two.",
        "Basically, we need to refactor the auth middleware before launching version two.",
        "Samantha",
    ),
    (
        "Uh, let's meet at the coffee shop, actually let's just do a quick Zoom call.",
        "Let's just do a quick Zoom call.",
        "Daniel",
    ),
]

EN_VOCAB_CASES = [
    ("We migrated the backend from Heroku to Cloudflare Workers yesterday.", "Cloudflare", "Samantha"),
    ("Please check the Supabase row level security policies before shipping.", "Supabase", "Daniel"),
    ("The FastAPI service talks directly to PostgreSQL over a pooled connection.", "PostgreSQL", "Samantha"),
    ("We run our Kubernetes clusters across three availability zones.", "Kubernetes", "Daniel"),
    ("Idiolect learns your personal vocabulary completely offline on Mac.", "Idiolect", "Samantha"),
    ("Let's switch the GraphQL schema generator to use strict TypeScript types.", "GraphQL", "Daniel"),
    ("The PyTorch checkpoint was quantized to 8-bit MLX format.", "PyTorch", "Samantha"),
    ("Open a pull request on GitHub and tag the release pipeline.", "GitHub", "Daniel"),
]

JA_CLEAN_CASES = [
    (
        "えーと、明日のミーティングは3時、いや、4時に変更してください。",
        "明日のミーティングは4時に変更してください。",
        "Kyoko",
    ),
    (
        "あのー、来週のリリースまでに、えーと、テストを全部終わらせましょう。",
        "来週のリリースまでにテストを全部終わらせましょう。",
        "Kyoko",
    ),
    (
        "えっと、資料はメールじゃなくて、スラックで送ってもらえますか。",
        "資料はスラックで送ってもらえますか。",
        "Kyoko",
    ),
    (
        "あのー、今日のデプロイは問題なく完了しました。",
        "今日のデプロイは問題なく完了しました。",
        "Kyoko",
    ),
    (
        "えーと、チケットは3枚、じゃなくて5枚予約しておきました。",
        "チケットは5枚予約しておきました。",
        "Kyoko",
    ),
    (
        "まあ、えーと、まずはローカル環境で再現するか確認してみます。",
        "まずはローカル環境で再現するか確認してみます。",
        "Kyoko",
    ),
    (
        "えっと、デザインレビューは月曜日、いや火曜日の午後にしましょう。",
        "デザインレビューは火曜日の午後にしましょう。",
        "Kyoko",
    ),
    (
        "あのー、ログを確認したところ、タイムアウトが原因でした。",
        "ログを確認したところ、タイムアウトが原因でした。",
        "Kyoko",
    ),
]

# Bidirectional JA vocab= biasing: SAME audio, two opposite vocab prompts (English vs Katakana)
JA_VOCAB_PAIRS = [
    ("ドッカーのコンテナを再起動してください。", "Docker", "ドッカー", "Dockerのコンテナを再起動してください。", "ドッカーのコンテナを再起動してください。"),
    ("リアクトのコンポーネントを整理しました。", "React", "リアクト", "Reactのコンポーネントを整理しました。", "リアクトのコンポーネントを整理しました。"),
    ("タイプスクリプトの型エラーを修正しました。", "TypeScript", "タイプスクリプト", "TypeScriptの型エラーを修正しました。", "タイプスクリプトの型エラーを修正しました。"),
    ("ギットハブにプルリクエストを出しました。", "GitHub", "ギットハブ", "GitHubにプルリクエストを出しました。", "ギットハブにプルリクエストを出しました。"),
    ("スラックのチャンネルに共有しておきます。", "Slack", "スラック", "Slackのチャンネルに共有しておきます。", "スラックのチャンネルに共有しておきます。"),
    ("クバネティスの設定ファイルを更新しました。", "Kubernetes", "クバネティス", "Kubernetesの設定ファイルを更新しました。", "クバネティスの設定ファイルを更新しました。"),
    ("レディスのキャッシュをクリアしてください。", "Redis", "レディス", "Redisのキャッシュをクリアしてください。", "レディスのキャッシュをクリアしてください。"),
    ("ノーションの議事録にまとめておきました。", "Notion", "ノーション", "Notionの議事録にまとめておきました。", "ノーションの議事録にまとめておきます。"),
]
# Fix last clean_kata verb typo cleanly
JA_VOCAB_PAIRS[-1] = (
    "ノーションの議事録にまとめておきました。",
    "Notion",
    "ノーション",
    "Notionの議事録にまとめておきました。",
    "ノーションの議事録にまとめておきました。",
)

ZH_CLEAN_CASES = [
    (
        "那个，明天的会议改到三点，不对，改到下午四点吧。",
        "明天的会议改到下午四点吧。",
        "Tingting",
    ),
    (
        "呃，我觉得我们应该在周五之前把测试全部跑完。",
        "我觉得我们应该在周五之前把测试全部跑完。",
        "Tingting",
    ),
    (
        "那个，文档不要发邮件了，直接发到群里就行。",
        "文档直接发到群里就行。",
        "Tingting",
    ),
    (
        "嗯，今天的线上发布已经顺利完成了。",
        "今天的线上发布已经顺利完成了。",
        "Tingting",
    ),
    (
        "那个，我订了三张，不对，五张高铁票。",
        "我订了五张高铁票。",
        "Tingting",
    ),
    (
        "呃，先在本地环境复现一下这个问题吧。",
        "先在本地环境复现一下这个问题吧。",
        "Tingting",
    ),
    (
        "那个，接口响应时间从两百毫秒降到了三十毫秒。",
        "接口响应时间从两百毫秒降到了三十毫秒。",
        "Tingting",
    ),
    (
        "嗯，麻烦帮我检查一下最新的服务器日志。",
        "麻烦帮我检查一下最新的服务器日志。",
        "Tingting",
    ),
]

ZH_VOCAB_CASES = [
    ("请重启一下Docker容器并查看日志。", "Docker", "Tingting"),
    ("我已经把代码提交到GitHub并提了PR。", "GitHub", "Tingting"),
    ("前端页面是用React和TypeScript写的。", "TypeScript", "Tingting"),
    ("数据库迁移到PostgreSQL之后快了很多。", "PostgreSQL", "Tingting"),
    ("我们用Kubernetes来管理生产环境的服务。", "Kubernetes", "Tingting"),
    ("请把Redis缓存清理一下再重新测试。", "Redis", "Tingting"),
    ("会议纪要我已经整理到Notion里面了。", "Notion", "Tingting"),
    ("这个接口是通过GraphQL来查询数据的。", "GraphQL", "Tingting"),
]


# ---------------------------------------------------------------------------
# Multilingual Metrics
# ---------------------------------------------------------------------------
FILLER_PATTERNS = {
    "English": re.compile(r"\b(uh|um|uhm|er|erm|you know)\b", re.IGNORECASE),
    "Japanese": re.compile(r"(えーと|えっと|あのー|あのう|えーっと|まあ、)"),
    "Chinese": re.compile(r"(^|[，。,\s])(那个|呃|嗯|就是说)([，。,\s]|$)"),
}


def has_filler_multi(text: str, language: str) -> bool:
    pat = FILLER_PATTERNS.get(language)
    return bool(pat and pat.search(text))


def normalize_units(text: str, language: str) -> list[str]:
    text = text.lower().strip()
    # Strip punctuation/symbols across Latin + CJK
    text = re.sub(r"[^\w\s\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", "", text)
    if language in ("Japanese", "Chinese", "Korean"):
        # Character-level for CJK, while keeping ASCII words as characters too for uniform CER
        return list(re.sub(r"\s+", "", text))
    return text.split()


def levenshtein(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def error_rate_multi(ref: str, hyp: str, language: str) -> float:
    r = normalize_units(ref, language)
    h = normalize_units(hyp, language)
    if not r:
        return 0.0 if not h else 1.0
    return levenshtein(r, h) / len(r)


# ---------------------------------------------------------------------------
# Audio Synthesis via macOS `say` (16 kHz mono WAV)
# ---------------------------------------------------------------------------
def synthesize_wav(text: str, voice: str, out_wav: Path, rate: int = 185) -> Path:
    if out_wav.exists() and out_wav.stat().st_size > 1000:
        return out_wav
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
    return out_wav


def build_eval_manifest(rebuild: bool = False) -> list[dict]:
    if MANIFEST_PATH.exists() and not rebuild:
        items = [json.loads(line) for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
        if items and all(Path(it["audio_path"]).exists() for it in items):
            return items

    print("[Dataset] Generating fixed EN / JA / ZH held-out eval audio...")
    items: list[dict] = []

    # 1. EN clean / self-repair
    for i, (spoken, clean, voice) in enumerate(EN_CLEAN_CASES):
        wav = synthesize_wav(spoken, voice, AUDIO_DIR / f"en_clean_{i:02d}.wav", rate=185)
        items.append({
            "id": f"en_clean_{i:02d}",
            "source": "en_clean_selfrepair",
            "language": "English",
            "audio_path": str(wav),
            "raw_text": spoken,
            "clean_text": clean,
            "system_prompt": format_system_prompt("clean"),
            "target_vocab": None,
        })

    # 2. EN vocab biasing
    for i, (spoken, term, voice) in enumerate(EN_VOCAB_CASES):
        wav = synthesize_wav(spoken, voice, AUDIO_DIR / f"en_vocab_{i:02d}.wav", rate=185)
        items.append({
            "id": f"en_vocab_{i:02d}",
            "source": "en_vocab_bias",
            "language": "English",
            "audio_path": str(wav),
            "raw_text": spoken,
            "clean_text": spoken,
            "system_prompt": format_system_prompt("clean", vocab=[term]),
            "target_vocab": term,
        })

    # 3. JA clean / self-repair
    for i, (spoken, clean, voice) in enumerate(JA_CLEAN_CASES):
        wav = synthesize_wav(spoken, voice, AUDIO_DIR / f"ja_clean_{i:02d}.wav", rate=190)
        items.append({
            "id": f"ja_clean_{i:02d}",
            "source": "ja_clean_selfrepair",
            "language": "Japanese",
            "audio_path": str(wav),
            "raw_text": spoken,
            "clean_text": clean,
            "system_prompt": format_system_prompt("clean"),
            "target_vocab": None,
        })

    # 4 & 5. JA bidirectional vocab biasing (same audio, EN vs Katakana prompt)
    for i, (spoken, en_term, kata_term, clean_en, clean_kata) in enumerate(JA_VOCAB_PAIRS):
        wav = synthesize_wav(spoken, "Kyoko", AUDIO_DIR / f"ja_vocab_{i:02d}.wav", rate=190)
        items.append({
            "id": f"ja_vocab_en_{i:02d}",
            "source": "ja_vocab_en",
            "language": "Japanese",
            "audio_path": str(wav),
            "raw_text": spoken,
            "clean_text": clean_en,
            "system_prompt": format_system_prompt("clean", vocab=[en_term]),
            "target_vocab": en_term,
        })
        items.append({
            "id": f"ja_vocab_kata_{i:02d}",
            "source": "ja_vocab_kata",
            "language": "Japanese",
            "audio_path": str(wav),
            "raw_text": spoken,
            "clean_text": clean_kata,
            "system_prompt": format_system_prompt("clean", vocab=[kata_term]),
            "target_vocab": kata_term,
        })

    # 6. ZH clean / self-repair
    for i, (spoken, clean, voice) in enumerate(ZH_CLEAN_CASES):
        wav = synthesize_wav(spoken, voice, AUDIO_DIR / f"zh_clean_{i:02d}.wav", rate=190)
        items.append({
            "id": f"zh_clean_{i:02d}",
            "source": "zh_clean_selfrepair",
            "language": "Chinese",
            "audio_path": str(wav),
            "raw_text": spoken,
            "clean_text": clean,
            "system_prompt": format_system_prompt("clean"),
            "target_vocab": None,
        })

    # 7. ZH vocab biasing (code-switching)
    for i, (spoken, term, voice) in enumerate(ZH_VOCAB_CASES):
        wav = synthesize_wav(spoken, voice, AUDIO_DIR / f"zh_vocab_{i:02d}.wav", rate=190)
        items.append({
            "id": f"zh_vocab_{i:02d}",
            "source": "zh_vocab_en",
            "language": "Chinese",
            "audio_path": str(wav),
            "raw_text": spoken,
            "clean_text": spoken,
            "system_prompt": format_system_prompt("clean", vocab=[term]),
            "target_vocab": term,
        })

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"[Dataset] Wrote {len(items)} multilingual eval items -> {MANIFEST_PATH}")
    return items


# ---------------------------------------------------------------------------
# Evaluation Runner
# ---------------------------------------------------------------------------
def resolve_model_spec(spec: str) -> tuple[str, str]:
    if spec == "stock":
        return ("stock_qwen3_0.6b", DEFAULT_MODEL_ID)
    if spec == "v0.3":
        return ("idiolect_v0.3_koen", str(V03_LOCAL_PATH))
    return (Path(spec).name, spec)


def evaluate_model(label: str, model_id_or_path: str, items: list[dict]) -> dict:
    print(f"\n{'=' * 72}")
    print(f"[Eval:{label}] Loading {model_id_or_path}...")
    t_load = time.perf_counter()
    model = load_stt(model_id_or_path)
    print(f"[Eval:{label}] Loaded in {time.perf_counter() - t_load:.1f}s. Running {len(items)} samples...")

    records = []
    for it in items:
        t0 = time.perf_counter()
        out = model.generate(
            it["audio_path"],
            language=it["language"],
            system_prompt=it.get("system_prompt") or None,
            temperature=0.0,
            verbose=False,
        )
        ms = (time.perf_counter() - t0) * 1000.0
        pred = (out.text if hasattr(out, "text") else str(out)).strip()
        err = error_rate_multi(it["clean_text"], pred, it["language"])
        vocab_hit = None
        if it.get("target_vocab"):
            vocab_hit = it["target_vocab"].lower() in pred.lower()

        records.append({
            "id": it["id"],
            "source": it["source"],
            "language": it["language"],
            "raw_text": it["raw_text"],
            "clean_text": it["clean_text"],
            "pred": pred,
            "clean_err": round(err, 4),
            "filler_left": has_filler_multi(pred, it["language"]),
            "vocab_hit": vocab_hit,
            "latency_ms": round(ms, 1),
        })

    by_source = {}
    for src in sorted({r["source"] for r in records}):
        sub = [r for r in records if r["source"] == src]
        entry = {
            "count": len(sub),
            "avg_clean_err": round(sum(r["clean_err"] for r in sub) / len(sub), 4),
            "filler_rate": round(sum(1 for r in sub if r["filler_left"]) / len(sub), 4),
            "avg_ms": round(sum(r["latency_ms"] for r in sub) / len(sub), 1),
        }
        vh = [r["vocab_hit"] for r in sub if r["vocab_hit"] is not None]
        if vh:
            entry["vocab_hit"] = f"{sum(vh)}/{len(vh)} ({100.0 * sum(vh) / len(vh):.1f}%)"
        by_source[src] = entry
        print(f"  {src:22s} -> {entry}")

    # Release MLX cache before next model
    del model
    mx.clear_cache()
    return {"label": label, "model": model_id_or_path, "by_source": by_source, "records": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["stock", "v0.3"])
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()

    items = build_eval_manifest(rebuild=args.rebuild)
    results = []
    for spec in args.models:
        label, path = resolve_model_spec(spec)
        results.append(evaluate_model(label, path, items))

    REPORT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] Saved detailed report -> {REPORT_PATH}")

    # Print quick side-by-side sample spot check
    if len(results) >= 2:
        print("\n--- Spot Check Samples (Stock vs v0.3) ---")
        r0 = {r["id"]: r for r in results[0]["records"]}
        r1 = {r["id"]: r for r in results[1]["records"]}
        sample_ids = [
            "en_clean_00", "en_vocab_04",
            "ja_clean_00", "ja_vocab_en_00", "ja_vocab_kata_00",
            "zh_clean_00", "zh_vocab_00",
        ]
        for sid in sample_ids:
            if sid in r0 and sid in r1:
                print(f"\n[{sid}]")
                print(f"  REF  : {r0[sid]['clean_text']}")
                print(f"  STOCK: {r0[sid]['pred']}")
                print(f"  V0.3 : {r1[sid]['pred']}")


if __name__ == "__main__":
    main()
