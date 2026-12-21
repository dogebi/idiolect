#!/usr/bin/env python3
"""
Build `manifest_v0.4-multi.json` by combining all verified `v0.3` Ko-En samples
with rich, eval-disjoint EN / JA / ZH training data:
  - English: filler removal + self-repair + ITN + technical/proper-noun `vocab=` biasing
  - Japanese: filler removal + self-repair + bidirectional English <-> Katakana `vocab=` biasing
  - Chinese: filler removal + self-repair + Zh-En code-switching `vocab=` biasing
  - Negative distractor controls on clean/repair utterances to prevent vocab hallucination

Usage:
  ./experiments/qwen3-asr-refine/.venv/bin/python training/idiolect-asr/build_multilingual_v04.py
"""

import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from common import format_system_prompt

DATA_DIR = SCRIPT_DIR / "data"
AUDIO_DIR = DATA_DIR / "audio" / "multi_v04"
V03_MANIFEST = DATA_DIR / "manifest_v0.3.json"
OUT_MANIFEST = DATA_DIR / "manifest_v0.4-multi.json"

# Strictly forbidden from training (reserved for `eval_multilingual.py` unseen evaluation)
EVAL_FORBIDDEN_TERMS = {
    "Cloudflare", "Supabase", "PostgreSQL", "Kubernetes", "Idiolect", "GraphQL", "PyTorch", "GitHub",
    "Docker", "React", "TypeScript", "Slack", "Redis", "Notion",
    "ドッカー", "リアクト", "タイプスクリプト", "ギットハブ", "スラック", "クバネティス", "レディス", "ノーション",
}


# ---------------------------------------------------------------------------
# 1. ENGLISH: Self-repair + Fillers + ITN + Technical Vocab (Eval-disjoint)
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
]

EN_VOCAB_TERMS = [
    "Vercel", "Prisma", "Terraform", "Kafka", "Tailwind", "Next.js", "Vite", "Stripe",
    "Figma", "Linear", "Jira", "Xcode", "FastAPI", "SQLite", "WebSocket", "OAuth",
    "Anthropic", "OpenAI", "HuggingFace", "Datadog", "Sentry", "Grafana", "Prometheus",
    "Nginx", "Caddy", "Pydantic", "Uvicorn", "Alembic", "Celery", "RabbitMQ",
    "DuckDB", "ClickHouse", "Snowflake", "BigQuery", "Airflow", "Playwright",
    "Vitest", "Turborepo", "Biome", "Cargo", "Rustup", "SwiftUI", "AppKit", "CoreAudio",
]

EN_VOCAB_TEMPLATES = [
    "We deployed the new preview environment on {term} this morning.",
    "Please check the {term} configuration before merging the branch.",
    "The team migrated our analytics pipeline to {term} last week.",
    "Can you share the {term} documentation link in the channel?",
    "We noticed a latency spike in {term} right after the update.",
    "Make sure {term} is installed locally before running the test suite.",
]


# ---------------------------------------------------------------------------
# 2. JAPANESE: Self-repair + Fillers + Bidirectional EN <-> Katakana Vocab
# ---------------------------------------------------------------------------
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
]

# Bidirectional Japanese vocab pairs: (spoken_katakana, en_form, kata_form)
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
]

JA_VOCAB_TEMPLATES = [
    "{term}の設定ファイルを見直しました。",
    "{term}のログを確認してもらえますか。",
    "新しいプロジェクトでは{term}を採用する予定です。",
    "{term}のバージョンを最新にアップデートしました。",
    "{term}のドキュメントをチームに共有しておきます。",
    "{term}のビルドエラーを修正しました。",
]


# ---------------------------------------------------------------------------
# 3. CHINESE: Self-repair + Fillers + Zh-En Code-Switching Vocab
# ---------------------------------------------------------------------------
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
]

ZH_VOCAB_TERMS = [
    "Vercel", "Prisma", "Terraform", "Kafka", "Tailwind", "Next.js", "Vite", "Stripe",
    "Figma", "Linear", "Jira", "Xcode", "FastAPI", "SQLite", "WebSocket", "OAuth",
    "Datadog", "Sentry", "Grafana", "Prometheus", "Nginx", "Python", "Rust", "Swift",
    "SwiftUI", "MongoDB", "Firebase", "Elasticsearch", "Jenkins", "Playwright",
]

ZH_VOCAB_TEMPLATES = [
    "请帮忙检查一下{term}的配置文件。",
    "我们已经把后端服务迁移到{term}上了。",
    "能不能把{term}的接口文档发到群里？",
    "刚才在{term}的日志里发现了一个超时错误。",
    "新项目准备统一使用{term}来开发。",
    "升级{term}到最新版本之后性能提升很明显。",
]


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

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    en_voices = ["Samantha", "Daniel", "Karen", "Moira"]
    ja_voices = ["Kyoko", "Eddy (일본어(일본))", "Flo (일본어(일본))"]
    zh_voices = ["Tingting", "Meijia", "Eddy (중국어(중국 본토))"]

    new_items: list[dict] = []
    synth_tasks: list[tuple[str, str, int, Path]] = []

    def queue_item(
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
        wp = wav_path or (AUDIO_DIR / f"{item_id}.wav")
        if wav_path is None:
            synth_tasks.append((spoken_text, voice, rate, wp))
        new_items.append({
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

    # ------------------------------------------------------------------
    # A. English self-repair (30 pairs x 4 voice/rate variants = 120)
    # ------------------------------------------------------------------
    for i, (raw_t, clean_t) in enumerate(EN_REPAIR_PAIRS):
        for v_idx in range(4):
            voice = en_voices[(i + v_idx) % len(en_voices)]
            rate = [175, 195, 215, 230][v_idx]
            # 35% negative distractor vocab control
            dist = rng.sample(EN_VOCAB_TERMS, k=rng.randint(2, 4)) if rng.random() < 0.35 else []
            queue_item(
                f"en_repair_{i:03d}_v{v_idx}",
                "en_selfrepair_train",
                "English",
                raw_t,
                clean_t,
                dist,
                voice,
                rate,
            )

    # ------------------------------------------------------------------
    # B. English vocab biasing (44 terms x 5 templates = 220)
    # ------------------------------------------------------------------
    for i, term in enumerate(EN_VOCAB_TERMS):
        chosen_tpls = rng.sample(EN_VOCAB_TEMPLATES, k=5)
        for j, tpl in enumerate(chosen_tpls):
            sent = tpl.format(term=term)
            voice = en_voices[(i + j) % len(en_voices)]
            rate = [180, 195, 210, 225, 190][j]
            distractors = rng.sample([t for t in EN_VOCAB_TERMS if t != term], k=rng.randint(2, 4))
            vocab = [term] + distractors
            rng.shuffle(vocab)
            queue_item(
                f"en_vocab_{i:03d}_{j}",
                "en_vocab_train",
                "English",
                sent,
                sent,
                vocab,
                voice,
                rate,
            )

    # ------------------------------------------------------------------
    # C. Japanese self-repair (24 pairs x 5 voice/rate variants = 120)
    # ------------------------------------------------------------------
    for i, (raw_t, clean_t) in enumerate(JA_REPAIR_PAIRS):
        for v_idx in range(5):
            # Weight Kyoko higher (more natural Japanese prosody)
            voice = "Kyoko" if v_idx < 3 else ja_voices[1 + (v_idx % 2)]
            rate = [175, 195, 215, 185, 205][v_idx]
            dist = rng.sample([en for _, en, _ in JA_VOCAB_PAIRS], k=rng.randint(2, 4)) if rng.random() < 0.35 else []
            queue_item(
                f"ja_repair_{i:03d}_v{v_idx}",
                "ja_selfrepair_train",
                "Japanese",
                raw_t,
                clean_t,
                dist,
                voice,
                rate,
            )

    # ------------------------------------------------------------------
    # D. Japanese bidirectional vocab (30 pairs x 3 templates x 2 scripts = 180)
    #    Same audio trained with BOTH `vocab=English` and `vocab=Katakana`!
    # ------------------------------------------------------------------
    ja_en_pool = [en for _, en, _ in JA_VOCAB_PAIRS]
    ja_kt_pool = [kt for _, _, kt in JA_VOCAB_PAIRS]
    for i, (spoken_kt, en_term, kt_term) in enumerate(JA_VOCAB_PAIRS):
        chosen_tpls = rng.sample(JA_VOCAB_TEMPLATES, k=3)
        for j, tpl in enumerate(chosen_tpls):
            spoken_sent = tpl.format(term=spoken_kt)
            en_sent = tpl.format(term=en_term)
            kt_sent = tpl.format(term=kt_term)
            voice = "Kyoko" if j < 2 else ja_voices[1 + (i % 2)]
            rate = [180, 200, 215][j]
            shared_wav = AUDIO_DIR / f"ja_vocab_audio_{i:03d}_{j}.wav"
            synth_tasks.append((spoken_sent, voice, rate, shared_wav))

            # 1) English script target
            v_en = [en_term] + rng.sample([t for t in ja_en_pool if t != en_term], k=rng.randint(2, 4))
            rng.shuffle(v_en)
            queue_item(
                f"ja_vocab_en_{i:03d}_{j}",
                "ja_vocab_en_train",
                "Japanese",
                spoken_sent,
                en_sent,
                v_en,
                voice,
                rate,
                wav_path=shared_wav,
            )

            # 2) Katakana script target (same audio!)
            v_kt = [kt_term] + rng.sample([t for t in ja_kt_pool if t != kt_term], k=rng.randint(2, 4))
            rng.shuffle(v_kt)
            queue_item(
                f"ja_vocab_kata_{i:03d}_{j}",
                "ja_vocab_kata_train",
                "Japanese",
                spoken_sent,
                kt_sent,
                v_kt,
                voice,
                rate,
                wav_path=shared_wav,
            )

    # ------------------------------------------------------------------
    # E. Chinese self-repair (24 pairs x 5 voice/rate variants = 120)
    # ------------------------------------------------------------------
    for i, (raw_t, clean_t) in enumerate(ZH_REPAIR_PAIRS):
        for v_idx in range(5):
            voice = "Tingting" if v_idx < 3 else zh_voices[1 + (v_idx % 2)]
            rate = [175, 195, 215, 185, 205][v_idx]
            dist = rng.sample(ZH_VOCAB_TERMS, k=rng.randint(2, 4)) if rng.random() < 0.35 else []
            queue_item(
                f"zh_repair_{i:03d}_v{v_idx}",
                "zh_selfrepair_train",
                "Chinese",
                raw_t,
                clean_t,
                dist,
                voice,
                rate,
            )

    # ------------------------------------------------------------------
    # F. Chinese code-switching vocab (30 terms x 5 templates = 150)
    # ------------------------------------------------------------------
    for i, term in enumerate(ZH_VOCAB_TERMS):
        chosen_tpls = rng.sample(ZH_VOCAB_TEMPLATES, k=5)
        for j, tpl in enumerate(chosen_tpls):
            sent = tpl.format(term=term)
            voice = "Tingting" if j < 3 else zh_voices[1 + ((i + j) % 2)]
            rate = [180, 195, 210, 220, 190][j]
            vocab = [term] + rng.sample([t for t in ZH_VOCAB_TERMS if t != term], k=rng.randint(2, 4))
            rng.shuffle(vocab)
            queue_item(
                f"zh_vocab_{i:03d}_{j}",
                "zh_vocab_train",
                "Chinese",
                sent,
                sent,
                vocab,
                voice,
                rate,
            )

    print(f"[Synth] Synthesizing {len(synth_tasks)} unique multilingual audio clips ({len(new_items)} train examples) with {args.workers} workers...")
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in pool.map(synthesize_one, synth_tasks):
            done += 1
            if done % 150 == 0 or done == len(synth_tasks):
                print(f"        synthesized {done}/{len(synth_tasks)}")

    train_all = base_train + new_items
    rng.shuffle(train_all)

    manifest = {
        "scale": "v0.4-multi",
        "counts": {
            "train": len(train_all),
            "eval": len(base_eval),
            "by_source_train": {
                s: sum(1 for x in train_all if x["source"] == s)
                for s in sorted({x["source"] for x in train_all})
            },
            "by_source_eval": {
                s: sum(1 for x in base_eval if x["source"] == s)
                for s in sorted({x["source"] for x in base_eval})
            },
        },
        "train": train_all,
        "eval": base_eval,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done] Wrote {OUT_MANIFEST}")
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
