#!/usr/bin/env python3
"""
Step 1: Build an Eval-Disjoint Multilingual Phoneme-to-Word (P2G) Corpus.

Sources (zero external downloads):
  1. macOS /usr/share/dict/words (English vocabulary, filtered to realistic 3..18-char words)
  2. training/idiolect-asr/data/manifest_v0.6.json (real KO / EN / JA words from 23,822 utterances)
  3. L2 / ASR phonetic noise augmentation (vowel epenthesis, p/f/b/v/r/l/s/z swaps, slight vowel drift)

Strict Eval-Disjointness:
  - All held-out target vocab terms from manifest_v0.6.json["eval"] are excluded from train!
  - Plus a 2,000-word random held-out split across EN / KO / JA for unbiased P2G accuracy metrics.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages" / "idiolect"))
from idiolect.phoneme import to_phonemes

OUT_DIR = Path(__file__).resolve().parent / "data"
MANIFEST_PATH = ROOT / "training" / "idiolect-asr" / "data" / "manifest_v0.6.json"

_EN_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]{2,18}$")
_KO_WORD_RE = re.compile(r"^[가-힣]{2,10}$")
_JA_KATA_RE = re.compile(r"^[\u30a0-\u30ffー]{2,14}$")

_CONFUSIONS = {
    "p": ["b", "p"],
    "b": ["p", "b"],
    "t": ["d", "t"],
    "d": ["t", "d"],
    "k": ["g", "k"],
    "g": ["k", "g"],
    "r": ["l", "r"],
    "l": ["r", "l"],
    "s": ["j", "s", "c"],
    "j": ["s", "j"],
    "a": ["e", "o", "a"],
    "e": ["i", "a", "e"],
    "i": ["e", "u", "i"],
    "o": ["u", "a", "o"],
    "u": ["o", "i", "u"],
}


def perturb_phonemes(ph: str, rng: np.random.Generator) -> str:
    """Simulate realistic L2 accent & noisy phoneme-recognizer drift."""
    chars = list(ph)
    out: list[str] = []
    for ch in chars:
        r = rng.random()
        # 12% articulatory confusion
        if r < 0.12 and ch in _CONFUSIONS:
            alts = _CONFUSIONS[ch]
            out.append(alts[int(rng.integers(0, len(alts)))])
        else:
            out.append(ch)
        # 8% epenthetic vowel insertion after consonant (e.g. Korean/Japanese loanword habit)
        if ch not in "aeiou" and rng.random() < 0.08:
            out.append("u" if rng.random() < 0.7 else "i")
    res = "".join(out)
    # 5% drop one epenthetic vowel
    if len(res) > 4 and rng.random() < 0.05:
        v_pos = [i for i, c in enumerate(res) if c in "ui"]
        if v_pos:
            idx = v_pos[int(rng.integers(0, len(v_pos)))]
            res = res[:idx] + res[idx + 1 :]
    return res[:28]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. Collect strict held-out blocklist from v0.6 eval vocab so we test TRUE zero-shot P2G
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    eval_blocklist: set[str] = set()
    eval_showcase: list[dict] = []
    for item in manifest["eval"]:
        for v in item.get("vocab", []):
            lv = v.strip().lower()
            if lv:
                eval_blocklist.add(lv)
    # Add classic unseen tech showcase terms to strict holdout
    for w, lang in [
        ("Supabase", "en"), ("Kubernetes", "en"), ("Cloudflare", "en"), ("FastAPI", "en"),
        ("Anthropic", "en"), ("Idiolect", "en"), ("LangChain", "en"), ("Zustand", "en"),
        ("PostgreSQL", "en"), ("Docker", "en"),
        ("수파베이스", "ko"), ("쿠버네티스", "ko"), ("클라우드플레어", "ko"), ("앤트로픽", "ko"),
        ("도커", "ko"), ("ドッカー", "ja"), ("クバネティス", "ja"), ("リアクト", "ja"),
    ]:
        eval_blocklist.add(w.lower())
        ph = to_phonemes(w)
        if ph:
            eval_showcase.append({"word": w, "lang": lang, "phonemes": ph})

    # 2. Gather real multilingual vocabulary from manifest_v0.6 train + /usr/share/dict/words
    word_counts: dict[tuple[str, str], int] = Counter()

    for item in manifest["train"]:
        text = item.get("clean_text", "")
        for tok in re.findall(r"[A-Za-z][A-Za-z0-9]{2,18}|[가-힣]{2,10}|[\u30a0-\u30ffー]{2,14}", text):
            if tok.lower() in eval_blocklist:
                continue
            if _EN_WORD_RE.match(tok):
                word_counts[(tok, "en")] += 1
            elif _KO_WORD_RE.match(tok):
                word_counts[(tok, "ko")] += 1
            elif _JA_KATA_RE.match(tok):
                word_counts[(tok, "ja")] += 1

    # Add English dictionary words (common lowercase + capitalized proper nouns)
    dict_path = Path("/usr/share/dict/words")
    if dict_path.exists():
        dict_words = []
        for line in dict_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            w = line.strip()
            if _EN_WORD_RE.match(w) and 3 <= len(w) <= 14 and w.lower() not in eval_blocklist:
                dict_words.append(w)
        rng.shuffle(dict_words)
        for w in dict_words[:25000]:
            word_counts[(w, "en")] += 1

    # Cap per language for balanced multilingual P2G training
    by_lang: dict[str, list[tuple[str, int]]] = {"en": [], "ko": [], "ja": []}
    for (w, lang), cnt in word_counts.items():
        if lang in by_lang:
            by_lang[lang].append((w, cnt))

    selected: list[tuple[str, str]] = []
    caps = {"en": 22000, "ko": 16000, "ja": 5000}
    for lang, items in by_lang.items():
        # Prefer higher-frequency real words first, then random fill
        items.sort(key=lambda x: -x[1])
        for w, _ in items[: caps[lang]]:
            selected.append((w, lang))

    rng.shuffle(selected)

    # Split 1,500 random held-out eval words (zero overlap with train!)
    eval_pairs = []
    train_pairs = []
    eval_quota = {"en": 600, "ko": 600, "ja": 300}
    eval_seen = {"en": 0, "ko": 0, "ja": 0}

    for w, lang in selected:
        ph = to_phonemes(w)
        if not ph or len(ph) < 2 or len(ph) > 26:
            continue
        if eval_seen[lang] < eval_quota[lang]:
            eval_pairs.append({"word": w, "lang": lang, "phonemes": ph})
            eval_seen[lang] += 1
        else:
            # Clean phoneme pair + 1 noisy L2 variant
            train_pairs.append({"word": w, "lang": lang, "phonemes": ph})
            noisy = perturb_phonemes(ph, rng)
            if noisy and noisy != ph:
                train_pairs.append({"word": w, "lang": lang, "phonemes": noisy})

    rng.shuffle(train_pairs)

    out_path = OUT_DIR / "p2g_corpus.json"
    out_path.write_text(
        json.dumps(
            {
                "train": train_pairs,
                "eval": eval_pairs,
                "showcase": eval_showcase,
                "stats": {
                    "train_total": len(train_pairs),
                    "eval_total": len(eval_pairs),
                    "eval_by_lang": eval_seen,
                    "showcase_total": len(eval_showcase),
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[P2G Corpus] Built {out_path}")
    print(f"  train={len(train_pairs):,} | eval={len(eval_pairs):,} ({eval_seen}) | showcase={len(eval_showcase)}")
    for ex in train_pairs[:6]:
        print(f"  sample: <{ex['lang']}> /{ex['phonemes']}/ -> {ex['word']}")


if __name__ == "__main__":
    main()
