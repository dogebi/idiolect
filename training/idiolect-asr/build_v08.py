#!/usr/bin/env python3
"""
Build Idiolect-ASR v0.8 Warm-Start Precision SFT Manifest (`manifest_v0.8.json`).

Fixes the two regressions diagnosed in v0.7:
  1. High-SNR `vocab=` distribution (~80%+ positive trust when `vocab=` is present):
       - Core code-switching & vocab copy sources (`koen_vocab_*`, `koen_multi_*`,
         `hard_negative_rag_train`) are 3x upsampled and NEVER overwritten with
         distractor-only lists.
       - Multilingual vocab sources (`en/ja/zh_vocab_*`), liaison repair, and ITN
         are 2x upsampled with gold terms preserved.
       - General speech sources use strict 65% no-vocab / 27% gold+(0..1) hard-neg /
         8% distractor-only (down from 30% in v0.7).
  2. Clean, surgical `mode=verbatim` switch (~5% of dataset, vs 15% in v0.7):
       - Drawn ONLY from genuine filler/stutter sources (`ksponspeech_ko*`,
         `disfluency_en*`, `hf_en_earnings22`, `hf_en_ami`, `ja_cv*`) where
         punctuation/space-normalized `raw_text` strictly contains extra spoken
         filler/stutter tokens compared to `clean_text`.
       - Excludes `*_selfrepair_train` (meaning-altering self-repairs) and
         punctuation/spacing-only diffs (`zeroth_ko_anchor`, `zh_aishell_*`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages" / "idiolect"))
from idiolect.phoneme import to_phonemes, weighted_phoneme_similarity
from idiolect.recommender import extract_memory_terms

DATA_DIR = ROOT / "training" / "idiolect-asr" / "data"
BASE_MANIFEST = DATA_DIR / "manifest_v0.6.json"
EXTRA_JSONL = DATA_DIR / "hf_v07_extra.jsonl"
OUT_MANIFEST = DATA_DIR / "manifest_v0.8.json"

# Protected high-trust vocab copy sources (3x upsample, gold always preserved)
_UPSAMPLE_3X_VOCAB_SOURCES = frozenset({
    "koen_vocab_en_train",
    "koen_vocab_ko_train",
    "koen_multi_train",
    "hard_negative_rag_train",
})

# Protected multilingual vocab + Korean precision sources (2x upsample)
_UPSAMPLE_2X_SOURCES = frozenset({
    "en_vocab_train",
    "ja_vocab_en_train",
    "ja_vocab_kata_train",
    "zh_vocab_train",
    "ko_liaison_repair_train",
    "ko_itn_train",
})

# Only genuine filler/stutter sources are eligible for `mode=verbatim` pairs
_VERBATIM_ELIGIBLE_PREFIXES = (
    "ksponspeech_ko",
    "disfluency_en",
    "hf_en_earnings22",
    "hf_en_ami",
    "ja_cv",
)

_NORM_RE = re.compile(r"[\s,.;:?!…\"'()\[\]~·\-]+")


def clean_english_disfluency(text: str) -> str:
    """Remove spoken fillers (uh, um, er, ah, hmm) and immediate 1-word stutters."""
    s = (text or "").strip()
    if not s:
        return s
    s = re.sub(r"(?i)(?:,\s*)?\b(?:uh+|um+|er+|ah+|hmm+|mm+)\b(?:,\s*|\s+)?", " ", s)
    for _ in range(2):
        s = re.sub(r"(?i)\b([A-Za-z']{1,16})(?:,\s*|\s+)\1\b", r"\1", s)
    s = re.sub(r"\s+([,.;?!])", r"\1", s)
    s = re.sub(r"^[,;\s]+", "", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s and s[0].islower() and text[0].isupper():
        s = s[0].upper() + s[1:]
    return s


def is_genuine_filler_diff(raw_text: str, clean_text: str) -> bool:
    """True only when raw_text has real extra spoken filler/stutter tokens (not just punctuation/spacing)."""
    r_norm = _NORM_RE.sub("", (raw_text or "").lower())
    c_norm = _NORM_RE.sub("", (clean_text or "").lower())
    if not r_norm or not c_norm or r_norm == c_norm:
        return False
    # Genuine filler removal makes clean shorter than raw by 1..24 normalized chars
    diff = len(r_norm) - len(c_norm)
    return 1 <= diff <= 24


def build_phoneme_neighbors(all_terms: list[str], max_k: int = 6) -> dict[str, list[str]]:
    uniq = list(dict.fromkeys(t.strip() for t in all_terms if t and len(t.strip()) >= 2))
    ph_pairs = [(t, to_phonemes(t)) for t in uniq]
    ph_pairs = [(t, ph) for t, ph in ph_pairs if len(ph) >= 3]
    buckets: dict[str, list[tuple[str, str]]] = {}
    for t, ph in ph_pairs:
        buckets.setdefault(ph[0], []).append((t, ph))

    neighbors: dict[str, list[str]] = {}
    for t, ph in ph_pairs:
        tl = t.lower()
        scored = []
        for ct, cph in buckets.get(ph[0], []):
            if ct.lower() == tl or abs(len(cph) - len(ph)) > 4:
                continue
            sim = weighted_phoneme_similarity(ph, cph)
            if 0.52 <= sim <= 0.88:
                scored.append((sim, ct))
        if scored:
            scored.sort(key=lambda x: -x[0])
            neighbors[tl] = [ct for _, ct in scored[:max_k]]
    return neighbors


def format_sys_prompt(mode: str, vocab: list[str], style: str = "", ctx: str = "") -> str:
    parts = [f"mode={mode or 'clean'}"]
    if style == "casual":
        parts.append("style=casual")
    cleaned = [v.strip() for v in vocab if v and v.strip()]
    if cleaned:
        parts.append("vocab=" + ", ".join(cleaned[:6]))
    if ctx:
        parts.append("ctx=" + ctx[:80])
    return " | ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=BASE_MANIFEST)
    ap.add_argument("--extra-jsonl", type=Path, default=EXTRA_JSONL)
    ap.add_argument("--out", type=Path, default=OUT_MANIFEST)
    ap.add_argument("--general-keep", type=float, default=1.0, help="Subsample ratio for general v0.6 replay items (e.g. 0.6 for faster warm-start)")
    ap.add_argument("--no-verbatim", action="store_true", help="Disable mode=verbatim completely (pure mode=clean model)")
    ap.add_argument("--no-extra", action="store_true", help="Skip HF extra JSONL and keep pure v0.6 base distribution")
    ap.add_argument("--upsample-core", type=int, default=3, help="Upsample factor for core Ko-En vocab/hard-neg sources")
    ap.add_argument("--seed", type=int, default=48)
    args = ap.parse_args()

    manifest = json.loads(args.base.read_text(encoding="utf-8"))
    base_train = list(manifest["train"])
    eval_items = list(manifest["eval"])

    # 1. Load HF real-speech extra samples & clean English verbatim fillers
    extra_items = []
    cleaned_hf_fillers = 0
    if not args.no_extra and args.extra_jsonl and args.extra_jsonl.exists():
        for idx, line in enumerate(args.extra_jsonl.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            ap_path = Path(row["audio_path"])
            raw_txt = (row.get("raw_text") or row.get("clean_text") or row.get("text") or "").strip()
            if not ap_path.exists() or not raw_txt:
                continue
            lang = row.get("language", "Korean")
            src = row.get("source", "hf_extra")
            clean_txt = clean_english_disfluency(raw_txt) if lang == "English" else raw_txt
            if len(clean_txt) < 4:
                clean_txt = raw_txt
            if is_genuine_filler_diff(raw_txt, clean_txt):
                cleaned_hf_fillers += 1
            extra_items.append({
                "id": row.get("id", f"extra_{idx:06d}"),
                "source": src,
                "audio_path": str(ap_path),
                "language": lang,
                "raw_text": raw_txt,
                "clean_text": clean_txt,
                "vocab": row.get("vocab", []),
                "system_prompt": "mode=clean",
            })
        print(f"[v0.8] Loaded {len(extra_items):,} HF extra samples ({cleaned_hf_fillers:,} genuine EN filler->clean pairs)")

    all_base = base_train + extra_items

    # 2. Build corpus vocab pool & phoneme hard-negative index
    term_pool: list[str] = []
    for item in all_base:
        for v in item.get("vocab", []):
            if v and len(v.strip()) >= 2:
                term_pool.append(v.strip())
        for t in extract_memory_terms(item["clean_text"], max_terms=3, min_ko_len=2):
            term_pool.append(t)
    uniq_pool = list(dict.fromkeys(term_pool))
    neighbors = build_phoneme_neighbors(uniq_pool, max_k=6)
    print(f"[v0.8] Vocab pool: {len(uniq_pool):,} terms | phoneme neighbors: {len(neighbors):,}")

    # 3. Controlled upsampling of core differentiators
    sub_rng = np.random.default_rng(args.seed + 7)
    expanded: list[tuple[dict, int]] = []  # (item, copy_idx)
    for item in all_base:
        src = item.get("source", "")
        if src in _UPSAMPLE_3X_VOCAB_SOURCES:
            for ci in range(args.upsample_core):
                expanded.append((item, ci))
        elif src in _UPSAMPLE_2X_SOURCES:
            for ci in range(min(2, args.upsample_core)):
                expanded.append((item, ci))
        elif src.startswith("hf_") or args.general_keep >= 1.0 or float(sub_rng.random()) < args.general_keep:
            expanded.append((item, 0))
    print(f"[v0.8] After targeted upsampling (general_keep={args.general_keep}): {len(expanded):,} clean candidates")

    rng = np.random.default_rng(args.seed)
    final_train: list[dict] = []
    buckets = Counter()

    def sample_hard_negs(gold: list[str], clean_low: str, k: int) -> list[str]:
        hns: list[str] = []
        for gt in gold:
            for cand in neighbors.get(gt.lower(), []):
                if cand.lower() not in clean_low and cand not in hns and cand not in gold:
                    hns.append(cand)
                    if len(hns) >= k:
                        return hns
        while len(hns) < k:
            rc = uniq_pool[int(rng.integers(0, len(uniq_pool)))]
            if rc.lower() not in clean_low and rc not in hns and rc not in gold:
                hns.append(rc)
        return hns

    for item, copy_idx in expanded:
        new_item = dict(item)
        if copy_idx > 0:
            new_item["id"] = f"{item['id']}_up{copy_idx + 1}"

        src = item.get("source", "")
        orig_sp = item.get("system_prompt") or "mode=clean"
        clean_text = item["clean_text"]
        clean_low = clean_text.lower()

        # Preserve special modes/styles/ctx untouched
        if ("style=casual" in orig_sp) or ("ctx=" in orig_sp) or ("mode=structured" in orig_sp):
            final_train.append(new_item)
            buckets["preserved_special"] += 1
            continue

        existing_vocab = [v.strip() for v in item.get("vocab", []) if v and v.strip()]
        gold_terms = [v for v in existing_vocab if v.lower() in clean_low]
        if not gold_terms:
            gold_terms = extract_memory_terms(clean_text, max_terms=2, min_ko_len=2)

        # A. Protected high-trust vocab copy sources (NEVER distractor-only!)
        if src in _UPSAMPLE_3X_VOCAB_SOURCES or src in {
            "en_vocab_train", "ja_vocab_en_train", "ja_vocab_kata_train", "zh_vocab_train"
        }:
            if copy_idx == 0 and existing_vocab:
                # Keep original curated vocab intact on first copy
                vocab = list(existing_vocab[:5])
            else:
                # Fresh high-SNR remix: gold + 0..2 hard negatives
                picked = list(gold_terms[:2]) if gold_terms else list(existing_vocab[:2])
                n_hn = int(rng.integers(0, 3))
                hns = sample_hard_negs(picked, clean_low, n_hn) if n_hn > 0 else []
                vocab = picked + hns
                rng.shuffle(vocab)
            new_item["vocab"] = vocab
            new_item["system_prompt"] = format_sys_prompt("clean", vocab)
            final_train.append(new_item)
            buckets["protected_high_trust_vocab"] += 1
            continue

        # B. General speech sources: 65% no-vocab / 27% high-SNR pos+(0..1)hn / 8% distractor-only
        r = float(rng.random())
        if r < 0.65:
            new_item["vocab"] = []
            new_item["system_prompt"] = "mode=clean"
            buckets["clean_no_vocab"] += 1
        elif r < 0.92 and gold_terms:
            picked = list(gold_terms[:2])
            n_hn = 1 if rng.random() < 0.65 else 0
            hns = sample_hard_negs(picked, clean_low, n_hn) if n_hn > 0 else []
            vocab = picked + hns
            rng.shuffle(vocab)
            new_item["vocab"] = vocab
            new_item["system_prompt"] = format_sys_prompt("clean", vocab)
            buckets["clean_pos_high_snr"] += 1
        else:
            n_dist = int(rng.integers(1, 4))
            dists = sample_hard_negs(gold_terms[:1], clean_low, n_dist)
            rng.shuffle(dists)
            new_item["vocab"] = dists
            new_item["system_prompt"] = format_sys_prompt("clean", dists)
            buckets["clean_distractor_reject"] += 1

        final_train.append(new_item)

        # C. Surgical `mode=verbatim` switch ONLY on genuine filler/stutter diffs (~5% of total)
        if not args.no_verbatim and copy_idx == 0 and src.startswith(_VERBATIM_ELIGIBLE_PREFIXES):
            raw_txt = (item.get("raw_text") or "").strip()
            if is_genuine_filler_diff(raw_txt, clean_text) and len(raw_txt) >= 6 and rng.random() < 0.30:
                verb_item = dict(item)
                verb_item["id"] = f"{item['id']}_verbatim"
                verb_item["clean_text"] = raw_txt
                verb_vocab = list(gold_terms[:2]) if (gold_terms and rng.random() < 0.30) else []
                verb_item["vocab"] = verb_vocab
                verb_item["system_prompt"] = format_sys_prompt("verbatim", verb_vocab)
                final_train.append(verb_item)
                buckets["mode_verbatim_switch"] += 1

    # Summary & SNR diagnostics
    n_total = len(final_train)
    n_with_vocab = sum(1 for x in final_train if x.get("vocab"))
    n_pos_vocab = sum(
        1 for x in final_train
        if x.get("vocab") and any(v.lower() in x["clean_text"].lower() for v in x["vocab"])
    )
    n_verb = sum(1 for x in final_train if "mode=verbatim" in (x.get("system_prompt") or ""))

    out_obj = {"train": final_train, "eval": eval_items}
    args.out.write_text(json.dumps(out_obj, ensure_ascii=False), encoding="utf-8")

    print(f"[v0.8] Saved {args.out}: train={n_total:,}, eval={len(eval_items):,}")
    print(f"[v0.8] Buckets: {dict(buckets)}")
    print(
        f"[v0.8] Diagnostics: "
        f"no_vocab={100.0 * (n_total - n_with_vocab) / n_total:.1f}% | "
        f"vocab_positive_SNR={100.0 * n_pos_vocab / max(1, n_with_vocab):.1f}% ({n_pos_vocab}/{n_with_vocab}) | "
        f"verbatim={100.0 * n_verb / n_total:.1f}% ({n_verb})"
    )


if __name__ == "__main__":
    main()
