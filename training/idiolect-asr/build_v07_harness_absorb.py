#!/usr/bin/env python3
"""
Build Idiolect-ASR v0.7 Harness-Absorption + Clean/Verbatim Switch SFT Manifest (`manifest_v0.7.json`).

Features:
  1. Cleans verbatim fillers/repetitions (uh/um/er/ah, "just, just") in HF `earnings22`/`ami`
     so `mode=clean` always targets genuinely clean text (turning 778 noisy samples into real disfluency pairs).
  2. Trains explicit ON/OFF dictation refinement switch:
       - `mode=clean`:    removes fillers, stutters, and self-repairs (~85% of dataset)
       - `mode=verbatim`: preserves exact spoken fillers/repeats (`raw_text`, ~15% of disfluency-bearing samples)
  3. 2x upsampling for core Idiolect differentiators:
       - Ko-En code-switching (`koen_vocab_*`, `koen_multi_*`)
       - Multilingual self-repairs (`*_selfrepair_train`)
       - Korean liaison repair & ITN (`ko_liaison_repair_train`, `ko_itn_train`)
  4. Harness-absorption `vocab=` remix (40% pos+hard_neg / 30% distractor_rejection / 30% clean_no_vocab).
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
OUT_MANIFEST = DATA_DIR / "manifest_v0.7.json"

_UPSAMPLE_2X_SOURCES = frozenset({
    "koen_vocab_en_train",
    "koen_vocab_ko_train",
    "koen_multi_train",
    "en_selfrepair_train",
    "ja_selfrepair_train",
    "zh_selfrepair_train",
    "ko_liaison_repair_train",
    "ko_itn_train",
})


def clean_english_disfluency(text: str) -> str:
    """Remove spoken fillers (uh, um, er, ah, hmm) and immediate word stutters ('just, just' -> 'just')."""
    s = (text or "").strip()
    if not s:
        return s
    # Remove standalone hesitation fillers (with optional surrounding commas)
    s = re.sub(r"(?i)(?:,\s*)?\b(?:uh+|um+|er+|ah+|hmm+|mm+)\b(?:,\s*|\s+)?", " ", s)
    # Collapse immediate repeated 1-word stutters: "just, just" / "on on" / "I, I"
    for _ in range(2):
        s = re.sub(r"(?i)\b([A-Za-z']{1,16})(?:,\s*|\s+)\1\b", r"\1", s)
    # Clean stray punctuation spacing
    s = re.sub(r"\s+([,.;?!])", r"\1", s)
    s = re.sub(r"^[,;\s]+", "", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s+", " ", s).strip()
    if s and s[0].islower() and text[0].isupper():
        s = s[0].upper() + s[1:]
    return s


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
        parts.append("vocab=" + ", ".join(cleaned[:8]))
    if ctx:
        parts.append("ctx=" + ctx[:80])
    return " | ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, default=BASE_MANIFEST)
    ap.add_argument("--out", type=Path, default=OUT_MANIFEST)
    ap.add_argument("--aihub-jsonl", type=Path, default=None, help="Optional extra JSONL ({audio_path, clean_text, language})")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    manifest = json.loads(args.base.read_text(encoding="utf-8"))
    train_items = list(manifest["train"])
    eval_items = list(manifest["eval"])

    # 1. Load HF / AI-Hub extra samples & clean English verbatim fillers while preserving raw_text
    cleaned_hf_fillers = 0
    if args.aihub_jsonl and args.aihub_jsonl.exists():
        added = 0
        for idx, line in enumerate(args.aihub_jsonl.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            ap_path = Path(row["audio_path"])
            raw_txt = (row.get("raw_text") or row.get("clean_text") or row.get("text") or "").strip()
            if not ap_path.exists() or not raw_txt:
                continue
            lang = row.get("language", "Korean")
            src = row.get("source", "aihub_ko_extra")
            clean_txt = clean_english_disfluency(raw_txt) if lang == "English" else raw_txt
            if len(clean_txt) < 4:
                clean_txt = raw_txt
            if clean_txt != raw_txt:
                cleaned_hf_fillers += 1
            train_items.append({
                "id": row.get("id", f"extra_{idx:06d}"),
                "source": src,
                "audio_path": str(ap_path),
                "language": lang,
                "raw_text": raw_txt,
                "clean_text": clean_txt,
                "vocab": row.get("vocab", []),
                "system_prompt": "mode=clean",
            })
            added += 1
        print(f"[v0.7] Added {added:,} extra samples ({cleaned_hf_fillers:,} EN verbatim->clean pairs synthesized)")

    # 2. 2x upsample core Idiolect differentiators (Ko-En code-switching, self-repairs, liaison repair, ITN)
    upsampled = []
    up_cnt = 0
    for item in train_items:
        upsampled.append(item)
        if item.get("source") in _UPSAMPLE_2X_SOURCES:
            copy_item = dict(item)
            copy_item["id"] = f"{item['id']}_up2"
            upsampled.append(copy_item)
            up_cnt += 1
    train_items = upsampled
    print(f"[v0.7] 2x upsampled {up_cnt:,} core Ko-En / self-repair / liaison / ITN samples -> {len(train_items):,} total")

    # 3. Collect corpus vocabulary pool & mine phoneme neighbors
    term_pool: list[str] = []
    for item in train_items:
        for v in item.get("vocab", []):
            if v and len(v.strip()) >= 2:
                term_pool.append(v.strip())
        for t in extract_memory_terms(item["clean_text"], max_terms=3, min_ko_len=2):
            term_pool.append(t)
    uniq_pool = list(dict.fromkeys(term_pool))
    neighbors = build_phoneme_neighbors(uniq_pool, max_k=6)
    print(f"[v0.7] Corpus vocab pool: {len(uniq_pool):,} unique terms | phoneme neighbors: {len(neighbors):,}")

    rng = np.random.default_rng(args.seed)
    remixed_train = []
    bucket_counts = Counter()

    for item in train_items:
        new_item = dict(item)
        orig_sp = item.get("system_prompt") or "mode=clean"
        has_special = ("style=casual" in orig_sp) or ("ctx=" in orig_sp) or ("mode=structured" in orig_sp)
        if has_special:
            remixed_train.append(new_item)
            bucket_counts["preserved_special"] += 1
            continue

        clean_text = item["clean_text"]
        clean_low = clean_text.lower()
        existing_vocab = [v.strip() for v in item.get("vocab", []) if v and v.strip()]
        gold_terms = [v for v in existing_vocab if v.lower() in clean_low]
        if not gold_terms:
            gold_terms = extract_memory_terms(clean_text, max_terms=2, min_ko_len=2)

        r = float(rng.random())
        if r < 0.40 and gold_terms:
            picked = list(gold_terms[:2])
            hns: list[str] = []
            for gt in picked:
                for cand in neighbors.get(gt.lower(), []):
                    if cand.lower() not in clean_low and cand not in hns and cand not in picked:
                        hns.append(cand)
                        if len(hns) >= 3:
                            break
            while len(hns) < 3:
                rc = uniq_pool[int(rng.integers(0, len(uniq_pool)))]
                if rc.lower() not in clean_low and rc not in hns and rc not in picked:
                    hns.append(rc)
            vocab = picked + hns[: int(rng.integers(2, 5))]
            rng.shuffle(vocab)
            new_item["vocab"] = vocab
            new_item["system_prompt"] = format_sys_prompt("clean", vocab)
            bucket_counts["clean_pos_hard_neg"] += 1
        elif r < 0.70:
            n_dist = int(rng.integers(2, 6))
            dists: list[str] = []
            for gt in gold_terms[:1]:
                for cand in neighbors.get(gt.lower(), [])[:2]:
                    if cand.lower() not in clean_low and cand not in dists:
                        dists.append(cand)
            while len(dists) < n_dist:
                rc = uniq_pool[int(rng.integers(0, len(uniq_pool)))]
                if rc.lower() not in clean_low and rc not in dists:
                    dists.append(rc)
            rng.shuffle(dists)
            new_item["vocab"] = dists
            new_item["system_prompt"] = format_sys_prompt("clean", dists)
            bucket_counts["clean_distractor_reject"] += 1
        else:
            new_item["vocab"] = []
            new_item["system_prompt"] = "mode=clean"
            bucket_counts["clean_no_vocab"] += 1

        remixed_train.append(new_item)

        # 4. Also emit a paired `mode=verbatim` sample for ~35% of genuine disfluency/self-repair pairs
        #    so the model learns a sharp ON/OFF switch between `mode=clean` and `mode=verbatim`!
        raw_txt = (item.get("raw_text") or "").strip()
        if raw_txt and raw_txt != clean_text and len(raw_txt) >= 6 and rng.random() < 0.35:
            verb_item = dict(item)
            verb_item["id"] = f"{item['id']}_verbatim"
            verb_item["clean_text"] = raw_txt  # target for mode=verbatim is the raw spoken transcript
            verb_vocab = list(gold_terms[:2]) if (gold_terms and rng.random() < 0.4) else []
            verb_item["vocab"] = verb_vocab
            verb_item["system_prompt"] = format_sys_prompt("verbatim", verb_vocab)
            remixed_train.append(verb_item)
            bucket_counts["mode_verbatim_switch"] += 1

    out_obj = {"train": remixed_train, "eval": eval_items}
    args.out.write_text(json.dumps(out_obj, ensure_ascii=False), encoding="utf-8")
    print(f"[v0.7] Wrote {args.out} ({args.out.stat().st_size/1e6:.1f} MB) | train={len(remixed_train):,} eval={len(eval_items):,}")
    print(f"[v0.7] Mix breakdown: {dict(bucket_counts)}")


if __name__ == "__main__":
    main()
