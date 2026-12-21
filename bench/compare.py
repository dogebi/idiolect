#!/usr/bin/env python3
"""Paired bootstrap comparison of bench reports on the same utterances.

  python3 bench/compare.py bench/reports/A.json bench/reports/B.json [C.json ...] [--split public]

The first report is the baseline. For each other report and each metric it resamples utterances
(same indices for both systems), takes the 95% CI of (other − baseline) and prints a verdict:
better / worse / ≈ (CI crosses 0). Order-dependent `learn` metrics are not bootstrapped.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import summarize  # noqa: E402

# (track, metric, lower_is_better)
METRICS = [
    ("clean", "mer", True), ("clean", "filler_left_rate", True), ("clean", "over_deletion_rate", True),
    ("mix", "mer", True), ("mix", "latin_term_recall", False),
    ("term", "b_wer", True), ("term", "u_wer", True), ("term", "false_insertions", True),
    ("retrieval", "recall", False), ("injection", "used_when_retrieved", False),
    ("injection", "distractor_inserted", True),
    ("speed", "p50_ms", True), ("speed", "p95_ms", True),
    ("robust", "hallucination_rate", True),
]


def overall_mer(recs: list[dict]) -> float | None:
    """All-utterance MER (every track), the single headline accuracy number."""
    return summarize([{**r, "tags": ["clean"]} for r in recs])["clean"]["mer"]


def paired(base: list[dict], other: list[dict], n_boot: int = 1000, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    n = len(base)
    rows = []
    fns = [("all", "mer", True, overall_mer)] + [
        (t, m, low, (lambda recs, t=t, m=m: summarize(recs)[t][m])) for t, m, low in METRICS]
    samples = [[rng.randrange(n) for _ in range(n)] for _ in range(n_boot)]
    for track, metric, low, fn in fns:
        a, b = fn(base), fn(other)
        if a is None or b is None:
            continue
        diffs = []
        for idx in samples:
            va, vb = fn([base[i] for i in idx]), fn([other[i] for i in idx])
            if va is not None and vb is not None:
                diffs.append(vb - va)
        diffs.sort()
        lo, hi = diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs)) - 1]
        verdict = "≈" if lo <= 0 <= hi else ("better" if (hi < 0) == low else "worse")
        rows.append(dict(metric=f"{track}.{metric}", base=a, other=b, delta=round(b - a, 4),
                         ci=(round(lo, 4), round(hi, 4)), verdict=verdict))
    return rows


def align(base: dict, other: dict, split: str | None) -> tuple[list[dict], list[dict]]:
    key = lambda r: (r["episode"], r["id"])
    ob = {key(r): r for r in other["records"]}
    pairs = [(r, ob[key(r)]) for r in base["records"] if key(r) in ob and (not split or r["split"] == split)]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def _selfcheck() -> None:
    mk = lambda hyp, i: dict(episode="e", id=str(i), ref="가나다라", hyp=hyp, tags=[], terms=[], latency_ms=100.0,
                             audio_sec=1.0, enroll_terms=[], split="s")
    base = [mk("가나다마" if i % 2 else "가나다라", i) for i in range(40)]  # 12.5% MER
    same = [dict(r) for r in base]
    good = [mk("가나다라", i) for i in range(40)]  # 0% MER
    v = {r["metric"]: r["verdict"] for r in paired(base, same, 200)}
    assert v["all.mer"] == "≈", v
    v = {r["metric"]: r["verdict"] for r in paired(base, good, 200)}
    assert v["all.mer"] == "better", v
    print("compare self-check ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="*", type=Path)
    ap.add_argument("--split")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck or not a.reports:
        return _selfcheck()
    reps = [json.loads(p.read_text()) for p in a.reports]
    names = [p.stem for p in a.reports]
    for name, rep in zip(names[1:], reps[1:]):
        base, other = align(reps[0], rep, a.split)
        print(f"\n### {name}  vs  {names[0]}   (n={len(base)} paired utterances{', split=' + a.split if a.split else ''})")
        print(f"{'metric':26}{'base':>9}{'other':>9}{'Δ':>9}  {'95% CI':>20}  verdict")
        for r in paired(base, other, a.boot):
            print(f"{r['metric']:26}{r['base']:>9}{r['other']:>9}{r['delta']:>9}  {str(r['ci']):>20}  {r['verdict']}")


if __name__ == "__main__":
    main()
