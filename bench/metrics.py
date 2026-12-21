"""Idiolect Bench metrics. Pure stdlib; `python bench/metrics.py` runs the self-check."""

from __future__ import annotations

import re
import statistics
import unicodedata
from collections import Counter

# Hangul/CJK/kana → one token per char; Latin/digits → one token per word.
_TOKEN_RE = re.compile(r"[ᄀ-ᇿ぀-ヿ㄰-㆏㐀-鿿가-힯]|[a-z0-9']+")
FILLERS = {"어", "음", "으음", "그", "저", "저기", "뭐랄까", "그니까", "um", "uh", "erm", "hmm", "like"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(text.split())


def tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalize(text))


def words(text: str) -> list[str]:
    return normalize(text).split()


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def mer_counts(ref: str, hyp: str) -> tuple[int, int]:
    """(errors, ref_token_count) for Mixed Error Rate."""
    r, h = tokens(ref), tokens(hyp)
    return edit_distance(r, h), len(r)


def term_hit(term: str, hyp: str) -> bool:
    squash = lambda s: normalize(s).replace(" ", "")
    return squash(term) in squash(hyp)


def _strip_terms(text: str, terms: list[str]) -> str:
    out = normalize(text)
    for t in sorted(terms, key=len, reverse=True):
        out = out.replace(normalize(t), " ")
    return out


def _strip_fillers(text: str) -> str:
    return " ".join(w for w in words(text) if w not in FILLERS)


def _rate(pairs: list[tuple[int, int]]) -> float | None:
    n = sum(d for _, d in pairs)
    return round(sum(e for e, _ in pairs) / n, 4) if n else None


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 1)


def summarize(records: list[dict]) -> dict:
    """records: one per utterance, in episode order, with keys
    episode, ref, hyp, verbatim?, tags, terms, correction?, latency_ms, audio_sec, enroll_terms."""
    tagged = lambda tag: [r for r in records if tag in r["tags"]]
    out: dict = {"n_utterances": len(records)}

    # clean
    cl = tagged("clean")
    filler_left = sum(any(w in FILLERS and w not in words(r["ref"]) for w in words(r["hyp"])) for r in cl)
    content, deleted = 0, 0
    for r in cl:
        if not r.get("verbatim"):
            continue
        # char/word tokens so Korean spacing ("해 줘" vs "해줘") is not counted as deletion
        keep = Counter(tokens(r["ref"])) & Counter(tokens(_strip_fillers(r["verbatim"])))
        content += sum(keep.values())
        deleted += sum((keep - Counter(tokens(r["hyp"]))).values())
    out["clean"] = {
        "n": len(cl),
        "mer": _rate([mer_counts(r["ref"], r["hyp"]) for r in cl]),
        "filler_left_rate": round(filler_left / len(cl), 4) if cl else None,
        "over_deletion_rate": round(deleted / content, 4) if content else None,
    }

    # mix
    mx = tagged("mix")
    latin = [(t, r["hyp"]) for r in mx for t in r["terms"] if re.search(r"[A-Za-z]", t)]
    out["mix"] = {
        "n": len(mx),
        "mer": _rate([mer_counts(r["ref"], r["hyp"]) for r in mx]),
        "latin_term_recall": round(sum(term_hit(t, h) for t, h in latin) / len(latin), 4) if latin else None,
    }

    # term (B-WER / U-WER / false insertion of enrolled-but-unspoken terms)
    tr = [r for r in records if r["terms"]]
    occ = [(t, r["hyp"]) for r in tr for t in r["terms"]]
    false_ins = sum(
        term_hit(t, r["hyp"]) and not term_hit(t, r["ref"])
        for r in records
        for t in r.get("enroll_terms", [])
    )
    out["term"] = {
        "n": len(occ),
        "b_wer": round(1 - sum(term_hit(t, h) for t, h in occ) / len(occ), 4) if occ else None,
        "u_wer": _rate([mer_counts(_strip_terms(r["ref"], r["terms"]), _strip_terms(r["hyp"], r["terms"])) for r in tr]),
        "false_insertions": false_ins,
    }

    # learn: term recall before vs after a correction that contains the term (per episode)
    pre, post = [], []
    corrected: dict[str, set[str]] = {}
    for r in records:
        seen = corrected.setdefault(r["episode"], set())
        for t in r["terms"]:
            (post if t in seen else pre).append((t, term_hit(t, r["hyp"])))
        if r.get("correction"):
            seen.update(t for t in r["terms"] if term_hit(t, r["correction"]))
    learned = {t for t, _ in post}
    pre = [h for t, h in pre if t in learned]
    post = [h for _, h in post]
    ctrl_before, ctrl_after, poisoned = [], [], set()
    for r in records:
        if "control" in r["tags"]:
            (ctrl_after if r["episode"] in poisoned else ctrl_before).append(mer_counts(r["ref"], r["hyp"]))
        if "poison" in r["tags"]:
            poisoned.add(r["episode"])
    b, a = _rate(ctrl_before), _rate(ctrl_after)
    out["learn"] = {
        "n_pre": len(pre),
        "n_post": len(post),
        "recall_pre": round(sum(pre) / len(pre), 4) if pre else None,
        "recall_post": round(sum(post) / len(post), 4) if post else None,
        "gain": round(sum(post) / len(post) - sum(pre) / len(pre), 4) if pre and post else None,
        "contamination_delta": round(a - b, 4) if a is not None and b is not None else None,
    }

    # vocab split into retrieval (did the term reach the injected candidates?) and injection (given the
    # candidates, did the engine use the right ones and resist the wrong ones?)
    with_c = [r for r in records if r.get("candidates") is not None]
    occ_c = [(t, r) for r in with_c for t in r["terms"]]
    in_c = [(t, r) for t, r in occ_c if any(term_hit(t, c) and term_hit(c, t) for c in r["candidates"])]
    distract = [(c, r) for r in with_c for c in r["candidates"] if not term_hit(c, r["ref"])]
    out["retrieval"] = {
        "n": len(occ_c),
        "recall": round(len(in_c) / len(occ_c), 4) if occ_c else None,
        "mean_candidates": round(statistics.mean(len(r["candidates"]) for r in with_c), 2) if with_c else None,
        "distractor_share": round(len(distract) / max(1, sum(len(r["candidates"]) for r in with_c)), 4) if with_c else None,
    }
    out["injection"] = {
        "used_when_retrieved": round(sum(term_hit(t, r["hyp"]) for t, r in in_c) / len(in_c), 4) if in_c else None,
        "hit_when_missed": round(sum(term_hit(t, r["hyp"]) for t, r in occ_c if (t, r) not in in_c)
                                 / max(1, len(occ_c) - len(in_c)), 4) if len(occ_c) > len(in_c) else None,
        "distractor_inserted": round(sum(term_hit(c, r["hyp"]) for c, r in distract) / len(distract), 4) if distract else None,
    }

    # pronunciation: held-out takes (feedback off) after adapting on K takes; other speakers must not regress
    pron: dict = {}
    for tag in ("pron_test", "pron_other"):
        by_k: dict[str, list] = {}
        for r in records:
            if tag in r["tags"]:
                k = next((t[2:] for t in r["tags"] if t.startswith("k=")), "?")
                by_k.setdefault(k, []).append(mer_counts(r["ref"], r["hyp"]))
        for k, pairs in sorted(by_k.items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 1e9):
            pron[f"{tag.split('_')[1]}_k{k}"] = _rate(pairs)
    out["pron"] = pron

    # speed
    lat = [r["latency_ms"] for r in records]
    per_sec = [r["latency_ms"] / r["audio_sec"] for r in records if r["audio_sec"] > 0]
    out["speed"] = {
        "p50_ms": _pct(lat, 0.5),
        "p95_ms": _pct(lat, 0.95),
        "ms_per_audio_sec": round(statistics.median(per_sec), 1) if per_sec else None,
    }

    # robust
    rb = [r for r in records if {"silence", "noise"} & set(r["tags"])]
    out["robust"] = {
        "n": len(rb),
        "hallucination_rate": round(sum(bool(normalize(r["hyp"])) for r in rb) / len(rb), 4) if rb else None,
    }
    return out


def _selfcheck() -> None:
    assert tokens("Supabase 정책, 확인!") == ["supabase", "정", "책", "확", "인"]
    assert mer_counts("Docker 띄워 줘", "도커 띄워 줘") == (2, 4)  # 1 sub + 1 ins
    assert term_hit("PostgreSQL", "postgre sql 쿼리") and not term_hit("Docker", "도커")
    base = dict(episode="e", verbatim=None, correction=None, latency_ms=100.0, audio_sec=1.0, enroll_terms=[])
    recs = [
        {**base, "ref": "어제 회의 끝났어", "hyp": "음 어제 회의 끝났어", "tags": ["clean"], "terms": [],
         "verbatim": "음 어제 회의 끝났어"},
        {**base, "ref": "Supabase 열어 줘", "hyp": "수파베이스 열어 줘", "tags": ["mix"], "terms": ["Supabase"],
         "correction": "Supabase 열어 줘", "enroll_terms": ["Supabase", "Kubernetes"]},
        {**base, "ref": "Supabase 로그 봐 줘", "hyp": "Supabase 로그 봐 줘", "tags": ["mix"], "terms": ["Supabase"],
         "enroll_terms": ["Supabase", "Kubernetes"]},
        {**base, "ref": "", "hyp": "감사합니다", "tags": ["silence"], "terms": [], "audio_sec": 0.0},
    ]
    s = summarize(recs)
    assert s["clean"]["filler_left_rate"] == 1.0 and s["clean"]["over_deletion_rate"] == 0.0, s["clean"]
    sp = summarize([{**recs[0], "ref": "확인해 줘", "verbatim": "어 확인해 줘", "hyp": "확인해줘"}])
    assert sp["clean"]["over_deletion_rate"] == 0.0, sp["clean"]  # spacing is not deletion
    dl = summarize([{**recs[0], "ref": "우유 세 개", "verbatim": "음 우유 세 개", "hyp": "우유"}])
    assert dl["clean"]["over_deletion_rate"] == 0.5, dl["clean"]  # 세, 개 dropped out of 우,유,세,개
    assert s["term"]["b_wer"] == 0.5 and s["term"]["false_insertions"] == 0, s["term"]
    assert s["learn"]["recall_pre"] == 0.0 and s["learn"]["recall_post"] == 1.0 and s["learn"]["gain"] == 1.0
    assert s["mix"]["latin_term_recall"] == 0.5
    assert s["robust"]["hallucination_rate"] == 1.0
    # retrieval/injection: term retrieved & used, distractor retrieved & inserted, term missed by retrieval
    ri = summarize([
        {**base, "ref": "Supabase 열어", "hyp": "Supabase 열어", "tags": [], "terms": ["Supabase"], "candidates": ["Supabase", "Sublime"]},
        {**base, "ref": "Kubernetes 봐", "hyp": "PostgreSQL 봐", "tags": [], "terms": ["Kubernetes"], "candidates": ["PostgreSQL"]},
    ])
    assert ri["retrieval"]["recall"] == 0.5 and ri["retrieval"]["distractor_share"] == round(2 / 3, 4), ri["retrieval"]
    assert ri["injection"]["used_when_retrieved"] == 1.0 and ri["injection"]["distractor_inserted"] == 0.5, ri["injection"]
    assert ri["injection"]["hit_when_missed"] == 0.0, ri["injection"]
    pr = summarize([{**base, "ref": "가나", "hyp": "가다", "tags": ["pron_test", "k=0"], "terms": []},
                    {**base, "ref": "가나", "hyp": "가나", "tags": ["pron_test", "k=10"], "terms": []}])
    assert pr["pron"] == {"test_k0": 0.5, "test_k10": 0.0}, pr["pron"]
    print("metrics self-check ok")


if __name__ == "__main__":
    _selfcheck()
