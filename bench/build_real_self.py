#!/usr/bin/env python3
"""Build real_self episodes from bench/record/ recordings.

  python3 bench/build_real_self.py          # your recordings → episodes/real_self_v1.jsonl
  python3 bench/build_real_self.py --tts    # same prompts spoken by `say` (pipeline check) → episodes/real_self_tts_v1.jsonl

Episodes
  pron_k{0,3,10,30}  adapt on the first K `adapt` takes (correction = ref), then score every `test` take and
                     15 other-speaker public clips with feedback OFF. Vocabulary personalization should be
                     off when reading this track (use a ...Off system or ignore term metrics).
  vocab              whole dictionary enrolled (~100 terms incl. confusable pairs); first occurrence of each
                     spoken term gets a correction, later ones are accepted as-is.
  clean              filler / self-repair takes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH / "record"))
from record import load_prompts  # noqa: E402

KS = (0, 3, 10, 30)
VSCODE, KAKAO = "com.microsoft.VSCode", "com.kakao.KakaoTalkMac"


def other_speaker_clips(n: int = 15) -> list[dict]:
    """Korean real-speech clips from other speakers (held-out v0.6 eval) for the no-regression check."""
    ev = json.loads((ROOT / "training/idiolect-asr/data/manifest_v0.6.json").read_text())["eval"]
    picks = [x for x in ev if x["source"] in ("zeroth_ko_anchor", "ksponspeech_ko", "ko_fleurs_v06_eval")][:n]
    return [{"audio": str((ROOT / x["audio_path"]).resolve()), "ref": x["clean_text"], "verbatim": x["raw_text"]}
            for x in picks]


def tts(text: str, path: Path) -> None:
    aiff = path.with_suffix(".aiff")
    subprocess.run(["say", "-v", "Yuna", "-o", str(aiff), text], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(path)], check=True)
    aiff.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tts", action="store_true")
    a = ap.parse_args()
    name = "real_self_tts_v1" if a.tts else "real_self_v1"
    audio_dir = BENCH / "data" / name

    rows = load_prompts()
    if a.tts:
        audio_dir.mkdir(parents=True, exist_ok=True)
        for r in rows:
            if not (audio_dir / f"{r['id']}.wav").exists():
                tts(r["say"], audio_dir / f"{r['id']}.wav")
    have = {r["id"]: r for r in rows if (audio_dir / f"{r['id']}.wav").exists()}
    by_set = {s: [r for r in rows if r["set"] == s and r["id"] in have] for s in ("adapt", "test", "vocab", "clean")}
    print({s: len(v) for s, v in by_set.items()}, "recorded")

    def utt(r, app, tags, correction=None, feedback=True):
        terms = [t.strip() for t in r["terms"].split(",") if t.strip()]
        u = {"id": r["id"], "audio": str(audio_dir / f"{r['id']}.wav"), "ctx": {"app": app, "lang": "Korean"},
             "ref": r["ref"], "verbatim": r["say"], "tags": tags, "terms": terms}
        if correction:
            u["correction"] = correction
        if not feedback:
            u["feedback"] = False
        return u

    episodes = []
    others = other_speaker_clips()
    if by_set["test"]:
        for k in KS:
            if k > len(by_set["adapt"]):
                continue
            us = [utt(r, VSCODE, ["pron_adapt"], correction=r["ref"]) for r in by_set["adapt"][:k]]
            us += [utt(r, VSCODE, ["pron_test", f"k={k}"], feedback=False) for r in by_set["test"]]
            us += [{"id": f"o{i:02d}", "audio": o["audio"], "ctx": {"app": VSCODE, "lang": "Korean"}, "ref": o["ref"],
                    "verbatim": o["verbatim"], "tags": ["pron_other", f"k={k}"], "terms": [], "feedback": False}
                   for i, o in enumerate(others)]
            episodes.append({"id": f"pron_k{k}", "split": name, "enroll": [], "utterances": us})
    if by_set["vocab"]:
        spoken = {t.strip() for r in by_set["vocab"] for t in r["terms"].split(",") if t.strip()}
        dict_terms = [l.strip() for l in (BENCH / "record/dictionary_v1.txt").read_text().splitlines()
                      if l.strip() and not l.startswith("#")]
        enroll = [{"text": t} for t in dict.fromkeys(dict_terms + sorted(spoken))]
        seen, us = set(), []
        for r in by_set["vocab"]:
            terms = [t.strip() for t in r["terms"].split(",") if t.strip()]
            first = any(t not in seen for t in terms)
            seen.update(terms)
            us.append(utt(r, VSCODE, ["mix"], correction=r["ref"] if first else None))
        episodes.append({"id": "vocab", "split": name, "enroll": enroll, "utterances": us})
    if by_set["clean"]:
        episodes.append({"id": "clean", "split": name, "enroll": [],
                         "utterances": [utt(r, KAKAO, ["clean"]) for r in by_set["clean"]]})

    out = BENCH / "episodes" / f"{name}.jsonl"
    out.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in episodes))
    print(f"{len(episodes)} episodes → {out}")


if __name__ == "__main__":
    main()
