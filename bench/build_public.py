#!/usr/bin/env python3
"""Build the `public` split from idiolect-asr v0.6's held-out eval set (audio already on disk).

  python3 bench/build_public.py   # → bench/episodes/public_v0.jsonl

Real human speech (KsponSpeech, Zeroth, FLEURS, Common Voice, AISHELL, GLOBE, DisfluencySpeech) → split "public".
TTS-made probes (unseen Ko-En vocab, ITN, noisy/fast, hard-negative RAG, ctx continuity) → split "public_tts".
Caveat: v0.6 checkpoints may have been selected on this set, which slightly favours QwenV06.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent
sys.path.insert(0, str(BENCH))
from metrics import normalize, term_hit  # noqa: E402

MANIFEST = ROOT / "training/idiolect-asr/data/manifest_v0.6.json"
OUT = BENCH / "episodes/public_v0.jsonl"
REAL = ("ksponspeech", "zeroth", "fleurs", "_cv_", "aishell", "globe", "disfluency_en")
APP = {"Korean": "com.microsoft.VSCode", "English": "com.tinyspeck.slackmacgap",
       "Japanese": "com.tinyspeck.slackmacgap", "Chinese": "com.tinyspeck.slackmacgap"}


def to_utt(i: int, x: dict) -> dict:
    vocab = list(x.get("vocab") or [])
    m = re.search(r"ctx=([^|]+)", x.get("system_prompt", ""))
    ctx = {"app": APP.get(x["language"], ""), "lang": x["language"], "vocab": vocab}
    if m:
        ctx["prev_text"] = m.group(1).strip()
    ref = x["clean_text"]
    tags = []
    if normalize(x["raw_text"]).replace(" ", "") != normalize(ref).replace(" ", ""):
        tags.append("clean")
    if x["language"] == "Korean" and re.search(r"[A-Za-z]", ref):
        tags.append("mix")
    if "itn" in x["source"]:
        tags.append("itn")
    audio = (ROOT / x["audio_path"]).resolve()  # manifest mixes absolute and repo-relative paths
    if not audio.exists():
        raise FileNotFoundError(audio)
    return {"id": f"u{i:03d}", "audio": str(audio), "ctx": ctx, "ref": ref, "verbatim": x["raw_text"],
            "tags": tags, "terms": [t for t in vocab if term_hit(t, ref)], "source": x["source"]}


def main() -> None:
    by_src = defaultdict(list)
    for x in json.loads(MANIFEST.read_text())["eval"]:
        by_src[x["source"]].append(x)
    lines = []
    for src, xs in sorted(by_src.items()):
        split = "public" if any(k in src for k in REAL) else "public_tts"
        lines.append(json.dumps({"id": src, "split": split, "enroll": [],
                                 "utterances": [to_utt(i, x) for i, x in enumerate(xs)]}, ensure_ascii=False))
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} episodes, {sum(len(v) for v in by_src.values())} utterances → {OUT}")


if __name__ == "__main__":
    main()
