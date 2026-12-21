#!/usr/bin/env python3
"""Idiolect Bench runner: evaluates a whole System (harness + model), episode by episode.

  python bench/run.py --system path/to/system.py:MySystem --episodes bench/episodes/x.jsonl
  python bench/run.py --selftest
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import summarize  # noqa: E402

BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCH_DIR / "data"
SR = 16000


def load_system(spec: str):
    target, cls = spec.rsplit(":", 1)
    if target.endswith(".py"):
        mod_spec = importlib.util.spec_from_file_location(Path(target).stem, target)
        mod = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    return getattr(mod, cls)()


def load_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
            raise ValueError(f"{path}: need 16kHz mono int16, got {w.getparams()}")
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0


def run(system, episodes: list[dict], data_dir: Path = DATA_DIR) -> list[dict]:
    records = []
    for ep in episodes:
        with tempfile.TemporaryDirectory() as state:
            system.reset(Path(state))
            system.enroll(ep.get("enroll", []))
            enroll_terms = [t["text"] for t in ep.get("enroll", [])]
            for u in ep["utterances"]:
                audio = load_wav(data_dir / u["audio"]) if u.get("audio") else np.zeros(0, np.float32)
                ctx = dict(u.get("ctx", {}))
                t0 = time.perf_counter()
                hyp = system.transcribe(audio, SR, ctx)
                latency = (time.perf_counter() - t0) * 1000
                timings = dict(getattr(system, "last_timings", {}) or {})
                latency -= timings.get("draft_ms", 0.0)  # draft runs while the user is still speaking in the app
                # no correction = user left it unedited → app sends a "positive" capture (onAcceptedUnedited).
                # feedback: false = held-out scoring take (e.g. pronunciation test), system must not learn from it.
                if hyp and u.get("feedback", True):
                    system.feedback(hyp, u.get("correction") or hyp, ctx)
                records.append({
                    "episode": ep["id"], "id": u["id"], "split": ep.get("split", ""),
                    "ref": u["ref"], "hyp": hyp, "verbatim": u.get("verbatim"),
                    "tags": u.get("tags", []), "terms": u.get("terms", []),
                    "correction": u.get("correction"), "enroll_terms": enroll_terms + ctx.get("vocab", []),
                    "latency_ms": round(latency, 2), "audio_sec": len(audio) / SR,
                    "timings": timings,
                    # retrieval output injected into the engine this utterance (None = system doesn't expose it)
                    "candidates": timings.pop("candidates", None),
                })
    return records


def report(system, records: list[dict]) -> dict:
    splits = sorted({r["split"] for r in records})
    rep = {"system": type(system).__name__, "overall": summarize(records)}
    if len(splits) > 1:
        rep["by_split"] = {s: summarize([r for r in records if r["split"] == s]) for s in splits}
    if hasattr(system, "footprint"):
        rep["footprint"] = system.footprint()  # e.g. {"disk_mb": .., "peak_rss_mb": ..}
    rep["records"] = records
    return rep


def _selftest() -> None:
    class Scripted:
        """Fake system: misses 'Supabase' until it receives a correction containing it."""
        def reset(self, state_dir): self.learned = set()
        def enroll(self, terms): pass
        def transcribe(self, audio, sr, ctx):
            return "Supabase 열어 줘" if "Supabase" in self.learned else "수파베이스 열어 줘"
        def feedback(self, output, corrected, ctx):
            if "Supabase" in corrected:
                self.learned.add("Supabase")

    u = {"audio": None, "ref": "Supabase 열어 줘", "tags": ["mix"], "terms": ["Supabase"]}
    eps = [{"id": "e1", "enroll": [{"text": "Supabase"}], "utterances": [
        {**u, "id": "u0", "correction": "Supabase 열어 줘"}, {**u, "id": "u1"}]}]
    sys_ = Scripted()
    rep = report(sys_, run(sys_, eps))
    learn = rep["overall"]["learn"]
    assert learn["recall_pre"] == 0.0 and learn["recall_post"] == 1.0, learn
    # state must reset between episodes: a second identical episode starts unlearned again
    rep2 = report(sys_, run(sys_, eps + [{**eps[0], "id": "e2"}]))
    assert rep2["overall"]["learn"]["n_pre"] == 2, rep2["overall"]["learn"]
    print("runner self-test ok")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", help="path.py:Class or module:Class")
    ap.add_argument("--episodes", nargs="+", help="episode .jsonl files")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return _selftest()
    if not (a.system and a.episodes):
        ap.error("--system and --episodes are required")

    episodes = [json.loads(l) for f in a.episodes for l in Path(f).read_text().splitlines() if l.strip()]
    system = load_system(a.system)
    rep = report(system, run(system, episodes, a.data_dir))
    out = a.out or BENCH_DIR / "reports" / f"{rep['system']}_{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, ensure_ascii=False, indent=2))
    print(json.dumps(rep["overall"], ensure_ascii=False, indent=2))
    print(f"report → {out}")


if __name__ == "__main__":
    main()
