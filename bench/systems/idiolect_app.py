"""Bench adapters for the shipped harness: scripts/idiolect_asr_daemon.py + Rust core polish/learning,
wired the way Sources/IdiolectApp does it (DictationCoordinator → daemon /transcribe → Rust polish;
PostEditWatcher → Rust analyze_correction + daemon /capture_correction).

  --system bench/systems/idiolect_app.py:QwenV06          # Qwen3-ASR 0.6B idiolect v0.6 path
  --system bench/systems/idiolect_app.py:CohereTCPGen     # Cohere nano + TCPGen v0.5 + Two-Tower/FM harness
  ...:QwenV06Off / CohereTCPGenOff                         # same, personalization off (no vocab, no feedback)
"""

from __future__ import annotations

import ctypes
import functools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODELS = Path.home() / "Library/Application Support/Idiolect/Models"
DYLIB = ROOT / "target/release/libidiolect_core.dylib"  # cargo rustc -p idiolect-core --release --crate-type cdylib

sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "packages/idiolect"))
import idiolect_asr_daemon as daemon  # noqa: E402


class RustCore:
    def __init__(self, db_path: Path):
        self.lib = ctypes.CDLL(str(DYLIB))
        self.lib.idiolect_create.restype = ctypes.c_void_p
        self.lib.idiolect_invoke_json.restype = ctypes.c_void_p
        self.lib.idiolect_invoke_json.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.idiolect_free_str.argtypes = [ctypes.c_void_p]
        self.lib.idiolect_destroy.argtypes = [ctypes.c_void_p]
        self.lib.idiolect_analyze_pcm.restype = ctypes.c_size_t
        self.lib.idiolect_analyze_pcm.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                                                  ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float),
                                                  ctypes.POINTER(ctypes.c_void_p)]
        self.h = self.lib.idiolect_create(str(db_path).encode())
        if not self.h:
            raise RuntimeError(f"idiolect_create failed for {db_path}")

    def __call__(self, **req) -> dict:
        ptr = self.lib.idiolect_invoke_json(self.h, json.dumps(req, ensure_ascii=False).encode())
        try:
            resp = json.loads(ctypes.string_at(ptr).decode())
        finally:
            self.lib.idiolect_free_str(ptr)
        if not resp.get("ok"):
            raise RuntimeError(f"rust {req.get('cmd')}: {resp.get('error')}")
        return resp["data"]

    def compact_pcm(self, audio: np.ndarray) -> np.ndarray:
        """Harness 1 (Rust DSP): long-silence compaction + cadence update, as analyzeAndCompactPCM does."""
        src = np.ascontiguousarray(audio, dtype=np.float32)
        if src.size == 0:
            return src
        out = np.zeros_like(src)
        meta = ctypes.c_void_p()
        f32p = ctypes.POINTER(ctypes.c_float)
        n = self.lib.idiolect_analyze_pcm(self.h, src.ctypes.data_as(f32p), src.size, 16000, 1,
                                          out.ctypes.data_as(f32p), ctypes.byref(meta))
        ok = True
        if meta.value:
            ok = json.loads(ctypes.string_at(meta.value).decode()).get("ok", False)
            self.lib.idiolect_free_str(meta.value)
        return out[:n] if ok else src  # Swift falls back to raw PCM on error

    def close(self):
        if self.h:
            self.lib.idiolect_destroy(self.h)
            self.h = None


class AppHarness:
    model_dir: Path
    personal = True
    decode_kw: dict = {}         # TCPGen decode overrides (gates/decay) for A/B runs
    legacy_record = False        # pre-fix daemon: record unconfirmed copies right after transcribe
    route_all = False            # hand the whole enrolled dictionary to the engine's own retriever (no prefix(5) cut)
    draft_route = False          # app's Hybrid router: draft text → Rust select_relevant_vocab top-5 over the whole dictionary

    def reset(self, state_dir: Path) -> None:
        if getattr(self, "core", None):
            self.core.close()
        self.core = RustCore(state_dir / "idiolect.sqlite3")
        # high auto-train threshold: background personal-LoRA training would make runs nondeterministic
        self.state = daemon.MLXRuntimeState(str(self.model_dir), str(state_dir / "personal"), auto_train_threshold=10**6)
        self.state.warmup()  # model load stays out of the latency numbers
        if self.decode_kw and getattr(self.state, "nano_tcpgen", None) is not None:
            self.state.nano_tcpgen.decode = functools.partial(self.state.nano_tcpgen.decode, **self.decode_kw)
        self.recog_vocab: list[str] = []
        self.last_pcm = b""
        self.last_timings: dict = {}
        self.prev = ("", "")  # (bundle, text) for ctx=; episodes are consecutive so the 60s window always holds

    def enroll(self, terms: list[dict]) -> None:
        if self.personal:  # Swift-side "Recognition Vocab"
            self.recog_vocab = [t["text"] for t in terms]

    def _vocab(self, app: str, extra: list[str] = ()) -> list[str]:
        if not self.personal:
            return []
        lex = self.core(cmd="get_contextual_strings", bundle_id=app)["terms"]
        seen, out = set(), []
        for t in list(extra) + self.recog_vocab + lex:  # same priority + prefix(12) as DictationCoordinator
            if t.strip() and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t.strip())
        # shortcut: no Apple Speech live draft here, so routing takes the app's fallback prefix(5)
        # instead of select_relevant_vocab(draft); upgrade if a draft engine is added to the bench.
        return out if (self.route_all or self.draft_route) else out[:12][:5]

    def _route(self, vocab: list[str], lang: str, app: str) -> tuple[list[str], float]:
        """DictationCoordinator routing. shortcut: the app's draft is Apple Speech streamed during recording (free);
        here a no-vocab pass of the same engine stands in, its time is reported as draft_ms, not asr_ms."""
        if not (self.draft_route and vocab):
            return vocab, 0.0
        t = time.perf_counter()
        draft = self.state.transcribe_pcm16k(self.last_pcm, lang, "clean", [], app_bundle=app)["text"]
        ms = (time.perf_counter() - t) * 1000
        if not draft.strip():
            return vocab[:5], ms
        return self.core(cmd="select_relevant_vocab", draft_text=draft, candidates=vocab,
                         max_results=5, min_similarity=0.58)["terms"], ms

    def transcribe(self, audio: np.ndarray, sr: int, ctx: dict) -> str:
        app, lang = ctx.get("app", ""), ctx.get("lang", "Korean")
        t0 = time.perf_counter()
        pcm = self.core.compact_pcm(audio)
        self.last_pcm = pcm.astype("<f4").tobytes()
        t1 = time.perf_counter()
        style = "casual" if self.core(cmd="classify_app", bundle_id=app).get("category") == "messenger" else ""
        self.state._last_suggested = []  # stale candidates must not leak into a skipped/short utterance
        prev_ctx = ctx.get("prev_text") or (self.prev[1] if self.prev[0] == app else "")
        draft_ms = 0.0
        if pcm.size >= 1600:  # finishRecognition guard
            vocab, draft_ms = self._route(self._vocab(app, ctx.get("vocab", [])), lang, app)
            t1 += draft_ms / 1000
            r = self.state.transcribe_pcm16k(self.last_pcm, lang, "clean", vocab, app_bundle=app,
                                             style=style, context=prev_ctx[:80])
        else:
            r = {"text": ""}
        if self.legacy_record and r.get("rag_terms") and self.state.recommender is not None:
            self.state.recommender.record_observation(
                r["text"], context=daemon.EngineContext(app=app, lang=daemon._COHERE_LANG_MAP.get(lang, "ko")),
                terms=r["rag_terms"], suggested_terms=getattr(self.state, "_last_suggested", None), is_correction=False)
        t2 = time.perf_counter()
        polished = self.core(cmd="polish", raw_text=r["text"], bundle_id=app, polish_enabled=True)
        out = polished["report"]["cleaned_text"] if r["text"].strip() else ""
        if out:
            self.prev = (app, out)
        if self.state._is_cohere_model_locked():
            cands = list(getattr(self.state, "_last_suggested", []) or [])
        else:  # Qwen: what actually reached the prompt
            seg = next((x for x in r.get("system_prompt", "").split(" | ") if x.startswith("vocab=")), "")
            cands = [c for c in seg[6:].split(", ") if c]
        self.last_timings = {"candidates": cands if self.personal else None, "dsp_ms": round((t1 - t0) * 1000 - draft_ms, 2), "draft_ms": round(draft_ms, 1), "asr_ms": round((t2 - t1) * 1000, 1),
                             "polish_ms": round(polished["polish_ms"], 2), "raw": r["text"],
                             "rag_terms": r.get("rag_terms", []), "dsp_kept": round(pcm.size / max(1, audio.size), 3)}
        return out

    def feedback(self, output: str, corrected: str, ctx: dict) -> None:
        if not self.personal:
            return
        app, lang = ctx.get("app", ""), ctx.get("lang", "Korean")
        kind = "positive" if corrected == output else "correction"
        if kind == "correction":  # PostEditWatcher edit path
            self.core(cmd="analyze_correction", injected_text=output, edited_text=corrected, bundle_id=app)
        self.state.capture_correction(self.last_pcm, corrected, lang, "clean", self._vocab(app, ctx.get("vocab", [])),
                                      app_bundle=app, sample_kind=kind)

    def footprint(self) -> dict:
        disk = sum(f.stat().st_size for f in self.model_dir.rglob("*") if f.is_file())
        import resource
        return {"model_dir": self.model_dir.name, "disk_mb": round(disk / 2**20, 1),
                "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}


class QwenV06(AppHarness):
    model_dir = Path(os.environ.get("IDIOLECT_QWEN_DIR", ROOT / "training/idiolect-asr/export/idiolect-asr-0.6b-koen-v0.6-8bit"))


class CohereTCPGen(AppHarness):
    model_dir = Path(os.environ.get("IDIOLECT_COHERE_DIR", MODELS / "cohere-transcribe-2.0-nano-8bit"))


class CohereTCPGenFullDict(CohereTCPGen):
    """Recommender (Two-Tower + FM, top-8) retrieves over the whole dictionary instead of the app's prefix(5)."""
    route_all = True


class QwenV06Routed(QwenV06):
    """What the app actually ships: draft → phonetic top-5 over the whole dictionary → Qwen vocab= prompt."""
    draft_route = True


class QwenV06FullDict(QwenV06):
    """Whole dictionary routed; daemon keeps the first 14 in list order (no acoustic retriever on this path)."""
    route_all = True


class CohereTCPGenLegacy(CohereTCPGen):
    """TCPGen as shipped in d499fe1: no acoustic veto on copy starts, unconfirmed copies recorded."""
    decode_kw = {"max_base_rank": 10**9}  # no acoustic veto
    legacy_record = True


class CohereStock(CohereTCPGen):
    """Stock Cohere nano weights (no TCPGen/LoRA) + daemon word-RAG harness. One system per process."""

    def reset(self, state_dir: Path) -> None:
        os.environ["IDIOLECT_COHERE_TCPGEN"] = "0"
        super().reset(state_dir)


class QwenV06Off(QwenV06):
    personal = False


class CohereTCPGenOff(CohereTCPGen):
    personal = False


class CohereTCPGenTrace(CohereTCPGenLegacy):
    """Diagnostic: legacy gates (copies fire freely) + per-copy-start trace in last_timings['trace']."""

    def transcribe(self, audio, sr, ctx):
        self._trace = []
        self.decode_kw = {**CohereTCPGenLegacy.decode_kw, "trace": self._trace}
        self.state.nano_tcpgen.decode = functools.partial(self._raw_decode, **self.decode_kw)
        out = super().transcribe(audio, sr, ctx)
        self.last_timings["trace"] = self._trace
        return out

    def reset(self, state_dir):
        super().reset(state_dir)
        self._raw_decode = self.state.nano_tcpgen.decode.func  # unwrap the partial set in reset
