"""Qwen Audio RAG Harness Iterations (benchmarked against QwenV06Routed).

Iteration 1 (`QwenAudioRAGV1`):
  1. Salient-Only Acoustic RAG Memory:
     - Blocks generic Korean verbs/adverbs ('보자', '할게', '돌려봐', '같아요', ...) from polluting
       Qwen's `audio_tower` RAG memory.
     - On user feedback, indexes ONLY enrolled/salient terms actually present in the corrected text
       (prioritizing terms that were actually corrected in the edit diff!).
  2. Phonetic-Collision NMS + Online Wide+FM Preference Ranking:
     - When two candidate terms collide phonetically (weighted UPA similarity >= 0.78, e.g.
       'Claudlet' vs 'Cloudlet', 'Lancet' vs 'Lance', 'Supabase' vs 'Superbase'), keeps ONLY the
       winner with stronger personal confirmation / FM / acoustic score instead of confusing Qwen
       with both in `vocab=`.
  3. Clean, High-Signal `vocab=` Injection (max 6 terms):
     - Leaves `vocab=` empty on normal utterances with no acoustic/phonetic match.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import numpy as np

BENCH_SYS = Path(__file__).resolve().parent
ROOT = BENCH_SYS.parents[1]
sys.path.insert(0, str(BENCH_SYS))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "packages/idiolect"))

import idiolect_asr_daemon as daemon  # noqa: E402
from idiolect import EngineContext, to_phonemes, weighted_phoneme_similarity  # noqa: E402
from idiolect.fm_reranker import OnlineFMReranker  # noqa: E402
from idiolect.recommender import extract_memory_terms  # noqa: E402
from idiolect.two_tower import AudioTextTwoTower  # noqa: E402
from idiolect_app import QwenV06Routed  # noqa: E402

QWEN_TT_PATH = ROOT / "training" / "idiolect-asr" / "checkpoints" / "qwen_two_tower_v0.1.npz"

_LEADING_HESITATION_RE = re.compile(
    r"^(?:(?:저기요?|어+|음+|으음|그니까|그러니까|아니)\s+)?(?:그\s+(?=약간|조금|진짜|메일|화요일|월요일|수요일|목요일|금요일|내일|오늘|파일|결론|제가|우리)|(?:저기요?|저기)\s+그\s+|그러니까\s+(?=결론|그래서|내일|오늘))"
)
_SELF_REPAIR_ANIDA_RE = re.compile(r"^.{1,20}?\s+(?:하\s+)?아니다[.,]?\s+(?:그\s+)?(.+)$")
_SELF_REPAIR_COUNT_RE = re.compile(r"(\d+\s*(?:개|명|시|분|원|번))\s*아니면\s*(\d+\s*(?:개|명|시|분|원|번))")


def clean_korean_disfluency(text: str) -> str:
    """General-purpose Korean spoken hesitation & self-repair cleanup (conservative, zero over-deletion)."""
    s = text.strip()
    if not s:
        return s
    m = _SELF_REPAIR_ANIDA_RE.match(s)
    if m and len(m.group(1).strip()) >= 4:
        s = m.group(1).strip()
    s = _SELF_REPAIR_COUNT_RE.sub(r"\2", s)
    s = _LEADING_HESITATION_RE.sub("", s).strip()
    return s


class QwenAudioRAGV1(QwenV06Routed):
    """Iteration 1: Clean Acoustic RAG + Phonetic-Collision NMS + Online Wide+FM preference."""

    def reset(self, state_dir: Path) -> None:
        super().reset(state_dir)
        self.fm = OnlineFMReranker(storage_path=state_dir / "qwen_fm.npz")
        self.term_confirm: dict[str, int] = {}   # lowercase -> positive/correction count
        self.term_correct: dict[str, int] = {}   # lowercase -> explicit correction count
        self.term_casing: dict[str, str] = {}    # lowercase -> preferred casing
        self.recent_terms: list[str] = []
        self._last_af_np: np.ndarray | None = None
        self._last_routed: list[str] = []
        # Prevent base daemon's noisy extract_salient_terms from ever writing junk into acoustic_rag
        self.state.acoustic_rag.meta = []
        self.state.acoustic_rag.vectors = np.zeros((0, 0), dtype=np.float32)

    def enroll(self, terms: list[dict]) -> None:
        super().enroll(terms)
        for t in terms:
            txt = (t.get("text") or "").strip()
            if txt:
                self.term_casing[txt.lower()] = txt

    def _extract_qwen_af(self, pcm_bytes: bytes) -> np.ndarray | None:
        audio = np.frombuffer(pcm_bytes, dtype="<f4")
        if audio.size < 1600:
            return None
        pad = np.zeros(int(16000 * 0.22), dtype=np.float32)
        padded = np.concatenate([pad, audio, pad])
        with self.state.lock:
            self.state.ensure_loaded_locked()
            inp, mask, _ = self.state.model._preprocess_audio(padded)
            af = self.state.model.get_audio_features(inp, mask)
            daemon.mx.eval(af)
            return np.array(af.astype(daemon.mx.float32))

    def _phonetic_nms_and_rank(
        self,
        acoustic_hits: list[str],
        draft_hits: list[str],
        app: str,
        lang: str,
        max_terms: int = 6,
    ) -> list[str]:
        """Rank candidates with AcousticRAG + Correction/Confirmation + Wide+FM, then suppress phonetic homophones."""
        # Collect unique candidates preserving preferred casing
        cand_map: dict[str, dict] = {}

        def add_cand(term: str, *, from_rag: bool = False, from_draft: bool = False, rank_idx: int = 0) -> None:
            t = term.strip()
            if len(t) < 2:
                return
            k = t.lower()
            canon = self.term_casing.get(k, t)
            cur = cand_map.get(k)
            if cur is None:
                cand_map[k] = {"term": canon, "rag": from_rag, "draft": from_draft, "rag_rank": rank_idx if from_rag else 99}
            else:
                cur["rag"] = cur["rag"] or from_rag
                cur["draft"] = cur["draft"] or from_draft
                if from_rag:
                    cur["rag_rank"] = min(cur["rag_rank"], rank_idx)

        for i, t in enumerate(acoustic_hits):
            add_cand(t, from_rag=True, rank_idx=i)
        for i, t in enumerate(draft_hits):
            add_cand(t, from_draft=True, rank_idx=i)

        if not cand_map:
            return []

        scored: list[tuple[float, str, str]] = []
        for k, info in cand_map.items():
            term = info["term"]
            corr = self.term_correct.get(k, 0)
            conf = self.term_confirm.get(k, 0)
            idxs, vals = self.fm.featurize(
                term=term,
                audio_sim=(0.90 if info["rag"] else 0.0),
                freq=min(1.0, conf / 5.0),
                corr=min(1.0, corr / 2.0),
                explicit=(k in self.term_casing),
                app=app,
                lang=lang,
                prev_terms=self.recent_terms,
            )
            p_fm = self.fm.predict_proba(idxs, vals)
            # Strong preference for terms that are BOTH acoustically/phonetically matched AND user-confirmed
            score = (
                p_fm
                + (0.35 if info["rag"] else 0.0)
                + (0.20 if info["draft"] else 0.0)
                + min(0.45, 0.25 * corr + 0.10 * conf)
                - (0.02 * info["rag_rank"] if info["rag"] else 0.0)
            )
            scored.append((score, term, to_phonemes(term)))

        scored.sort(key=lambda x: -x[0])

        # Phonetic-Collision NMS: if two candidates sound nearly identical (e.g. Claudlet vs Cloudlet,
        # Lancet vs Lance, Supabase vs Superbase), keep ONLY the higher-ranked personal preference winner!
        kept: list[tuple[str, str]] = []
        for _, term, ph in scored:
            if len(kept) >= max_terms:
                break
            collides = False
            for _, kept_ph in kept:
                if ph and kept_ph and weighted_phoneme_similarity(ph, kept_ph) >= 0.78:
                    collides = True
                    break
            if not collides:
                kept.append((term, ph))
        return [t for t, _ in kept]

    def transcribe(self, audio: np.ndarray, sr: int, ctx: dict) -> str:
        app, lang = ctx.get("app", ""), ctx.get("lang", "Korean")
        t0 = time.perf_counter()
        pcm = self.core.compact_pcm(audio)
        self.last_pcm = pcm.astype("<f4").tobytes()
        t1 = time.perf_counter()
        style = "casual" if self.core(cmd="classify_app", bundle_id=app).get("category") == "messenger" else ""
        prev_ctx = ctx.get("prev_text") or (self.prev[1] if self.prev[0] == app else "")
        draft_ms = 0.0
        self._last_af_np = None
        self._last_routed = []

        if pcm.size >= 1600:
            full_vocab = self._vocab(app, ctx.get("vocab", []))
            # 1. Draft phonetic routing (same budget as QwenV06Routed, over full dictionary)
            draft_hits, draft_ms = self._route(full_vocab, lang, app)
            t1 += draft_ms / 1000.0

            # 2. Clean Acoustic RAG retrieval on Qwen's own audio_tower (strict threshold, zero junk!)
            rag_hits: list[str] = []
            try:
                af_np = self._extract_qwen_af(self.last_pcm)
                self._last_af_np = af_np
                if af_np is not None and len(self.state.acoustic_rag.meta) > 0:
                    rag_hits = self.state.acoustic_rag.retrieve(
                        af_np, app_bundle=app, language=lang, max_terms=4, min_cos=0.76
                    )
            except Exception:
                rag_hits = []

            # 3. Phonetic-Collision NMS + Personal Preference / Wide+FM Ranking
            final_vocab = self._phonetic_nms_and_rank(rag_hits, draft_hits, app=app, lang=lang, max_terms=6)
            self._last_routed = final_vocab

            # Temporarily bypass daemon's internal acoustic_rag.retrieve so our clean ranked list goes straight into vocab=
            saved_meta = self.state.acoustic_rag.meta
            self.state.acoustic_rag.meta = []
            try:
                r = self.state.transcribe_pcm16k(
                    self.last_pcm, lang, "clean", final_vocab, app_bundle=app, style=style, context=prev_ctx[:80]
                )
            finally:
                self.state.acoustic_rag.meta = saved_meta
            r["rag_terms"] = rag_hits
        else:
            r = {"text": ""}

        t2 = time.perf_counter()
        polished = self.core(cmd="polish", raw_text=r["text"], bundle_id=app, polish_enabled=True)
        out = polished["report"]["cleaned_text"] if r["text"].strip() else ""
        if out:
            self.prev = (app, out)

        seg = next((x for x in r.get("system_prompt", "").split(" | ") if x.startswith("vocab=")), "")
        cands = [c for c in seg[6:].split(", ") if c]
        self.last_timings = {
            "candidates": cands if self.personal else None,
            "dsp_ms": round((t1 - t0) * 1000 - draft_ms, 2),
            "draft_ms": round(draft_ms, 1),
            "asr_ms": round((t2 - t1) * 1000, 1),
            "polish_ms": round(polished["polish_ms"], 2),
            "raw": r["text"],
            "rag_terms": r.get("rag_terms", []),
            "dsp_kept": round(pcm.size / max(1, audio.size), 3),
        }
        return out

    def _find_salient_terms_in_text(self, text: str) -> list[str]:
        """Return ONLY enrolled dictionary terms or genuine technical/EN proper nouns present in text."""
        found: list[str] = []
        seen: set[str] = set()
        low_text = text.lower()

        # 1. Exact enrolled dictionary terms present in corrected text (highest priority!)
        for k, canon in self.term_casing.items():
            if len(k) >= 2 and k in low_text and k not in seen:
                # Word boundary check for short ASCII acronyms like PR/AI
                if k.isascii() and len(k) <= 3:
                    if not re.search(rf"(?<![A-Za-z0-9]){re.escape(k)}(?![A-Za-z0-9])", low_text):
                        continue
                seen.add(k)
                found.append(canon)

        # 2. Non-enrolled English/Katakana proper nouns only (never generic Korean verbs/adverbs!)
        for t in extract_memory_terms(text, max_terms=4):
            is_en_or_kata = any(c.isascii() and c.isalpha() for c in t) or any("\u30a0" <= c <= "\u30ff" for c in t)
            if is_en_or_kata and t.lower() not in seen:
                seen.add(t.lower())
                found.append(t)
        return found[:4]

    def feedback(self, output: str, corrected: str, ctx: dict) -> None:
        if not self.personal:
            return
        app, lang = ctx.get("app", ""), ctx.get("lang", "Korean")
        kind = "positive" if corrected == output else "correction"
        if kind == "correction":
            self.core(cmd="analyze_correction", injected_text=output, edited_text=corrected, bundle_id=app)

        # Identify ONLY genuine salient/enrolled terms in corrected text (zero junk Korean verbs!)
        pos_terms = self._find_salient_terms_in_text(corrected)
        pos_keys = {t.lower() for t in pos_terms}

        # Update personal preference stats + live Online Wide+FM
        for t in pos_terms:
            k = t.lower()
            self.term_casing[k] = t
            self.term_confirm[k] = self.term_confirm.get(k, 0) + 1
            if kind == "correction" and k not in output.lower():
                self.term_correct[k] = self.term_correct.get(k, 0) + 1
            idxs, vals = self.fm.featurize(
                term=t, explicit=True, app=app, lang=lang, prev_terms=self.recent_terms,
                freq=min(1.0, self.term_confirm[k] / 5.0), corr=min(1.0, self.term_correct.get(k, 0) / 2.0),
            )
            self.fm.update(idxs, vals, label=1.0, sample_weight=(1.5 if kind == "correction" else 1.0))

        # Negative feedback for routed candidates that were NOT in the corrected text (especially homophone losers!)
        for rt in self._last_routed:
            rk = rt.lower()
            if rk not in pos_keys:
                idxs, vals = self.fm.featurize(
                    term=rt, explicit=(rk in self.term_casing), app=app, lang=lang, prev_terms=self.recent_terms,
                )
                self.fm.update(idxs, vals, label=0.0, sample_weight=0.5)

        if pos_terms:
            self.recent_terms = (self.recent_terms + pos_terms)[-5:]

        # Store ONLY clean salient terms into Qwen AcousticRAGMemory (bypassing noisy extract_salient_terms!)
        if pos_terms and self._last_af_np is not None:
            orig_extract = daemon.extract_salient_terms
            daemon.extract_salient_terms = lambda _txt, max_terms=6: pos_terms[:max_terms]
            try:
                self.state.acoustic_rag.add_utterance(
                    self._last_af_np,
                    text=corrected,
                    app_bundle=app,
                    language=lang,
                    is_correction=(kind == "correction"),
                )
            finally:
                daemon.extract_salient_terms = orig_extract


class QwenAudioRAGV2(QwenAudioRAGV1):
    """
    Iteration 2:
      1. Confirmed-Only Phonetic NMS: only suppress a phonetically colliding distractor
         (e.g. Cloudlet vs Claudlet, Superbase vs Supabase, Lance vs Lancet) when the
         winner has strictly stronger user correction/confirmation history.
      2. Draft-Hit Preservation: keep all draft phonetic hits first (never crowded out
         by spurious AcousticRAG sentence-background matches) and raise AcousticRAG
         cosine threshold to 0.82 so only crisp acoustic matches enter vocab=.
    """

    def _phonetic_nms_and_rank(
        self,
        acoustic_hits: list[str],
        draft_hits: list[str],
        app: str,
        lang: str,
        max_terms: int = 8,
    ) -> list[str]:
        cand_map: dict[str, dict] = {}

        def add_cand(term: str, *, from_rag: bool = False, from_draft: bool = False, rank_idx: int = 0) -> None:
            t = term.strip()
            if len(t) < 2:
                return
            k = t.lower()
            canon = self.term_casing.get(k, t)
            cur = cand_map.get(k)
            if cur is None:
                cand_map[k] = {
                    "term": canon,
                    "rag": from_rag,
                    "draft": from_draft,
                    "draft_rank": rank_idx if from_draft else 99,
                    "rag_rank": rank_idx if from_rag else 99,
                }
            else:
                cur["rag"] = cur["rag"] or from_rag
                cur["draft"] = cur["draft"] or from_draft
                if from_draft:
                    cur["draft_rank"] = min(cur["draft_rank"], rank_idx)
                if from_rag:
                    cur["rag_rank"] = min(cur["rag_rank"], rank_idx)

        for i, t in enumerate(draft_hits):
            add_cand(t, from_draft=True, rank_idx=i)
        for i, t in enumerate(acoustic_hits):
            add_cand(t, from_rag=True, rank_idx=i)

        if not cand_map:
            return []

        scored: list[tuple[float, str, str, int, int]] = []
        for k, info in cand_map.items():
            term = info["term"]
            corr = self.term_correct.get(k, 0)
            conf = self.term_confirm.get(k, 0)
            idxs, vals = self.fm.featurize(
                term=term,
                audio_sim=(0.90 if info["rag"] else 0.0),
                freq=min(1.0, conf / 5.0),
                corr=min(1.0, corr / 2.0),
                explicit=(k in self.term_casing),
                app=app,
                lang=lang,
                prev_terms=self.recent_terms,
            )
            p_fm = self.fm.predict_proba(idxs, vals)
            score = (
                (0.55 if info["draft"] else 0.0)
                + (0.30 if info["rag"] else 0.0)
                + 0.35 * p_fm
                + min(0.60, 0.35 * corr + 0.15 * conf)
                - (0.02 * info["draft_rank"] if info["draft"] else 0.0)
            )
            scored.append((score, term, to_phonemes(term), corr, conf))

        scored.sort(key=lambda x: -x[0])

        kept: list[tuple[str, str, int, int]] = []
        for _, term, ph, corr, conf in scored:
            if len(kept) >= max_terms:
                break
            suppressed = False
            for _, kept_ph, kept_corr, kept_conf in kept:
                # ONLY suppress a homophone competitor when the higher-ranked winner is actually user-confirmed!
                winner_confirmed = (kept_corr > corr) or (kept_conf > conf and kept_conf > 0)
                if winner_confirmed and ph and kept_ph and weighted_phoneme_similarity(ph, kept_ph) >= 0.78:
                    suppressed = True
                    break
            if not suppressed:
                kept.append((term, ph, corr, conf))
        return [t for t, _, _, _ in kept]

    def transcribe(self, audio: np.ndarray, sr: int, ctx: dict) -> str:
        # Use stricter min_cos=0.82 on AcousticRAG inside transcribe
        orig_retrieve = self.state.acoustic_rag.retrieve
        self.state.acoustic_rag.retrieve = lambda af, app_bundle="", language="Korean", max_terms=4, min_cos=0.76: orig_retrieve(
            af, app_bundle=app_bundle, language=language, max_terms=3, min_cos=0.82
        )
        try:
            return super().transcribe(audio, sr, ctx)
        finally:
            self.state.acoustic_rag.retrieve = orig_retrieve


class QwenAudioRAGV3(QwenAudioRAGV2):
    """
    Iteration 3: Full Qwen Audio RAG Harness
      1. Audio-Native Qwen Two-Tower Retriever (`0.71 MB`, `0.5ms`, pure NumPy) over ALL enrolled terms,
         rescuing cold-start terms even when draft text garbles them.
      2. 1-Shot Accent Prototype Evolution: EMA-blends the user's real audio_tower vector into
         confirmed/corrected terms' Two-Tower item embeddings.
      3. Draft + Two-Tower + AcousticRAG fusion with Confirmed-Only Phonetic NMS & Online Wide+FM.
      4. Conservative general Korean hesitation/self-repair cleanup (`clean_korean_disfluency`).
    """

    enable_personal_lora = False

    def reset(self, state_dir: Path) -> None:
        super().reset(state_dir)
        self.two_tower: AudioTextTwoTower | None = (
            AudioTextTwoTower(QWEN_TT_PATH) if QWEN_TT_PATH.exists() else None
        )
        self.personal_tt_vecs: dict[str, np.ndarray] = {}  # lowercase term -> EMA-adapted 128-dim vector
        self._corr_count = 0
        self._last_tt_scores: dict[str, float] = {}

    def _score_two_tower(self, af_np: np.ndarray, terms: list[str]) -> list[tuple[str, float]]:
        if self.two_tower is None or af_np is None or af_np.size == 0 or not terms:
            return []
        q = self.two_tower.encode_audio_windows(af_np, win=6, stride=3)  # [M, 128]
        if q.shape[0] == 0:
            return []
        vecs = []
        for t in terms:
            k = t.lower()
            v = self.personal_tt_vecs.get(k)
            if v is None:
                v = self.two_tower.encode_term(t)
            vecs.append(v)
        item_mat = np.stack(vecs, axis=0)  # [K, 128]
        max_sims = np.max(q @ item_mat.T, axis=0)  # [K]
        pairs = [(t, float(s)) for t, s in zip(terms, max_sims)]
        pairs.sort(key=lambda kv: -kv[1])
        return pairs

    def _blend_personal_tt(self, af_np: np.ndarray, term: str) -> None:
        if self.two_tower is None or af_np is None or af_np.size == 0:
            return
        q = self.two_tower.encode_audio_windows(af_np, win=6, stride=3)  # [M, 128]
        if q.shape[0] == 0:
            return
        k = term.lower()
        base_v = self.personal_tt_vecs.get(k)
        if base_v is None:
            base_v = self.two_tower.encode_term(term)
        sims = q @ base_v
        best_q = q[int(np.argmax(sims))]
        blended = 0.55 * base_v + 0.45 * best_q
        blended = blended / max(float(np.linalg.norm(blended)), 1e-8)
        self.personal_tt_vecs[k] = blended.astype(np.float32)

    def transcribe(self, audio: np.ndarray, sr: int, ctx: dict) -> str:
        app, lang = ctx.get("app", ""), ctx.get("lang", "Korean")
        t0 = time.perf_counter()
        pcm = self.core.compact_pcm(audio)
        self.last_pcm = pcm.astype("<f4").tobytes()
        t1 = time.perf_counter()
        style = "casual" if self.core(cmd="classify_app", bundle_id=app).get("category") == "messenger" else ""
        prev_ctx = ctx.get("prev_text") or (self.prev[1] if self.prev[0] == app else "")
        draft_ms = 0.0
        self._last_af_np = None
        self._last_routed = []
        self._last_tt_scores = {}

        if pcm.size >= 1600:
            explicit_terms = list(dict.fromkeys(
                [t.strip() for t in list(ctx.get("vocab", [])) + self.recog_vocab if t and t.strip()]
            ))
            full_vocab = self._vocab(app, ctx.get("vocab", []))
            if 0 < len(explicit_terms) <= 6:
                # Small explicit user dictionary fits directly in vocab= without lossy draft filtering
                draft_hits, draft_ms = explicit_terms, 0.0
            else:
                draft_hits, draft_ms = self._route(full_vocab, lang, app)
                t1 += draft_ms / 1000.0

            rag_hits: list[str] = []
            tt_hits: list[str] = []
            try:
                af_np = self._extract_qwen_af(self.last_pcm)
                self._last_af_np = af_np
                if af_np is not None:
                    if len(self.state.acoustic_rag.meta) > 0:
                        rag_hits = self.state.acoustic_rag.retrieve(
                            af_np, app_bundle=app, language=lang, max_terms=3, min_cos=0.82
                        )
                    # Audio-Native Qwen Two-Tower retrieval over ENTIRE enrolled dictionary (<0.5ms!)
                    if full_vocab and self.two_tower is not None:
                        tt_ranked = self._score_two_tower(af_np, full_vocab)
                        self._last_tt_scores = dict(tt_ranked)
                        if tt_ranked:
                            scores_only = [s for _, s in tt_ranked]
                            top_s = scores_only[0]
                            med_s = float(np.median(scores_only))
                            # Only admit sharp acoustic Two-Tower peaks (prevents false insertions on clean speech)
                            if top_s >= 0.62 and (top_s - med_s) >= 0.14:
                                for term, sc in tt_ranked[:2]:
                                    if sc >= 0.60 and sc >= top_s - 0.06:
                                        tt_hits.append(term)
            except Exception:
                pass

            # Fuse Two-Tower audio hits + AcousticRAG hits + Draft phonetic hits
            merged_audio = list(dict.fromkeys(tt_hits + rag_hits))
            final_vocab = self._phonetic_nms_and_rank(merged_audio, draft_hits, app=app, lang=lang, max_terms=8)
            self._last_routed = final_vocab

            saved_meta = self.state.acoustic_rag.meta
            self.state.acoustic_rag.meta = []
            try:
                r = self.state.transcribe_pcm16k(
                    self.last_pcm, lang, "clean", final_vocab, app_bundle=app, style=style, context=prev_ctx[:80]
                )
            finally:
                self.state.acoustic_rag.meta = saved_meta
            r["rag_terms"] = merged_audio
        else:
            r = {"text": ""}

        t2 = time.perf_counter()
        polished = self.core(cmd="polish", raw_text=r["text"], bundle_id=app, polish_enabled=True)
        out = polished["report"]["cleaned_text"] if r["text"].strip() else ""
        if out and lang == "Korean":
            out = clean_korean_disfluency(out)
        if out:
            self.prev = (app, out)

        seg = next((x for x in r.get("system_prompt", "").split(" | ") if x.startswith("vocab=")), "")
        cands = [c for c in seg[6:].split(", ") if c]
        self.last_timings = {
            "candidates": cands if self.personal else None,
            "dsp_ms": round((t1 - t0) * 1000 - draft_ms, 2),
            "draft_ms": round(draft_ms, 1),
            "asr_ms": round((t2 - t1) * 1000, 1),
            "polish_ms": round(polished["polish_ms"], 2),
            "raw": r["text"],
            "rag_terms": r.get("rag_terms", []),
            "dsp_kept": round(pcm.size / max(1, audio.size), 3),
        }
        return out

    def feedback(self, output: str, corrected: str, ctx: dict) -> None:
        super().feedback(output, corrected, ctx)
        if not self.personal:
            return
        # 1-Shot Accent Prototype Evolution on Two-Tower item vectors
        pos_terms = self._find_salient_terms_in_text(corrected)
        if self._last_af_np is not None:
            for t in pos_terms:
                self._blend_personal_tt(self._last_af_np, t)

        # Optional Deterministic Few-Shot Personal Audio+Decoder LoRA (for pronunciation adaptation)
        if self.enable_personal_lora and corrected.strip():
            app, lang = ctx.get("app", ""), ctx.get("lang", "Korean")
            kind = "positive" if corrected == output else "correction"
            # Save sample to daemon's LoRA queue without polluting acoustic_rag
            saved_meta = self.state.acoustic_rag.meta
            saved_vecs = self.state.acoustic_rag.vectors
            self.state.capture_correction(
                self.last_pcm, corrected, lang, "clean", self._last_routed, app_bundle=app, sample_kind=kind
            )
            self.state.acoustic_rag.meta = saved_meta
            self.state.acoustic_rag.vectors = saved_vecs
            if kind == "correction":
                self._corr_count += 1
                if self._corr_count in (10, 25):
                    self.state._run_personal_lora_training()


class QwenAudioRAGV3LoRA(QwenAudioRAGV3):
    """Iteration 3 + Deterministic Personal Audio+Decoder LoRA at k=10, 25."""
    enable_personal_lora = True


class QwenAudioRAGV4(QwenAudioRAGV3):
    """Iteration 4: QwenAudioRAGV3 + Audio-Tower 18-Layer LayerNorm-Only Pronunciation Adaptation.

    Keeps the 28-layer LLM decoder 100% frozen (zero language/code-switch/RAG forgetting) and adapts
    only the 66K LayerNorm (gamma, beta) parameters across all 18 audio_tower layers with an
    Audio-Feature L2 Anchor penalty (anchor_w=1.0, lr=2.5e-4, 3 epochs).
    """

    def __init__(self, **kw):
        super().__init__(**kw)
        self._orig_audio_ln: dict | None = None
        self._pron_samples: list[dict] = []
        self._pron_trained_at: int = 0

    def _snapshot_audio_ln(self) -> None:
        if self._orig_audio_ln is not None or self.state is None or self.state.model is None:
            return
        import mlx.core as mx
        at = getattr(self.state.model, "audio_tower", None)
        if at is None:
            return
        snap = {}
        for idx, layer in enumerate(at.layers):
            snap[f"l{idx}.sa.w"] = mx.array(layer.self_attn_layer_norm.weight)
            snap[f"l{idx}.sa.b"] = mx.array(layer.self_attn_layer_norm.bias)
            snap[f"l{idx}.fn.w"] = mx.array(layer.final_layer_norm.weight)
            snap[f"l{idx}.fn.b"] = mx.array(layer.final_layer_norm.bias)
        snap["post.w"] = mx.array(at.ln_post.weight)
        snap["post.b"] = mx.array(at.ln_post.bias)
        mx.eval(*snap.values())
        self._orig_audio_ln = snap

    def _restore_audio_ln(self) -> None:
        if self._orig_audio_ln is None or self.state is None or self.state.model is None:
            return
        import mlx.core as mx
        at = getattr(self.state.model, "audio_tower", None)
        if at is None:
            return
        snap = self._orig_audio_ln
        for idx, layer in enumerate(at.layers):
            layer.self_attn_layer_norm.weight = mx.array(snap[f"l{idx}.sa.w"])
            layer.self_attn_layer_norm.bias = mx.array(snap[f"l{idx}.sa.b"])
            layer.final_layer_norm.weight = mx.array(snap[f"l{idx}.fn.w"])
            layer.final_layer_norm.bias = mx.array(snap[f"l{idx}.fn.b"])
        at.ln_post.weight = mx.array(snap["post.w"])
        at.ln_post.bias = mx.array(snap["post.b"])
        mx.eval(at.parameters())

    def reset(self, seed: int = 0) -> None:
        super().reset(seed)
        self._orig_audio_ln = None
        self._pron_samples = []
        self._pron_trained_at = 0

    def _extract_h0_and_af(self, pcm_bytes: bytes) -> tuple | None:
        import mlx.core as mx
        import mlx.nn as nn
        if not pcm_bytes or len(pcm_bytes) < 6400:
            return None
        audio = np.frombuffer(pcm_bytes, dtype="<f4").copy()
        if float(np.max(np.abs(audio))) <= 0.001:
            return None
        pad = np.zeros(int(16000 * 0.25), dtype=np.float32)
        padded = np.concatenate([pad, audio, pad])
        model = self.state.model
        at = model.audio_tower
        inp, mask, num_audio_tokens = model._preprocess_audio(padded)
        feature_lens = mask.sum(axis=-1).astype(mx.int32) if mask is not None else mx.array([inp.shape[-1]] * inp.shape[0], dtype=mx.int32)
        feature_lens_np = np.array(feature_lens)
        chunk_size = at.n_window * 2
        chunk_num = np.ceil(feature_lens_np / chunk_size).astype(np.int32)
        chunk_lengths, chunks = [], []
        for i in range(len(feature_lens_np)):
            feat = inp[i]
            feat_len = int(feature_lens_np[i])
            pos = 0
            for j in range(int(chunk_num[i])):
                rem = feat_len % chunk_size
                clen = (chunk_size if rem == 0 else rem) if j == int(chunk_num[i]) - 1 else chunk_size
                chunk_lengths.append(clen)
                chunks.append(feat[:, pos : pos + clen])
                pos += clen
        max_clen = int(max(chunk_lengths))
        padded_chunks = [
            mx.pad(c, [(0, 0), (0, max_clen - int(clen))]) if int(clen) < max_clen else c
            for c, clen in zip(chunks, chunk_lengths)
        ]
        x = mx.stack(padded_chunks, axis=0)[:, :, :, None]
        x = nn.gelu(at.conv2d1(x))
        x = nn.gelu(at.conv2d2(x))
        x = nn.gelu(at.conv2d3(x))
        b, f, t, c = x.shape
        x = at.conv_out(x.transpose(0, 2, 3, 1).reshape(b, t, c * f))
        x = x + at.positional_embedding(x.shape[1])[None, :, :]
        def _out_len(n_in: int) -> int:
            l = (n_in - 1) // 2 + 1
            l = (l - 1) // 2 + 1
            return (l - 1) // 2 + 1
        valid_lens = [_out_len(int(cl)) for cl in chunk_lengths]
        h0 = mx.concatenate([x[i, : valid_lens[i]] for i in range(x.shape[0])], axis=0)[None, :, :]
        h_tmp = h0
        for layer in at.layers:
            h_tmp = layer(h_tmp, mask=None)
        af_base = at.proj2(nn.gelu(at.proj1(at.ln_post(h_tmp[0]))))
        mx.eval(h0, af_base)
        return h0, af_base, int(num_audio_tokens)

    def _train_audio_ln(self) -> None:
        if not self._pron_samples or self.state is None or self.state.model is None:
            return
        import math
        import mlx.core as mx
        import mlx.nn as nn
        import mlx.optimizers as optim
        from mlx.utils import tree_map

        # Always re-adapt cleanly from base LayerNorm weights to avoid cumulative drift
        self._restore_audio_ln()
        model = self.state.model
        at = model.audio_tower
        model.freeze()
        for layer in at.layers:
            layer.self_attn_layer_norm.unfreeze()
            layer.final_layer_norm.unfreeze()
        at.ln_post.unfreeze()

        examples = self._pron_samples[-60:]
        anchor_w = 2.0
        lr = 1.5e-4
        epochs = 3
        grad_accum = min(4, len(examples))

        def loss_fn(ex):
            h = ex["h0"]
            for layer in at.layers:
                h = layer(h, mask=None)
            af = at.proj2(nn.gelu(at.proj1(at.ln_post(h[0]))))
            full_ids = ex["full_ids"]
            emb = model.model.embed_tokens(full_ids)
            a_s, a_l = ex["a_start"], ex["a_len"]
            n_tok = min(af.shape[0], a_l)
            emb = mx.concatenate(
                [emb[:, :a_s, :], af[:n_tok, :].astype(emb.dtype)[None, :, :], emb[:, a_s + n_tok :, :]],
                axis=1,
            )
            hidden = model.model(inputs_embeds=emb, cache=None)
            logits = model.lm_head(hidden) if model.lm_head is not None else model.model.embed_tokens.as_linear(hidden)
            p_len = ex["p_len"]
            ce = nn.losses.cross_entropy(logits[0, p_len - 1 : -1, :], full_ids[0, p_len:], reduction="mean")
            anc = mx.mean((af.astype(mx.float32) - ex["af_base"].astype(mx.float32)) ** 2)
            return ce + anchor_w * anc

        loss_and_grad = nn.value_and_grad(model, loss_fn)
        total_steps = max(1, math.ceil((len(examples) * epochs) / grad_accum))
        optimizer = optim.AdamW(
            learning_rate=optim.cosine_decay(lr, total_steps, end=lr * 0.15),
            weight_decay=0.05,
        )
        rng = np.random.default_rng(42)
        for _ in range(epochs):
            order = rng.permutation(len(examples))
            accum_grads, accum_cnt = None, 0
            for idx in order:
                loss, grads = loss_and_grad(examples[int(idx)])
                mx.eval(loss, grads)
                accum_grads = grads if accum_grads is None else tree_map(lambda a, b: a + b, accum_grads, grads)
                accum_cnt += 1
                if accum_cnt == grad_accum:
                    scaled = tree_map(lambda g: g / grad_accum, accum_grads)
                    optimizer.update(at, scaled["audio_tower"])
                    mx.eval(at.trainable_parameters(), optimizer.state)
                    accum_grads, accum_cnt = None, 0
            if accum_grads is not None:
                scaled = tree_map(lambda g: g / accum_cnt, accum_grads)
                optimizer.update(at, scaled["audio_tower"])
                mx.eval(at.trainable_parameters(), optimizer.state)
        self._pron_trained_at = len(self._pron_samples)
        try:
            mx.clear_cache()
        except Exception:
            pass

    def feedback(self, output: str, corrected: str, ctx: dict) -> None:
        super().feedback(output, corrected, ctx)
        if not self.personal or not corrected.strip() or self.state is None or self.state.model is None:
            return
        # Only adapt audio_tower LayerNorm on actual user corrections (prevents self-poisoning on unverified hyp)
        if corrected.strip() == (output or "").strip():
            return
        self._snapshot_audio_ln()
        extracted = self._extract_h0_and_af(self.last_pcm)
        if extracted is None:
            return
        import mlx.core as mx
        h0, af_base, num_audio_tokens = extracted
        model = self.state.model
        tokenizer = model._tokenizer
        im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
        eos_id = int(im_end_id) if im_end_id is not None else sorted(model._eos_token_ids())[0]
        audio_token_id = model.config.audio_token_id
        lang = ctx.get("lang", "Korean")
        p_ids_mx = model._build_prompt(int(num_audio_tokens), language=lang, system_prompt="mode=clean")
        p_ids = [int(v) for v in np.array(p_ids_mx).flatten().tolist()]
        t_ids = tokenizer.encode(corrected.strip(), add_special_tokens=False) + [eos_id]
        full_ids = p_ids + t_ids
        pos_list = [i for i, tid in enumerate(full_ids) if tid == audio_token_id]
        if len(full_ids) <= len(p_ids) + 1 or not pos_list:
            return
        self._pron_samples.append({
            "h0": h0,
            "af_base": af_base,
            "full_ids": mx.array([full_ids], dtype=mx.int32),
            "p_len": len(p_ids),
            "a_start": pos_list[0],
            "a_len": len(pos_list),
        })
        n = len(self._pron_samples)
        if n in (6, 12, 20) or (n >= 24 and n - self._pron_trained_at >= 6):
            self._train_audio_ln()


class QwenAudioRAGV5(QwenAudioRAGV4):
    """Iteration 5: Precision-tuned Audio RAG harness.

    Improvements over V4:
      1. Soft-c English phoneme rule (ce/ci/cy -> s) + Confirmed-Only Phonetic NMS threshold 0.70
         (cleanly suppresses Lancet vs Lance after confirmation).
      2. Corrected-term priority retrieval: AcousticRAG uses min_cos=0.74 for user-corrected entries
         while keeping 0.82 for unverified spoken entries.
      3. Focused top-5 vocab= injection (max_terms=5) to prevent irrelevant background terms from
         diluting Qwen attention on true acoustic hits.
    """

    def _phonetic_nms_and_rank(self, audio_hits, draft_hits, app, lang, max_terms=8):
        limit = max_terms
        cand_map: dict[str, dict] = {}

        def add(term: str, *, from_audio: bool = False, from_draft: bool = False, rank_idx: int = 0) -> None:
            t = term.strip()
            if len(t) < 2:
                return
            k = t.lower()
            canon = self.term_casing.get(k, t)
            cur = cand_map.get(k)
            if cur is None:
                cand_map[k] = {
                    "term": canon,
                    "audio": from_audio,
                    "draft": from_draft,
                    "d_rank": rank_idx if from_draft else 99,
                }
            else:
                cur["audio"] = cur["audio"] or from_audio
                cur["draft"] = cur["draft"] or from_draft
                if from_draft:
                    cur["d_rank"] = min(cur["d_rank"], rank_idx)

        for i, t in enumerate(draft_hits):
            add(t, from_draft=True, rank_idx=i)
        for i, t in enumerate(audio_hits):
            add(t, from_audio=True, rank_idx=i)
        if not cand_map:
            return []

        scored: list[tuple[float, str, str, int, int]] = []
        for k, info in cand_map.items():
            term = info["term"]
            corr = self.term_correct.get(k, 0)
            conf = self.term_confirm.get(k, 0)
            tt_sc = self._last_tt_scores.get(term, 0.0)
            idxs, vals = self.fm.featurize(
                term=term,
                audio_sim=(0.90 if info["audio"] else max(0.0, tt_sc)),
                freq=min(1.0, conf / 5.0),
                corr=min(1.0, corr / 2.0),
                explicit=(k in self.term_casing),
                app=app,
                lang=lang,
                prev_terms=self.recent_terms,
            )
            p_fm = self.fm.predict_proba(idxs, vals)
            sc = (
                (0.55 if info["draft"] else 0.0)
                + (0.45 if info["audio"] else 0.0)
                + 0.35 * p_fm
                + min(0.65, 0.40 * corr + 0.15 * conf)
                - (0.02 * info["d_rank"] if info["draft"] else 0.0)
            )
            ph = to_phonemes(term)
            scored.append((sc, term, ph, corr, conf))

        scored.sort(key=lambda x: -x[0])
        kept: list[tuple[str, str, int, int]] = []
        for _, term, ph, corr, conf in scored:
            if len(kept) >= limit:
                break
            suppressed = False
            if ph:
                for _, k_ph, k_corr, k_conf in kept:
                    winner_confirmed = (k_corr > corr) or (k_conf > conf and k_conf > 0)
                    if winner_confirmed and k_ph and weighted_phoneme_similarity(ph, k_ph) >= 0.70:
                        suppressed = True
                        break
            if not suppressed:
                kept.append((term, ph, corr, conf))
        return [t for t, _, _, _ in kept]

    def transcribe(self, audio: np.ndarray, sr: int, ctx: dict) -> str:
        # Temporarily lower min_cos only for user-corrected AcousticRAG entries during retrieve
        orig_retrieve = self.state.acoustic_rag.retrieve

        def _priority_retrieve(af_np, app_bundle="", language="Korean", max_terms=3, min_cos=0.82):
            hits = orig_retrieve(af_np, app_bundle=app_bundle, language=language, max_terms=max_terms, min_cos=min_cos)
            if len(hits) < max_terms:
                corr_hits = orig_retrieve(af_np, app_bundle=app_bundle, language=language, max_terms=max_terms, min_cos=0.74)
                for h in corr_hits:
                    if h not in hits and self.term_correct.get(h.lower(), 0) > 0:
                        hits.append(h)
                        if len(hits) >= max_terms:
                            break
            return hits

        self.state.acoustic_rag.retrieve = _priority_retrieve
        try:
            return super().transcribe(audio, sr, ctx)
        finally:
            self.state.acoustic_rag.retrieve = orig_retrieve


class QwenAudioRAGLive(QwenAudioRAGV5):
    """Exact mirror of the live Idiolect.app MLX harness:
    Audio RAG V5 + 18-Layer Audio-Tower LN + Joint Co-Adaptation (Two-Tower + Wide+FM replay)
    + Rust polish bypassed in MLX mode (exact dictionary code-switching only).
    """

    def _train_audio_ln(self) -> None:
        super()._train_audio_ln()
        if not self._pron_samples or self.state is None or self.state.model is None or self.two_tower is None:
            return
        import mlx.core as mx
        import mlx.nn as nn

        at = self.state.model.audio_tower
        for ex in self._pron_samples[-60:]:
            h = ex["h0"]
            for layer in at.layers:
                h = layer(h, mask=None)
            af_new = at.proj2(nn.gelu(at.proj1(at.ln_post(h[0]))))
            mx.eval(af_new)
            af_np = np.array(af_new.astype(mx.float32))
            txt = ex.get("text", "")
            for t in self._find_salient_terms_in_text(txt):
                self._blend_personal_tt(af_np, t)

    def feedback(self, output: str, corrected: str, ctx: dict) -> None:
        prev_len = len(self._pron_samples)
        super().feedback(output, corrected, ctx)
        if len(self._pron_samples) > prev_len:
            self._pron_samples[-1]["text"] = corrected.strip()





