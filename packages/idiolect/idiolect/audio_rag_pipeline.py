"""Personalized Audio RAG Pipeline: Two-Tower Retrieval + 1-Shot Accent EMA + Wide+FM Reranking + Confirmed-Only Phonetic NMS.

Model-agnostic, OS-independent pure NumPy personalization engine that plugs into any ASR model
providing frame-level audio encoder features (e.g., Qwen3-ASR audio_tower `[T, 1024]`).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Iterable

import numpy as np

from .fm_reranker import OnlineFMReranker
from .phoneme import to_phonemes, weighted_phoneme_similarity
from .recommender import extract_memory_terms
from .two_tower import AudioTextTwoTower


def _chmod_safe(path: Path, mode: int) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


_KO_RESCUE_PARTICLES = (
    "에서는", "으로는", "에서", "으로", "부터", "까지", "처럼", "보다", "이랑", "하고",
    "은", "는", "이", "가", "을", "를", "의", "에", "로", "도", "만", "랑", "와", "과",
)


def _strip_ko_rescue_particle(token: str) -> tuple[str, str]:
    for p in _KO_RESCUE_PARTICLES:
        if len(token) >= len(p) + 2 and token.endswith(p):
            return token[: -len(p)], p
    return token, ""


def audio_verified_post_rescue(
    text: str,
    audio_candidates: Iterable[str],
    *,
    min_ph_sim: float = 0.72,
) -> str:
    """Dual-verified phonetic rescue: ONLY rescues decoded tokens that match an audio-retrieved
    candidate with high phoneme similarity (supports 1-word and 2-word split loanword spans)."""
    if not text or not audio_candidates:
        return text
    low_text = text.lower()
    active_cands = [
        (c.strip(), to_phonemes(c.strip()))
        for c in audio_candidates
        if c and c.strip() and c.strip().lower() not in low_text
    ]
    active_cands = [(c, ph) for c, ph in active_cands if ph]
    if not active_cands:
        return text

    out = text.split()
    used_cands: set[str] = set()

    # Pass 1: 2-word split misrecognitions (e.g. "투 타워" -> "Two-Tower")
    i = 0
    while i < len(out) - 1:
        w1 = out[i]
        w2_raw = out[i + 1]
        m_punc = re.match(r"^(.+?)([.,?!]*)$", w2_raw)
        w2_core, punc = (m_punc.group(1), m_punc.group(2)) if m_punc else (w2_raw, "")
        w2_stem, particle = _strip_ko_rescue_particle(w2_core)
        span_ph = to_phonemes(w1 + w2_stem)
        best_c, best_s = None, 0.0
        if span_ph and len(span_ph) >= 4:
            for c, c_ph in active_cands:
                if c in used_cands:
                    continue
                sim = weighted_phoneme_similarity(span_ph, c_ph)
                if sim > best_s:
                    best_s, best_c = sim, c
        if best_c is not None and best_s >= min_ph_sim + 0.04:
            out[i] = best_c + particle + punc
            out.pop(i + 1)
            used_cands.add(best_c)
            continue
        i += 1

    # Pass 2: 1-word phonetic misrecognitions (e.g. "클로드렛" -> "Claudlet")
    for idx, w in enumerate(out):
        m_punc = re.match(r"^(.+?)([.,?!]*)$", w)
        core, punc = (m_punc.group(1), m_punc.group(2)) if m_punc else (w, "")
        stem, particle = _strip_ko_rescue_particle(core)
        if len(stem) < 2:
            continue
        s_ph = to_phonemes(stem)
        if not s_ph or len(s_ph) < 3:
            continue
        best_c, best_s = None, 0.0
        for c, c_ph in active_cands:
            if c in used_cands:
                continue
            sim = weighted_phoneme_similarity(s_ph, c_ph)
            if sim > best_s:
                best_s, best_c = sim, c
        if best_c is not None and best_s >= min_ph_sim:
            out[idx] = best_c + particle + punc
            used_cands.add(best_c)

    return " ".join(out)


def extract_salient_rag_terms(
    text: str,
    known_casing: dict[str, str] | None = None,
    vocab_list: Iterable[str] = (),
    max_terms: int = 4,
    include_korean_nouns: bool = False,
) -> list[str]:
    """Extract salient proper/domain terms (blocks generic Korean verb/adverb pollution).

    When `include_korean_nouns=True` (e.g. confirmed user corrections), clean Korean
    nouns / proper nouns returned by `extract_memory_terms` are also kept so pure-Korean
    corrections like "팀호 -> 티모" are stored in Acoustic RAG instead of being dropped.
    """
    found: list[str] = []
    seen: set[str] = set()
    low = text.lower()

    known = dict(known_casing or {})
    for v in vocab_list:
        if v and v.strip():
            known[v.strip().lower()] = v.strip()

    for k, canon in known.items():
        if len(k) >= 2 and k in low and k not in seen:
            if k.isascii() and len(k) <= 3:
                if not re.search(rf"(?<![A-Za-z0-9]){re.escape(k)}(?![A-Za-z0-9])", low):
                    continue
            seen.add(k)
            found.append(canon)

    for t in extract_memory_terms(text, max_terms=max_terms, min_ko_len=(2 if include_korean_nouns else 3)):
        is_en_or_kata = any(c.isascii() and c.isalpha() for c in t) or any(
            "\u30a0" <= c <= "\u30ff" for c in t
        )
        is_ko_noun = include_korean_nouns and len(t) >= 2 and any("\uac00" <= c <= "\ud7a3" for c in t)
        if (is_en_or_kata or is_ko_noun) and t.lower() not in seen:
            seen.add(t.lower())
            found.append(t)

    return found[:max_terms]


class AudioRAGPipeline:
    """End-to-end 3-stage personalized Audio RAG recommender (Retrieval -> Wide+FM Ranking -> Phonetic NMS).

    Stages:
      1. Retrieval (<0.5ms): Audio-Text Two-Tower with sharp peak guard + 1-Shot Accent EMA prototypes.
      2. Ranking (<0.2ms): Online Wide+FM reranker using (app x term, prev x term, lang x term) crosses.
      3. Re-ranking: Confirmed-Only Phonetic NMS suppresses phonetically colliding distractors once
         the user has confirmed or corrected the preferred spelling.
    """

    def __init__(
        self,
        storage_dir: str | Path,
        two_tower_path: str | Path | None = None,
        pref_filename: str = "qwen_pref.json",
        tt_vecs_filename: str = "qwen_tt_personal.npz",
        fm_filename: str = "qwen_fm.npz",
    ) -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        _chmod_safe(self.storage_dir, 0o700)

        self.pref_path = self.storage_dir / pref_filename
        self.tt_vecs_path = self.storage_dir / tt_vecs_filename
        self.fm = OnlineFMReranker(storage_path=self.storage_dir / fm_filename)
        self.two_tower: AudioTextTwoTower | None = None
        if two_tower_path is not None and Path(two_tower_path).exists():
            self.load_two_tower(two_tower_path)

        self.confirm: dict[str, int] = {}
        self.correct: dict[str, int] = {}
        self.casing: dict[str, str] = {}
        self.recent_terms: list[str] = []
        self.personal_tt: dict[str, np.ndarray] = {}
        self._last_suggested: list[str] = []
        # Online-learned ranking weights [w_vocab, w_audio, w_fm, w_hist] (replaces fixed magic numbers)
        self.rank_w = np.array([0.55, 0.30, 0.35, 0.35], dtype=np.float32)
        self._rank_updates: int = 0
        self._last_rank_feats: dict[str, np.ndarray] = {}
        self.load()

    def load_two_tower(self, weights_path: str | Path) -> bool:
        p = Path(weights_path)
        if not p.exists():
            return False
        try:
            self.two_tower = AudioTextTwoTower(p)
            return True
        except Exception:
            self.two_tower = None
            return False

    def load(self) -> None:
        if self.pref_path.exists():
            try:
                d = json.loads(self.pref_path.read_text(encoding="utf-8"))
                self.confirm = {str(k): int(v) for k, v in (d.get("confirm") or {}).items()}
                self.correct = {str(k): int(v) for k, v in (d.get("correct") or {}).items()}
                self.casing = {str(k): str(v) for k, v in (d.get("casing") or {}).items()}
                rw = d.get("rank_w")
                if isinstance(rw, list) and len(rw) == 4:
                    self.rank_w = np.array([float(x) for x in rw], dtype=np.float32)
                self._rank_updates = int(d.get("rank_updates", 0))
            except Exception:
                pass
        if self.tt_vecs_path.exists():
            try:
                with np.load(self.tt_vecs_path) as z:
                    self.personal_tt = {k: z[k].astype(np.float32) for k in z.files}
            except Exception:
                pass

    def save(self) -> None:
        try:
            self.pref_path.write_text(
                json.dumps(
                    {
                        "confirm": self.confirm,
                        "correct": self.correct,
                        "casing": self.casing,
                        "rank_w": [round(float(x), 4) for x in self.rank_w],
                        "rank_updates": self._rank_updates,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            _chmod_safe(self.pref_path, 0o600)
        except Exception:
            pass
        if self.personal_tt:
            try:
                np.savez(
                    self.tt_vecs_path,
                    **{k: v.astype(np.float16) for k, v in self.personal_tt.items()},
                )
                _chmod_safe(self.tt_vecs_path, 0o600)
            except Exception:
                pass
        try:
            self.fm.save()
        except Exception:
            pass

    def clear_personal_vectors(self) -> None:
        self.personal_tt.clear()
        try:
            self.tt_vecs_path.unlink(missing_ok=True)
        except OSError:
            pass

    def two_tower_hits(
        self,
        af_np: np.ndarray,
        pool_terms: list[str],
        *,
        use_zscore_guard: bool = True,
        wins: tuple[int, ...] = (4, 6, 9),
        top_k: int = 4,
    ) -> list[str]:
        if self.two_tower is None or af_np is None or af_np.size == 0 or not pool_terms:
            return []
        q_parts = []
        for w in wins:
            stride = max(2, w // 2)
            qw = self.two_tower.encode_audio_windows(af_np, win=w, stride=stride)
            if qw.shape[0] > 0:
                q_parts.append(qw)
        if not q_parts:
            return []
        q = np.vstack(q_parts)
        vecs = [
            self.personal_tt.get(t.lower(), self.two_tower.encode_term(t))
            for t in pool_terms
        ]
        item_mat = np.stack(vecs, axis=0)
        max_sims = np.max(q @ item_mat.T, axis=0)
        ranked = sorted(zip(pool_terms, [float(s) for s in max_sims]), key=lambda kv: -kv[1])
        if not ranked:
            return []
        scores_only = [s for _, s in ranked]
        top_s = scores_only[0]
        if use_zscore_guard and len(scores_only) >= 4:
            mean_s = float(np.mean(scores_only))
            std_s = max(float(np.std(scores_only)), 1e-4)
            z_top = (top_s - mean_s) / std_s
            if top_s < 0.54 or z_top < 1.50:
                return []
            return [
                t
                for t, sc in ranked[:top_k]
                if sc >= 0.52 and (sc - mean_s) / std_s >= 1.35 and sc >= top_s - 0.08
            ]
        med_s = float(np.median(scores_only))
        if top_s < 0.62 or (top_s - med_s) < 0.14:
            return []
        return [t for t, sc in ranked[:2] if sc >= 0.60 and sc >= top_s - 0.06]

    def blend_accent_prototype(
        self,
        af_np: np.ndarray,
        term: str,
        *,
        is_correction: bool = False,
        adaptive_alpha: bool = True,
    ) -> bool:
        if self.two_tower is None or af_np is None or af_np.size == 0:
            return False
        q = self.two_tower.encode_audio_windows(af_np, win=6, stride=3)
        if q.shape[0] == 0:
            return False
        k = term.lower()
        std_v = self.two_tower.encode_term(term)
        base_v = self.personal_tt.get(k, std_v)
        sims = q @ base_v
        best_q = q[int(np.argmax(sims))]
        if adaptive_alpha:
            # Empirical Bayes count-based shrinkage (Zero Hard-Drop: every real sample is accepted smoothly)
            n_obs = max(1, self.confirm.get(k, 1))
            obs_w = 1.5 if is_correction else 1.0
            alpha = obs_w / (1.0 + n_obs + (obs_w - 1.0))
        else:
            alpha = 0.45
        # Gentle elastic tether to standard phoneme anchor prevents unbounded long-term drift
        blended = (1.0 - alpha) * base_v + alpha * best_q + 0.08 * std_v
        blended = blended / max(float(np.linalg.norm(blended)), 1e-8)
        self.personal_tt[k] = blended.astype(np.float32)
        return True

    @staticmethod
    def _is_valid_misheard_term(term: str) -> bool:
        mt = (term or "").strip()
        return 2 <= len(mt) <= 18 and len(mt.split()) <= 2

    def push_away_misheard_prototype(
        self,
        af_np: np.ndarray | None,
        misheard_term: str,
        *,
        pos_term: str = "",
    ) -> bool:
        """Contrastive Push: nudge a misheard distractor's prototype away from this spoken audio window.

        Attenuates automatically via `confirm[neg_k]` with a gentle elastic tether to the standard phoneme anchor.
        """
        if self.two_tower is None or af_np is None or af_np.size == 0:
            return False
        mt = (misheard_term or "").strip()
        if not self._is_valid_misheard_term(mt):
            return False
        neg_k = mt.lower()
        pos_clean = (pos_term or "").strip()
        pos_k = pos_clean.lower()
        if pos_k and neg_k == pos_k:
            return False

        q = self.two_tower.encode_audio_windows(af_np, win=6, stride=3)
        if q.shape[0] == 0:
            return False

        std_neg = self.two_tower.encode_term(mt)
        v_neg = self.personal_tt.get(neg_k, std_neg)
        v_pos = self.personal_tt.get(pos_k, self.two_tower.encode_term(pos_clean)) if pos_clean else v_neg
        probe = 0.5 * v_pos + 0.5 * v_neg
        best_q = q[int(np.argmax(q @ probe))]

        beta = 0.25 / (1.0 + 0.5 * self.confirm.get(neg_k, 0))
        v_neg_new = v_neg - beta * best_q + 0.05 * std_neg
        nrm = float(np.linalg.norm(v_neg_new))
        if nrm < 1e-6:
            return False
        self.personal_tt[neg_k] = (v_neg_new / nrm).astype(np.float32)
        return True

    def _update_rank_weights(self, x: np.ndarray, label: float, sample_weight: float = 1.0) -> None:
        """Online regularized logistic update for self.rank_w ([w_vocab, w_audio, w_fm, w_hist])."""
        logit = float(np.dot(self.rank_w, x)) - 0.65
        p = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -12.0, 12.0))))
        err = (p - label) * sample_weight
        lr = 0.08 / (1.0 + 0.03 * self._rank_updates)
        prior = np.array([0.55, 0.30, 0.35, 0.35], dtype=np.float32)
        grad = err * x + 0.02 * (self.rank_w - prior)
        self.rank_w = np.clip(self.rank_w - lr * grad, 0.05, 1.50).astype(np.float32)
        self._rank_updates += 1

    def rank_and_nms(
        self,
        audio_hits: list[str],
        vocab_hits: list[str],
        app_bundle: str = "",
        language: str = "Korean",
        max_terms: int = 8,
    ) -> list[str]:
        cand_map: dict[str, dict] = {}

        def add(term: str, *, from_audio: bool = False, from_vocab: bool = False, rank_idx: int = 0) -> None:
            t = term.strip()
            if len(t) < 2:
                return
            k = t.lower()
            canon = self.casing.get(k, t)
            cur = cand_map.get(k)
            if cur is None:
                cand_map[k] = {
                    "term": canon,
                    "audio": from_audio,
                    "vocab": from_vocab,
                    "v_rank": rank_idx if from_vocab else 99,
                }
            else:
                cur["audio"] = cur["audio"] or from_audio
                cur["vocab"] = cur["vocab"] or from_vocab
                if from_vocab:
                    cur["v_rank"] = min(cur["v_rank"], rank_idx)

        for i, t in enumerate(vocab_hits):
            add(t, from_vocab=True, rank_idx=i)
        for i, t in enumerate(audio_hits):
            add(t, from_audio=True, rank_idx=i)
        if not cand_map:
            return []

        scored: list[tuple[float, str, str, int, int]] = []
        self._last_rank_feats = {}
        for k, info in cand_map.items():
            term = info["term"]
            corr = self.correct.get(k, 0)
            conf = self.confirm.get(k, 0)
            idxs, vals = self.fm.featurize(
                term=term,
                audio_sim=(0.90 if info["audio"] else 0.0),
                freq=min(1.0, conf / 5.0),
                corr=min(1.0, corr / 2.0),
                explicit=(k in self.casing),
                app=app_bundle,
                lang=language,
                prev_terms=self.recent_terms,
            )
            p_fm = self.fm.predict_proba(idxs, vals)
            hist_sig = min(1.5, 0.8 * corr + 0.35 * conf)
            x_vec = np.array(
                [1.0 if info["vocab"] else 0.0, 1.0 if info["audio"] else 0.0, p_fm, hist_sig],
                dtype=np.float32,
            )
            self._last_rank_feats[k] = x_vec
            sc = float(np.dot(self.rank_w, x_vec)) - (0.02 * info["v_rank"] if info["vocab"] else 0.0)
            ph = to_phonemes(term)
            scored.append((sc, term, ph, corr, conf))

        scored.sort(key=lambda x: -x[0])
        kept: list[tuple[str, str, int, int]] = []
        for _, term, ph, corr, conf in scored:
            if len(kept) >= max_terms:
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
        result = [t for t, _, _, _ in kept]
        self._last_suggested = list(result)
        return result

    def retrieve(
        self,
        af_np: np.ndarray | None,
        vocab_pool: list[str] | None = None,
        extra_audio_hits: list[str] | None = None,
        app_bundle: str = "",
        language: str = "Korean",
        max_terms: int = 8,
    ) -> tuple[list[str], list[str]]:
        """Full retrieval + ranking + Phonetic NMS pass. Returns (final_vocab, audio_hits)."""
        pool = list(dict.fromkeys(list(vocab_pool or []) + list(self.casing.values())))
        tt_hits = self.two_tower_hits(af_np, pool) if (af_np is not None and pool) else []
        merged_audio = list(dict.fromkeys(tt_hits + list(extra_audio_hits or [])))
        final_vocab = self.rank_and_nms(
            audio_hits=merged_audio,
            vocab_hits=list(vocab_pool or []),
            app_bundle=app_bundle,
            language=language,
            max_terms=max_terms,
        )
        return final_vocab, merged_audio

    def learn(
        self,
        af_np: np.ndarray | None,
        corrected_text: str,
        vocab_pool: Iterable[str] = (),
        app_bundle: str = "",
        language: str = "Korean",
        is_correction: bool = True,
        misheard_term: str = "",
    ) -> list[str]:
        """Update 1-Shot Accent EMA (Positive Pull + Contrastive Push), confirmation counts, and Online Wide+FM reranker."""
        salient = extract_salient_rag_terms(
            corrected_text,
            known_casing=self.casing,
            vocab_list=vocab_pool,
            include_korean_nouns=is_correction,
        )
        pos_keys = {t.lower() for t in salient}

        for t in salient:
            k = t.lower()
            self.casing[k] = t
            self.confirm[k] = self.confirm.get(k, 0) + 1
            if is_correction:
                self.correct[k] = self.correct.get(k, 0) + 1
            if af_np is not None:
                self.blend_accent_prototype(af_np, t, is_correction=is_correction)
            if k in self._last_rank_feats:
                self._update_rank_weights(self._last_rank_feats[k], label=1.0, sample_weight=(1.5 if is_correction else 1.0))
            idxs, vals = self.fm.featurize(
                term=t,
                explicit=True,
                app=app_bundle,
                lang=language,
                prev_terms=self.recent_terms,
                freq=min(1.0, self.confirm[k] / 5.0),
                corr=min(1.0, self.correct.get(k, 0) / 2.0),
            )
            self.fm.update(idxs, vals, label=1.0, sample_weight=(1.5 if is_correction else 1.0))

        # Contrastive Push: push misheard distractor away from spoken audio & apply FM negative step
        pushed_neg = False
        mt = (misheard_term or "").strip()
        if is_correction and self._is_valid_misheard_term(mt) and mt.lower() not in pos_keys:
            pos_anchor = salient[0] if salient else ""
            if af_np is not None:
                pushed_neg = self.push_away_misheard_prototype(af_np, mt, pos_term=pos_anchor)
            neg_k = mt.lower()
            idxs, vals = self.fm.featurize(
                term=mt,
                explicit=(neg_k in self.casing),
                app=app_bundle,
                lang=language,
                prev_terms=self.recent_terms,
                freq=min(1.0, self.confirm.get(neg_k, 0) / 5.0),
                corr=min(1.0, self.correct.get(neg_k, 0) / 2.0),
            )
            self.fm.update(idxs, vals, label=0.0, sample_weight=1.0)
            pushed_neg = True

        for st in self._last_suggested:
            sk = st.lower()
            if sk not in pos_keys:
                if sk in self._last_rank_feats:
                    self._update_rank_weights(self._last_rank_feats[sk], label=0.0, sample_weight=0.5)
                idxs, vals = self.fm.featurize(
                    term=st,
                    explicit=(sk in self.casing),
                    app=app_bundle,
                    lang=language,
                    prev_terms=self.recent_terms,
                )
                self.fm.update(idxs, vals, label=0.0, sample_weight=0.5)

        if salient or pushed_neg:
            if salient:
                self.recent_terms = (self.recent_terms + salient)[-5:]
            self.save()
        return salient

    def refine_from_history(
        self,
        samples: list[dict],
        epochs: int = 2,
    ) -> dict:
        """Jointly refine Two-Tower personal prototypes and Wide+FM reranker after Audio-Tower LN updates.

        Each sample dict contains:
          - af_new: np.ndarray [T, D] recomputed with the newly adapted audio_tower
          - text: str confirmed/corrected text
          - app_bundle: str
          - language: str
          - is_correction: bool
        This keeps the recommender's audio space synchronized with the adapted audio_tower (zero drift)
        and stabilizes Wide+FM weights across the user's full accumulated history in <0.3s.
        """
        if not samples:
            return {"refined_terms": 0, "fm_updates": 0}

        # Refresh personal Two-Tower accent prototypes in the updated audio_tower space
        # without wiping prototypes already learned from unedited positive utterances.
        term_counts: dict[str, int] = {}
        term_corrs: dict[str, int] = {}
        term_casing: dict[str, str] = dict(self.casing)

        extracted: list[tuple[dict, list[str]]] = []
        for s in samples:
            txt = (s.get("text") or "").strip()
            if not txt:
                continue
            is_corr = bool(s.get("is_correction", True))
            salient = extract_salient_rag_terms(
                txt,
                known_casing=term_casing,
                vocab_list=s.get("vocab_list") or (),
                include_korean_nouns=is_corr,
            )
            if not salient:
                continue
            extracted.append((s, salient))
            for t in salient:
                k = t.lower()
                term_casing[k] = t
                term_counts[k] = term_counts.get(k, 0) + 1
                if s.get("is_correction", True):
                    term_corrs[k] = term_corrs.get(k, 0) + 1

        if not extracted:
            return {"refined_terms": 0, "fm_updates": 0}

        self.casing.update(term_casing)
        for k, c in term_counts.items():
            self.confirm[k] = max(self.confirm.get(k, 0), c)
        for k, c in term_corrs.items():
            self.correct[k] = max(self.correct.get(k, 0), c)

        # 1. Recompute 1-Shot Accent EMA prototypes (+ Contrastive Push margin) with Self-Verify rollback gate
        tt_snapshot = {k: v.copy() for k, v in self.personal_tt.items()}

        def _measure_tt_alignment() -> float | None:
            if self.two_tower is None:
                return None
            scores: list[float] = []
            for s, salient in extracted:
                af_new = s.get("af_new")
                if af_new is None or af_new.size == 0 or not salient:
                    continue
                q = self.two_tower.encode_audio_windows(af_new, win=6, stride=3)
                if q.shape[0] == 0:
                    continue
                t0 = salient[0]
                vp = self.personal_tt.get(t0.lower(), self.two_tower.encode_term(t0))
                sp = float(np.max(q @ vp))
                mt = (s.get("misheard_term") or "").strip()
                if mt and mt.lower() != t0.lower():
                    vn = self.personal_tt.get(mt.lower(), self.two_tower.encode_term(mt))
                    scores.append(sp - float(np.max(q @ vn)))
                else:
                    scores.append(sp)
            return float(np.mean(scores)) if scores else None

        score_before = _measure_tt_alignment()
        refined_terms: set[str] = set()
        for s, salient in extracted:
            af_new = s.get("af_new")
            is_corr = bool(s.get("is_correction", True))
            if af_new is not None and af_new.size > 0:
                for t in salient:
                    self.blend_accent_prototype(af_new, t, is_correction=is_corr)
                    refined_terms.add(t.lower())
                mt = (s.get("misheard_term") or "").strip()
                if is_corr and self._is_valid_misheard_term(mt) and mt.lower() not in {t.lower() for t in salient}:
                    self.push_away_misheard_prototype(af_new, mt, pos_term=(salient[0] if salient else ""))

        score_after = _measure_tt_alignment()
        rolled_back = False
        if score_before is not None and score_after is not None and score_after < score_before - 0.02:
            self.personal_tt = tt_snapshot
            rolled_back = True

        # 2. Replay Wide+FM reranker across history (positives + contrastive cross-app/other-term negatives)
        all_known = list(dict.fromkeys(term_casing.values()))
        fm_updates = 0
        for _ in range(max(1, epochs)):
            prev_window: list[str] = []
            for s, salient in extracted:
                app = s.get("app_bundle", "")
                lang = s.get("language", "Korean")
                is_corr = bool(s.get("is_correction", True))
                pos_keys = {t.lower() for t in salient}
                for t in salient:
                    k = t.lower()
                    idxs, vals = self.fm.featurize(
                        term=t,
                        audio_sim=0.90,
                        freq=min(1.0, self.confirm.get(k, 1) / 5.0),
                        corr=min(1.0, self.correct.get(k, 0) / 2.0),
                        explicit=True,
                        app=app,
                        lang=lang,
                        prev_terms=prev_window,
                    )
                    self.fm.update(idxs, vals, label=1.0, sample_weight=(1.2 if is_corr else 0.8))
                    fm_updates += 1
                # Contrastive negative replay on up to 2 non-occurring known terms
                neg_cands = [w for w in all_known if w.lower() not in pos_keys][:2]
                for nw in neg_cands:
                    nk = nw.lower()
                    idxs, vals = self.fm.featurize(
                        term=nw,
                        audio_sim=0.0,
                        freq=min(1.0, self.confirm.get(nk, 0) / 5.0),
                        corr=min(1.0, self.correct.get(nk, 0) / 2.0),
                        explicit=(nk in self.casing),
                        app=app,
                        lang=lang,
                        prev_terms=prev_window,
                    )
                    self.fm.update(idxs, vals, label=0.0, sample_weight=0.4)
                    fm_updates += 1
                prev_window = (prev_window + salient)[-5:]

        self.save()
        return {"refined_terms": len(refined_terms), "fm_updates": fm_updates, "rolled_back": rolled_back}
