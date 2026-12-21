from __future__ import annotations

import tempfile
import time
from pathlib import Path

import numpy as np

from idiolect import (
    AcousticRAG,
    EngineContext,
    PhoneticEngine,
    to_phonemes,
    weighted_phoneme_similarity,
)


def test_multilingual_phoneme_equivalence():
    # Docker / 도커 / ドッカー should all collapse into a tight phonetic neighborhood
    p_en = to_phonemes("Docker")
    p_ko = to_phonemes("도커")
    p_ja = to_phonemes("ドッカー")
    assert weighted_phoneme_similarity(p_en, p_ko) >= 0.80, (p_en, p_ko)
    assert weighted_phoneme_similarity(p_en, p_ja) >= 0.80, (p_en, p_ja)
    assert weighted_phoneme_similarity(p_ko, p_ja) >= 0.85, (p_ko, p_ja)

    # Split Korean loanwords vs English tech terms
    assert weighted_phoneme_similarity(to_phonemes("포스트 그레스 큐 엘"), to_phonemes("PostgreSQL")) >= 0.72
    assert weighted_phoneme_similarity(to_phonemes("수파베이스"), to_phonemes("Supabase")) >= 0.75
    assert weighted_phoneme_similarity(to_phonemes("쿠버네티스"), to_phonemes("Kubernetes")) >= 0.75
    assert weighted_phoneme_similarity(to_phonemes("패스트 에이피아이"), to_phonemes("FastAPI")) >= 0.75
    assert weighted_phoneme_similarity(to_phonemes("클라우드플레어"), to_phonemes("Cloudflare")) >= 0.72

    # Unrelated words stay low
    assert weighted_phoneme_similarity(to_phonemes("화요일"), to_phonemes("목요일")) < 0.65
    assert weighted_phoneme_similarity(to_phonemes("점심 메뉴"), to_phonemes("Kubernetes")) < 0.40


def test_zero_shot_multilingual_candidate_ranking():
    engine = PhoneticEngine()
    engine.register_term("Docker", lang="en", context=EngineContext(app="vscode"))
    engine.register_term("도커", lang="ko", context=EngineContext(app="kakaotalk"))
    engine.register_term("ドッカー", lang="ja", context=EngineContext(app="slack"))
    engine.register_term("PostgreSQL", lang="en", context=EngineContext(app="vscode"))
    engine.register_term("Kubernetes", lang="en", context=EngineContext(app="vscode"))

    # Same sound "도커" -> returns all 3 script variants, ranked by app context!
    ide_spans = engine.suggest(phonemes="도커", context=EngineContext(app="vscode", lang="en"))
    assert ide_spans and ide_spans[0].candidates[0].text == "Docker"
    assert {"Docker", "도커", "ドッカー"}.issubset({c.text for c in ide_spans[0].candidates})

    chat_spans = engine.suggest(phonemes="도커", context=EngineContext(app="kakaotalk", lang="ko"))
    assert chat_spans and chat_spans[0].candidates[0].text == "도커"

    ja_spans = engine.suggest(phonemes="도커", context=EngineContext(app="slack", lang="ja"))
    assert ja_spans and ja_spans[0].candidates[0].text == "ドッカー"

    # Space-split ASR draft rescue
    draft_spans = engine.suggest(draft_text="오늘 포스트 그레스 큐 엘 인덱스 확인", context=EngineContext(app="vscode"))
    top_terms = [s.candidates[0].text for s in draft_spans]
    assert "PostgreSQL" in top_terms, top_terms


def test_zero_extra_encoder_acoustic_rag_temporal_nms_and_latency():
    rng = np.random.default_rng(7)
    dim = 1024  # e.g. Qwen3-ASR audio_tower dim (also auto-adapts to Whisper 512/768/1280)

    v_docker = rng.standard_normal(dim).astype(np.float32)
    v_react = rng.standard_normal(dim).astype(np.float32)
    v_noise = rng.standard_normal((12, dim)).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        engine = PhoneticEngine(storage_dir=tmp)
        # Same phonetic vector stored under 3 different apps/scripts
        h_docker = np.tile(v_docker, (8, 1)) + rng.standard_normal((8, dim)).astype(np.float32) * 0.03
        h_react = np.tile(v_react, (8, 1)) + rng.standard_normal((8, dim)).astype(np.float32) * 0.03

        engine.observe("Docker", audio_features=h_docker, context=EngineContext(app="vscode", lang="en"), terms=["Docker"])
        engine.observe("도커", audio_features=h_docker, context=EngineContext(app="kakaotalk", lang="ko"), terms=["도커"])
        engine.observe("ドッカー", audio_features=h_docker, context=EngineContext(app="slack", lang="ja"), terms=["ドッカー"])
        engine.observe("React", audio_features=h_react, context=EngineContext(app="vscode", lang="en"), terms=["React"])

        # Multi-term utterance: [React ... noise ... Docker]
        h_multi = np.vstack([h_react, v_noise, h_docker])
        spans_ide = engine.suggest(audio_features=h_multi, context=EngineContext(app="vscode", lang="en"))
        assert [s.candidates[0].text for s in spans_ide] == ["React", "Docker"]
        assert spans_ide[0].start_sec < spans_ide[1].start_sec

        # Same audio in KakaoTalk -> 도커 wins for the Docker window!
        spans_chat = engine.suggest(audio_features=h_docker, context=EngineContext(app="kakaotalk", lang="ko"))
        assert spans_chat[0].candidates[0].text == "도커"

        # Verify persistence reload
        engine2 = PhoneticEngine(storage_dir=tmp)
        spans_reloaded = engine2.suggest(audio_features=h_docker, context=EngineContext(app="slack", lang="ja"))
        assert spans_reloaded[0].candidates[0].text == "ドッカー"

    # Latency benchmark at N=2,000 stored windows
    rag = AcousticRAG()
    rag.vectors = rng.standard_normal((2000, dim)).astype(np.float32)
    rag.vectors /= np.linalg.norm(rag.vectors, axis=1, keepdims=True)
    rag.meta = [
        {"term": f"Term{i}", "app": "vscode", "lang": "en", "count": 1, "is_correction": False, "updated_at": 0.0}
        for i in range(2000)
    ]
    query_h = rng.standard_normal((36, dim)).astype(np.float32)  # ~3s utterance
    t0 = time.perf_counter()
    for _ in range(20):
        rag.retrieve_spans(query_h, context=EngineContext(app="vscode", lang="en"))
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
    print(f"AcousticRAG latency @ N=2,000 windows (dim=1024): {avg_ms:.3f} ms")
    assert avg_ms < 5.0


def test_audio_rag_pipeline_and_coadaptation():
    from idiolect import AudioRAGPipeline

    rng = np.random.default_rng(42)
    dim = 1024
    v_supa = rng.standard_normal(dim).astype(np.float32)
    af = np.tile(v_supa, (10, 1)) + rng.standard_normal((10, dim)).astype(np.float32) * 0.02

    with tempfile.TemporaryDirectory() as tmp:
        rag = AudioRAGPipeline(storage_dir=tmp)
        vocab_pool = ["Supabase", "Superbase", "Docker"]

        # Learn a user correction: Superbase -> Supabase
        rag.learn(
            af,
            corrected_text="Supabase로 배포할게요",
            vocab_pool=vocab_pool,
            app_bundle="com.microsoft.VSCode",
            language="Korean",
            is_correction=True,
        )

        hints, _ = rag.retrieve(
            af,
            vocab_pool=vocab_pool,
            app_bundle="com.microsoft.VSCode",
            language="Korean",
            max_terms=8,
        )
        assert "Supabase" in hints, hints
        # Confirmed-Only Phonetic NMS must suppress unconfirmed colliding distractor "Superbase"
        assert "Superbase" not in hints, hints

        # Joint co-adaptation replay must run cleanly and preserve learned ranking
        stats = rag.refine_from_history(
            [
                {
                    "af_new": af,
                    "text": "Supabase로 Docker 배포할게요",
                    "app": "com.microsoft.VSCode",
                    "language": "Korean",
                    "is_correction": True,
                }
            ],
            epochs=2,
        )
        assert stats["refined_terms"] >= 1
        assert stats["fm_updates"] >= 1

        # Pure-Korean correction ("팀호 -> 티모") must be extracted when is_correction=True
        salient_ko = rag.learn(
            af,
            corrected_text="티모 유튜버.",
            vocab_pool=["Google", "YouTube"],
            app_bundle="com.citrolabs.ego.lite",
            language="Korean",
            is_correction=True,
        )
        assert "티모" in salient_ko, salient_ko

        # Term-aligned variable audio slicing must isolate the target word span (not smear across full utterance)
        from idiolect import extract_term_audio_vector

        v_noise = rng.standard_normal(dim).astype(np.float32)
        v_target = rng.standard_normal(dim).astype(np.float32)
        v_target /= np.linalg.norm(v_target)
        # Utterance layout: [noise(12 frames), target(6 frames), noise(12 frames)]
        af_long = np.vstack([
            np.tile(v_noise, (12, 1)),
            np.tile(v_target, (6, 1)),
            np.tile(v_noise, (12, 1)),
        ]).astype(np.float32)
        vec_mid = extract_term_audio_vector(af_long, "오늘 회의에서 티모 얘기만 했어", "티모")
        assert vec_mid is not None
        assert float(vec_mid @ v_target) > 0.70, float(vec_mid @ v_target)

        # Contrastive Push test: misheard term must be pushed away from spoken audio & respect guardrails
        class _DummyTT:
            def encode_audio_windows(self, af_in, win=6, stride=3):
                v = np.zeros((1, 8), dtype=np.float32)
                v[0, 0] = 1.0
                return v

            def encode_term(self, term):
                v = np.zeros(8, dtype=np.float32)
                v[0] = 0.8
                v[1] = 0.6 if term == "티모" else -0.6
                return v / np.linalg.norm(v)

        rag.two_tower = _DummyTT()
        q0 = rag.two_tower.encode_audio_windows(af)[0]
        sim_before = float(q0 @ rag.two_tower.encode_term("팀호"))
        rag.learn(
            af,
            corrected_text="티모 유튜버.",
            vocab_pool=["티모"],
            app_bundle="com.citrolabs.ego.lite",
            language="Korean",
            is_correction=True,
            misheard_term="팀호",
        )
        assert "팀호" in rag.personal_tt
        sim_after = float(q0 @ rag.personal_tt["팀호"])
        assert sim_after < sim_before - 0.05, (sim_before, sim_after)

        # Guardrail: >2 words must be ignored
        assert not rag.push_away_misheard_prototype(af, "세 어절 이상 문장", pos_term="티모")
        # Attenuation: high confirm count reduces push step
        rag.personal_tt.pop("팀호", None)
        rag.confirm["팀호"] = 10
        rag.push_away_misheard_prototype(af, "팀호", pos_term="티모")
        sim_attenuated = float(q0 @ rag.personal_tt["팀호"])
        assert sim_attenuated > sim_after, (sim_attenuated, sim_after)


if __name__ == "__main__":
    test_multilingual_phoneme_equivalence()
    test_zero_shot_multilingual_candidate_ranking()
    test_zero_extra_encoder_acoustic_rag_temporal_nms_and_latency()
    test_audio_rag_pipeline_and_coadaptation()
    print("ALL IDIOLECT CORE TESTS PASSED!")
