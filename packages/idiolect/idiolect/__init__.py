"""Idiolect Core: Model-agnostic Personalized Audio RAG & Phonetic Reranking library."""

from .acoustic_rag import AcousticRAG, extract_audio_windows, extract_rag_terms, extract_term_audio_vector
from .audio_rag_pipeline import AudioRAGPipeline, audio_verified_post_rescue, extract_salient_rag_terms
from .engine import PhoneticEngine
from .fm_reranker import OnlineFMReranker
from .lexicon import PersonalPhonemeLexicon
from .phoneme import detect_script_lang, to_phonemes, weighted_phoneme_similarity
from .recommender import MemoryRecommender
from .two_tower import AudioTextTwoTower
from .types import Candidate, CandidateSpan, EngineContext

__all__ = [
    "AcousticRAG",
    "AudioRAGPipeline",
    "AudioTextTwoTower",
    "Candidate",
    "CandidateSpan",
    "EngineContext",
    "MemoryRecommender",
    "OnlineFMReranker",
    "PersonalPhonemeLexicon",
    "PhoneticEngine",
    "detect_script_lang",
    "extract_audio_windows",
    "extract_rag_terms",
    "extract_salient_rag_terms",
    "to_phonemes",
    "weighted_phoneme_similarity",
]

__version__ = "0.3.0"
