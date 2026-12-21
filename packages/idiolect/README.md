# `idiolect-core` — Personalized Audio RAG & Voice Reranking Library

OS-independent, pure-NumPy personalization layer for **any local or streaming ASR engine** (Qwen3-ASR, Whisper, Parakeet, etc.).  
Turns any speech-to-text model into a self-adapting voice recognizer in `<1ms` per utterance — with **zero extra neural encoders** and **zero cloud calls**.

## Core Components

| Module | What it does | Cost |
| :--- | :--- | :---: |
| `AudioRAGPipeline` | End-to-end 3-stage Retrieval → Ranking → Confirmed-Only Phonetic NMS + Joint Co-Adaptation (`refine_from_history`) | `<1.0ms` |
| `AudioTextTwoTower` | Matches frame-level ASR encoder features `[T, D]` against your entire vocabulary + **1-Shot Accent EMA** | `0.71 MB` · `<0.5ms` |
| `OnlineFMReranker` | Wide+FM online reranker using `(app × term, prev × term, lang × term)` crosses | `<0.2ms` |
| `AcousticRAG` | Clean salient-only acoustic memory & 2D voice knowledge graph builder | `<0.3ms` |
| `PersonalPhonemeLexicon` & `phoneme` | Korean Jamo decomposition + cross-script English-to-Hangul weighted phonetic similarity + Confirmed-Only Phonetic NMS | `<0.1ms` |

## Installation

```bash
pip install idiolect-core
```

> **Note**: The PyPI distribution is named `idiolect-core` (as `idiolect` was already taken on PyPI), and the Python import package is `idiolect` (`from idiolect import AudioRAGPipeline`).  
> *(From source monorepo: `pip install -e packages/idiolect`)*

## Quick Start

`AudioRAGPipeline` works out of the box with **zero external weights** (`two_tower_path=None`) on any ASR encoder's frame features `[T, D]` (Whisper, Qwen3-ASR, Parakeet, etc.).  
If you use Qwen3-ASR and also want zero-shot Audio-Text Two-Tower matching, you can optionally pass `two_tower_path` pointing to [`qwen_two_tower_v0.1.npz`](https://github.com/CREE1116/idiolect) (`0.71 MB`, not bundled in the wheel to keep the package model-agnostic).

```python
import numpy as np
from idiolect import AudioRAGPipeline

# Works immediately with zero external weights (model-agnostic: Whisper, Qwen3-ASR, Parakeet, ...)
rag = AudioRAGPipeline(
    storage_dir="~/.idiolect_rag",
    # two_tower_path="qwen_two_tower_v0.1.npz",  # optional 0.71MB Qwen3-ASR Two-Tower weights
)

# 1. Retrieve & rank personalized vocab hints directly from ASR audio_tower features [T, 1024]
audio_features = np.zeros((24, 1024), dtype=np.float32)
vocab_hints, audio_hits = rag.retrieve(
    audio_features,
    vocab_pool=["Supabase", "Superbase", "Docker", "Kubernetes"],
    app_bundle="com.microsoft.VSCode",
    language="Korean",
    max_terms=8,
)

# 2. Pass `vocab_hints` into your ASR prompt / biasing decoder, then learn silently on user edits:
rag.learn(
    audio_features,
    corrected_text="Supabase로 Docker 배포할게요",
    vocab_pool=["Supabase", "Superbase", "Docker"],
    app_bundle="com.microsoft.VSCode",
    language="Korean",
    is_correction=True,
)
# Next utterance: Confirmed-Only Phonetic NMS automatically suppresses "Superbase" in favor of "Supabase".
```

### Joint Co-Adaptation (with Speaker Encoder Adaptation)

When you adapt your ASR's acoustic encoder (e.g. 18-Layer Audio-Tower LayerNorm-Only), call `refine_from_history()` with the recomputed features `af_new` so the recommender and acoustic prototypes stay aligned with zero representation drift:

```python
rag.refine_from_history(recomputed_samples, epochs=2)
```

## Proven Benchmark Gains (`bench/run.py`)

Measured on top of `Idiolect-ASR 0.6B Global v0.6` (`0.96 GB`):
- **Personal recordings (`real_self_v1`, n=265)**: `mix.latin_term_recall` `67.7% → 83.9%` (`13×` vs Whisper-v3-Turbo), `term.b_wer` `0.3226 → 0.1613` (`-50%`), `learn.recall_post` `87.5%`, `retrieval.recall` `90.3%`.
- **Public generalization (`public_v0`, n=260)**: `mix.latin_term_recall` `80.0% → 84.0%`, `term.b_wer` `0.1739`, `term.u_wer` `0.3095 → 0.1740`.

## License

MIT License — part of the [Idiolect](https://github.com/CREE1116/idiolect) monorepo.
