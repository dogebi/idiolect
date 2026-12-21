# Changelog

All notable changes to **Idiolect (개인어)** are documented in this file.

## [0.5.8] - 2026-12-09

### Fixed
- **Live Model Download Progress**: Included `.cache/huggingface/download/*.incomplete` in `directoryBytes()` (removed `.skipsHiddenFiles`) so the 960 MB download progress bar updates smoothly in real time instead of freezing until completion.
- **Daemon Double-Spawn Race & Cold-Start Timeout**: Serialized `ensureDaemonAndWarmup()` with single-flight coalescing (`inFlightWarmup`), removed the duplicate post-install `warmupMLXRuntime()` call that caused `Address already in use` on port `18432`, and extended cold-start Python/MLX import wait to 30s (still failing fast on process exit).
- **Accurate Runtime Status After Deletion**: Required managed runtime/model presence and matching daemon model path before reporting `modelLoaded = true`, prioritized missing runtime/model badges and install buttons in `SettingsModelsView`, and cleared stale check summaries on refresh.

---

## [0.5.7] - 2026-12-09

### Fixed
- **Real Python Package & Model Integrity Checks**: `resolvePythonExecutable()` now prioritizes the app-managed `.venv` over dev paths and verifies actual imports (`mlx.core`, `mlx_audio`, `mlx_lm`, `soundfile`, `huggingface_hub`), while `isValidModelDirectory()` and the daemon's `/health` check `config.json`, `model.safetensors` (>=50 MB), and tokenizer files instead of mere file/folder existence.
- **Warmup Error Propagation & Stale Daemon Recovery**: `ensureDaemonAndWarmup()` now checks `/warmup` HTTP status codes, passes the resolved `model_dir` explicitly, logs daemon output to `runtime/daemon.log` with fast crash reporting, and restarts orphaned/stale daemons via `POST /shutdown`.
- **Actionable "Check & Repair"**: Clicking **Check & Repair** now verifies Python packages, model files, and actual daemon warmup/model load, triggering repair or surfacing exact error diagnostics instead of silently passing.
- **Acoustic RAG Clear Fix**: Fixed `clear_acoustic_rag()` in `idiolect_asr_daemon.py` (`rag_dir` path and empty numpy array reset).
- **Removed Hardcoded Dev Path Fallbacks**: `IdiolectMLXSpeechEngine` now resolves Python, daemon script, and models exclusively from `~/Library/Application Support/Idiolect` and the `.app` bundle (zero hardcoded developer repo paths).

---

## [0.5.6] - 2026-12-09

### Fixed
- Deleted model while the daemon is alive now surfaces as "model missing" (code -2) instead of a generic inference failure; dictation falls back to Apple on-device and the install prompt appears.
- Install decision is based on the app-managed model folder, so a stray dev/export copy no longer hides the install button or skips the download.

### Added
- Settings > Speech & Engine: Runtime Check (Python / daemon script / model / daemon) with a one-click "Check & Repair".

---

## [0.5.5] - 2026-12-09

### Fixed
- Missing MLX model/runtime no longer produces silent errors: dictation falls back to Apple on-device and a one-time "Install Now" prompt (with auto-install + progress) appears once idle.

---

## [0.5.4] - 2026-12-09

### Fixed
- **Browser Post-Edit AX Scraping Bug**: Preserved explicit empty `AXValue` (`""`) / `charCount == 0` in `OriginTargetAnchor.swift` and blocked Tier 3/4 scraping of non-editable page containers (`AXWebArea`, `AXWindow`, `AXScrollArea`) so pressing Enter to submit in browser fields no longer captures page navigation text as an edit.
- **Stale Model Label Cleanup**: Removed the outdated Cohere subtitle from `SettingsModelsView.swift` and simplified `DictationLanguage.subtitle` in `L10n.swift`.

---

## [0.5.3] - 2026-12-09

### Added
- **In-App One-Click Self-Updater (Zero DMG Required)**:
  - Upgraded `AppUpdateChecker.swift` to download the release `.zip` directly in-app with live progress, verify its SHA256 digest against `SHA256SUMS.txt` (`CryptoKit`), extract via `ditto`, strip `com.apple.quarantine`, atomically swap the running `.app` bundle with automatic backup/rollback, and relaunch automatically.
  - Updated Home banner (`OverviewPlaygroundView.swift`) and Settings (`SettingsPrivacyAdvancedView.swift`) to show **"지금 업데이트"** + live progress bar (gracefully falling back to `.dmg` download if the app folder is read-only).

---

## [0.5.2] - 2026-12-09

### Added
- **Zero-Terminal One-Click MLX Runtime & Model Installer**:
  - Added `installRuntimeAndModel` in `IdiolectMLXSpeechEngine.swift` (bootstraps `uv`/Python 3.12 isolated `.venv` with `mlx-audio`, `mlx-lm`, `idiolect-core`, `soundfile`, `huggingface_hub`, then downloads `lCREEl/idiolect-asr-0.6b-global-v0.6-8bit` with live MB progress and cancellation support).
  - Replaced dead-end `"설정에서 준비"` / `"모델 필요"` badges in `OnboardingView.swift` (Step 2) and `SettingsModelsView.swift` with actionable **`전용 모델 설치 (~960 MB)`** buttons, inline progress bars, and automatic engine activation + warmup upon completion.
  - Added bundled resource fallback path for `qwen_two_tower_v0.1.npz` in `idiolect_asr_daemon.py` and `build_app.sh`.

---

## [0.5.1] - 2026-12-09

### Improved
- **Minimal Menu Bar Training Progress & Clean Notch HUD**:
  - Removed the training progress/completion capsule from the Dynamic Notch HUD so the notch stays dedicated exclusively to dictation.
  - Replaced the `step/total` text next to the menu bar puppy icon with a crisp `18×2.5pt` template progress bar drawn cleanly underneath the puppy inside the same `21×21pt` icon frame.
- **Documentation & Packaging**:
  - Added publication-grade *Attention Is All You Need* (Figure 1) style architecture SVG diagrams (`assets/readme/architecture-figure.svg` & `architecture-figure-ko.svg`) and updated `ARCHITECTURE.md`, `README.md`, `README.ko.md`, and `site/docs/index.html` to v0.5 specs.
  - Packaged `packages/idiolect` as `idiolect-core` (`v0.2.0`) with GitHub Actions PyPI Trusted Publisher workflow (`.github/workflows/pypi.yml`).

### Fixed
- **CI Integration Self-Test**: Aligned Swift `--self-test` polish assertions in `IdiolectApp.swift` with the slimmed `polish.rs` behavior.

---

## [0.5.0] - 2026-12-09

### Added
- **Product + Library Architecture (`packages/idiolect` v0.2.0)**: Promoted the 3-stage personalized Audio RAG V5 engine (`AudioRAGPipeline`: Qwen `audio_tower` Two-Tower `0.71 MB` + 1-Shot Accent EMA + Clean Salient-Only Acoustic RAG + Online Wide+FM Reranker + Confirmed-Only Phonetic NMS) into an OS-independent pure-NumPy Python library.
- **18-Layer Audio-Tower LayerNorm-Only Pronunciation Adaptation + Joint Co-Adaptation (`132 KB`, `~8s`)**: Keeps the 28-layer LLM decoder 100% frozen (zero code-switch/RAG forgetting) while adapting only the `66K` LayerNorm parameters across all 18 `audio_tower` layers with an Audio-Feature L2 Anchor (`anchor_w=2.0`), followed by joint Two-Tower & Wide+FM replay refinement (`<0.3s`).
- **Idiolect Voice Wiki (Interactive Acoustic Knowledge Graph)**: Replaced the static radial radar with a zoomable/pannable 2D knowledge graph with 1-hop hover highlighting, a right-side LLM-Wiki concept inspector (correction backlinks + clickable `[[neighbor]]` links), and one-click memory clear (`/rag_clear`).
- **Dynamic Notch Training HUD & Instant Button Lock**: Added live progress capsule in the Dynamic Notch HUD and menu bar dog icon during local adaptation, with immediate button lock and completion banner.
- **Reproducible Benchmark Harness (`bench/`)**: Added `bench/run.py`, `bench/compare.py`, `QwenAudioRAGV5`, and a `HandyWhisperTurbo` (`Whisper Large-v3-Turbo`) head-to-head baseline (`b_wer 0.1613` vs `0.9355`, `3.5×` faster).

### Improved & Fixed
- **MLX Mode Rust Polish Bypass**: Bypassed heuristic Rust text polishing (`polish.rs`) on the MLX Qwen engine (retained only for the default Apple On-Device engine) and stripped overly aggressive repeat/self-repair deletion rules from `polish.rs`.
- **Electron/Chromium Post-Edit Detection**: Upgraded `OriginTargetAnchor` to 3-tier AX text extraction and `PostEditWatcher` to NBSP/ZWSP-normalized range matching; prevented failed AX baselines from polluting training with unverified `positive` samples.
- **MLX Thread-Affinity Stability**: Pinned MLX calls in `idiolect_asr_daemon.py` to a dedicated single-thread executor while keeping `/health` lock-free.

## [0.4.0] - 2026-12-08

### Added
- **Idiolect-ASR 0.6B Global v0.6 (`lCREEl/idiolect-asr-0.6b-global-v0.6-8bit`)**: Trained on 23,822 real & synthetic samples (`KsponSpeech 0.1536`, 2-turn `ctx=` `100%`, Hard-Negative `91.7%`, messenger `style=casual`).
- **Acoustic RAG & Voice Memory Explorer**: Per-window 0.5s phonetic vector retrieval (`<0.5ms`) with interactive visualization.

## [0.3.1] - 2026-12-07

### Fixed
- **End-to-End Japanese & Chinese MLX / LoRA Routing**: Fixed `IdiolectMLXSpeechEngine`, `DictationCoordinator`, and `idiolect_asr_daemon.py` so `Japanese` and `Chinese` locales are passed end-to-end for both inference and Personal LoRA capture instead of falling back to `Korean`.
- **Personal LoRA Confirmation Gate**: Restricted Personal LoRA sample capture to confirmed `autoApplied` corrections only, preventing unconfirmed `pendingCandidate` edits from training the adapter.
- **200-Sample Rolling Buffer Auto-Train Stall**: Switched pending sample tracking from `total - trained_sample_count` to `last_trained_sample_id` so automatic Personal LoRA retraining continues reliably after hitting the 200-sample cap.
- **Local Privacy Permissions**: Enforced `0700` permissions on Personal LoRA directories and `0600` on `.npy`, `.json`, `personal_state.json`, and `personal_lora.safetensors` files.

## [0.3.0] - 2026-12-07

### Added
- **Idiolect-ASR 0.6B Global v0.5 (`lCREEl/idiolect-asr-0.6b-global-v0.5-8bit`)**: Single 8-bit MLX model (`959.6 MB`, LoRA `r=24`) trained on **14,197 balanced samples** (10,700 real human speech across KsponSpeech, Zeroth, DisfluencySpeech, FLEURS, Common Voice 17.0, AISHELL-1 + 3,497 disfluency/self-repair/ITN/bidirectional `vocab=` samples) supporting **Korean, English, Japanese, and Chinese** with zero model re-download when switching languages.
- **4-Language Native App UI (`KO / EN / JA / ZH`)**: Automatic macOS locale detection (`Auto`) + instant switching across Korean, English, Japanese, and Chinese in Onboarding, Studio Sidebar, Home, My Words, Menu Bar, and Settings, plus localized 5-sentence voice calibration prompts.
- **In-App What's New & Release Notes Viewer**: Automatic update highlight card on new version launch and full changelog sheet in Settings.
- **Persistent Local Dev Signing**: `scripts/build_app.sh` automatically signs with a local `"Idiolect Dev"` certificate when trusted, preserving macOS TCC permissions across rebuilds.

### Benchmarks (Stock Qwen3-ASR 0.6B → `v0.5-global`)
- **Korean (Real)**: `ksponspeech_ko` `0.2740 → 0.1818` (-34%), `zeroth_ko_anchor` `0.0295 → 0.0283`, `koen_unseen_vocab_en` `30% → 90%`, `koen_unseen_multi` `40% → 100%`.
- **English (Real)**: `disfluency_en` `0.1457 (55% filler) → 0.0414 (0% filler)` (-72%), `en_fleurs_real` `0.0541 → 0.0493`.
- **Japanese (Real & Biased)**: `ja_fleurs_real` `0.1091 → 0.0723` (-34%), `ja_vocab_en/kata` `75%/75% → 100%/100%`.
- **Chinese (Real & Biased)**: `zh_fleurs_real` `0.0676 → 0.0389` (-42%), `zh_aishell_real` `0.0084 → 0.0084`, `zh_vocab_en` `100%`.

## [0.2.0] - 2026-12-07

### Added
- **Idiolect-ASR 0.6B (`v0.3`, 8-bit MLX)** published on Hugging Face ([`lCREEl/idiolect-asr-0.6b-koen-v0.3-8bit`](https://huggingface.co/lCREEl/idiolect-asr-0.6b-koen-v0.3-8bit)):
  - Bidirectional `vocab=` script-following (respects English vs Korean dictionary spelling: `90–100%` unseen hit)
  - Multi-term Korean-English code-switching (`100%` unseen hit)
  - Korean ITN for numbers, dates, times, percentages, and technical units (`512MB`, `3시 30분`, `35%`)
  - Audio speed perturbation + ambient noise + consonant muffling augmentation (`ko_noisy_fast` error cut nearly in half)
- **Zero-Config Auto-Detect Rust Background Noise Suppressor** (`crates/idiolect-core/src/denoise.rs`): bit-exact bypass in quiet rooms (`<-47 dBFS`), automatic 80Hz high-pass + adaptive Wiener suppression in noisy environments while preserving Bluetooth A2DP stereo.
- **GitHub Releases Auto-Update Checker** (`AppUpdateChecker.swift`): silent check on launch + manual check in Settings + one-click `.dmg` download banner when a new version is available.
- **Automated macOS `.dmg` Packaging** (`scripts/build_dmg.sh` & Release CI) with stable latest download link.
- **Personal LoRA Auto-Retrain on Base Model Change**: prevents stale LoRA weight mismatch across base model upgrades and automatically re-adapts saved user samples in the background.

### Changed
- **Redesigned Home Tab**: replaced cluttered status chips with an interactive Dog Companion (petting reactions, live mic ear movement, learning nod) and a scrollable **Recent Dictations** timeline with one-click copy and inline correction learning.
- **Unified `내 단어` Personalization UI**: merged separate vocabulary & replacement tabs into one clean per-app / global word list, removed redundant undo clutter, and fixed full-row hit-testing on macOS SwiftUI.
- **Removed `mode=structured`**: focused 100% of 0.6B model capacity and app UX on clean dictation.

## [0.1.0] - 2026-12-07

### Added
- **2-Mode Local Speech Engine**:
  - `Apple On-Device (0 MB)` with `<1ms` zero-dependency Rust core polish (`idiolect-core`)
  - `Idiolect-ASR 0.6B (8-bit MLX)` dedicated persistent local daemon with hybrid live subtitles & `<0.5ms` Rust Top-5 phonetic vocabulary routing
- **3-Layer Silent Personalization**:
  - App-Corpus **TF-IDF Recognition Vocabulary** (`App → Common` auto-promotion)
  - Silent **Post-Edit Replacement Dictionary** (`App → Common` auto-promotion, Hangul liaison/fuzzy matching, anti-poisoning guard, unread `NEW` badges)
  - On-device **Personal LoRA (`r=4`)** with anonymized `audio_tower` feature extraction (raw audio discarded immediately) and real-time step/loss progress
- **macOS Hardware Craft**:
  - Pure CoreAudio HAL capture preserving **Bluetooth A2DP Stereo** quality
  - Smooth 120Hz **MacBook Dynamic Notch HUD**
  - Adaptive Light (Warm Ivory + Ink Outline) / Dark (Warm Charcoal + Ivory Outline) Studio theme
  - 5-sentence **Onboarding Voice Calibration** with animated vector companion
- **Distribution & Automation**:
  - GitHub Actions CI (`macos-15`), Automated Release Packaging, Homebrew Cask (`Casks/idiolect.rb`), `install.sh`, and GitHub Pages official site & documentation
