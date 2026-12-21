<div align="center">

<img width="112" alt="Idiolect" src="assets/AppIcon.svg" />

# Idiolect

**쓸수록 정확해지는 Mac 음성 입력**

구독료도, 클라우드 전송도 없이. 내 단어와 발음 습관을 맥 안에서 조용히 배웁니다.

[![Download](https://img.shields.io/badge/Mac용_무료_다운로드-1d1d1f?style=for-the-badge&logo=apple&logoColor=white)](https://github.com/CREE1116/idiolect/releases/latest/download/Idiolect-macos-arm64.dmg)
[![Homebrew](https://img.shields.io/badge/Homebrew-FBB040?style=for-the-badge&logo=homebrew&logoColor=white)](#homebrew로-설치)

[![Website](https://img.shields.io/badge/Website-cree1116.github.io/idiolect-15803D)](https://cree1116.github.io/idiolect/)
[![License](https://img.shields.io/badge/License-MIT-6e6e73)](LICENSE)
[![CI](https://github.com/CREE1116/idiolect/actions/workflows/ci.yml/badge.svg)](https://github.com/CREE1116/idiolect/actions/workflows/ci.yml)

<a href="README.md">English</a> · <b>한국어</b> &nbsp;|&nbsp;
<a href="https://cree1116.github.io/idiolect/">웹사이트</a> ·
<a href="#설치">설치</a> ·
<a href="#개발자--연구자용-상세-정보">벤치마크 & 아키텍처</a>

</div>

<p align="center">
  <img src="assets/readme/demo.gif" alt="Idiolect 실시간 음성 입력 데모" width="100%" />
</p>

---

## 주요 기능

- **한 번만 고치면 다음엔 알아서**: 처음엔 다르게 적힌 고유명사나 영문 용어도 입력 직후 한 번만 고쳐두면, 팝업도 설정창도 없이 내 단어와 발음 기억에 자동 저장됩니다.
- **쓸수록 내 목소리에 적응**: 교정 이력이 쌓이면 내 발성·억양에 맞춰 온디바이스로 조용히 적응해 갈수록 더 정확해집니다.
- **추임새 제거 & 숫자·단위 정리**: 어느 앱에서든 오른쪽 `Option` 키를 누르고 말하면, 추임새는 덜어내고 내가 쓰는 용어와 숫자·단위를 깔끔하게 커서 위치에 입력합니다.
- **한·영·일·중 자유 전환**: 앱 안에서 언어를 바꿔도 추가 다운로드 없이 바로 쓸 수 있습니다.
- **100% 내 맥 안에서만**: 외부 서버 전송 0건, 무료·오픈소스. 인터넷이 끊겨도 똑같이 작동합니다.

## 이렇게 입력됩니다

| 내가 말한 말 | Idiolect가 입력한 문장 |
| :--- | :--- |
| `"어... 음... 오늘 회의 내용 정리해서 바로 공유드릴게요"` | `오늘 회의 내용 정리해서 바로 공유드릴게요.` |
| `"어... 수파베이스로 오백십이 메가바이트 배포할게요"` *(내 단어장 반영)* | `Supabase로 512MB 배포할게요.` |
| *(입력 직후 `"Superbase"` → `"Supabase"`로 한 번 수정)* | 다음부터 해당 앱에서 `Supabase` 자동 선택 |
| *(입력 직후 `"화요일"` → `"목요일"`로 내용만 수정)* | 단순 내용 변경은 알아서 걸러내 사전 오염 방지 |

## Idiolect Studio

<p align="center">
  <img src="assets/readme/studio-preview.png" alt="Idiolect Studio 홈과 최근 기록" width="100%" />
</p>

- **최근 입력 기록**: 방금 말한 내용을 원클릭으로 복사하거나, 바로 고쳐서 내 단어에 반영
- **내 단어**: 복잡한 탭 없이 앱별·공용 단어를 한 리스트에서 깔끔하게 관리
- **목소리 적응**: 쌓인 교정 이력으로 내 발음과 억양에 맞춰 원클릭으로 적응 (마스코트 강아지가 함께 상태를 알려줍니다)

## 매일 쓰면서 거슬렸던 디테일까지

- **에어팟 음질 그대로**: 녹음할 때마다 블루투스 이어폰 음질이 뭉개지지 않도록 맥 내장 마이크만 똑똑하게 사용합니다.
- **유튜브·음악 틀고 말해도 OK**: 맥 스피커에서 나오는 소리는 실시간으로 지우고 내 목소리만 받아 적습니다.
- **카페 소음도 알아서 정리**: 조용한 방에선 원본 그대로, 에어컨이나 카페 잡음이 커지면 자동으로 배경 소음만 줄여줍니다.
- **가볍게 시작하고 원할 때 업그레이드**: 별도 다운로드 없는 기본 모드로 바로 시작하고, 원하면 앱 안에서 클릭 한 번으로 온디바이스 AI 모델(`~960MB`)을 켤 수 있습니다.

---

## 설치

> macOS 15 (Sequoia) 이상 · Apple Silicon (M1/M2/M3/M4)

### 직접 다운로드 (권장)

1. [**`Idiolect-macos-arm64.dmg`**](https://github.com/CREE1116/idiolect/releases/latest/download/Idiolect-macos-arm64.dmg)를 내려받아 엽니다.
2. `Idiolect.app`을 **Applications(응용 프로그램)** 폴더로 끌어놓습니다.
3. 오픈소스 앱이라 첫 실행 시 보안 안내가 뜨면 앱을 **우클릭 → 열기** 한 번만 눌러주세요.
   - 열기 버튼이 보이지 않으면 터미널에서 `xattr -cr /Applications/Idiolect.app`을 한 번 실행하면 됩니다.

### Homebrew로 설치

```sh
brew tap CREE1116/idiolect https://github.com/CREE1116/idiolect
brew install --cask idiolect
```

### 사용하기

1. `Idiolect`를 실행하고 마이크·손쉬운 사용 권한을 허용합니다.
2. 메모, 슬랙, 브라우저 등 어느 앱에서든 오른쪽 **`Option`** 키를 누르고 평소처럼 말해보세요.

---

## 개발자 · 연구자용 상세 정보

Idiolect는 오픈소스 온디바이스 모델([`Idiolect-ASR Global v0.8`](https://huggingface.co/lCREEl/idiolect-asr-0.6b-global-v0.8-8bit), `0.96 GB`), **외부 의존성 0개 Rust 개인화 하네스**(`crates/idiolect-core`, Peak RSS `6.1 MB`), 그리고 연구용 Python 라이브러리([`idiolect-core`](https://pypi.org/project/idiolect-core/))로 구성됩니다. 로컬 Whisper 기준선(`Whisper Large-v3-Turbo`, `1.61 GB`) 대비 **3.5배 빠르고(`158ms` vs `545ms`)**, 한영 혼용 전문용어 1-shot 재현율은 **13배(`83.9%` vs `6.5%`, `real_self_v1/vocab`)** 높습니다.

<details>
<summary><b>📊 벤치마크 상세 결과 보기 (Held-Out & 개인화 하네스)</b></summary>

### 1. 모델 업그레이드 (`Idiolect-ASR Global v0.8` vs `v0.6`, `real_self_v1`)

[`lCREEl/idiolect-asr-0.6b-global-v0.8-8bit`](https://huggingface.co/lCREEl/idiolect-asr-0.6b-global-v0.8-8bit) (`960 MB`, 8-bit MLX)은 **26,743건의 고신뢰(High-SNR) 데이터**로 `v0.6` 기반 Warm-Start 정밀 SFT를 수행한 최신 오픈 모델입니다(순수 `mode=clean` 집중, 무한 반복 루프 `0건`).

| 실측 벤치마크 (`real_self_v1` 본인 한국어 녹음 + 하네스) | `Idiolect-ASR v0.6-8bit` | **`Idiolect-ASR v0.8-8bit`** |
| :--- | :---: | :---: |
| **`vocab=` Oracle + 오답 2개 (TermRecall / MER)** | `71.0%` (`22/31`) / `18.52%` | **`77.4%` (`24/31`, +6.4%p) / `16.98%`** |
| **Two-Tower v0.3 Zero-Shot 모델 단독 (CopyRate / MER)** | `77.8%` (`14/18`) / `30.43%` | **`83.3%` (`15/18`, +5.5%p) / `28.60%`** |
| **Two-Tower v0.3 + Post-Rescue 풀스택 (Recall / MER)** | `54.8%` (`17/31`) / `25.10%` | **`58.1%` (`18/31`, 힌트 100% 회수) / `23.27%`** |
| **`mode=clean` 간투사 정제 (MER)** | `30.91%` | **`27.20%` (-3.71%p)** |
| **오답 힌트 방어 (일반 발화 + 엉뚱한 용어 3개)** | `오치환 0/12` / MER `43.13%` | **`오치환 0/12` / MER `37.57%` (-5.56%p)** |
| **디코더 안정성 (`pron_k0`, 45문장)** | `25.76%` (루프 `3건`) | **`25.97%` (루프 `0건`)** |
| **Held-Out 잡음·속발화 한국어 (`ko_noisy_fast_eval`)** | `0.5829` | **`0.4054` (-17.8%p)** |

### 2. Rust 네이티브 하네스 vs Python 하네스 실측 (`crates/idiolect-core`)

개인화 하네스 전체(`Two-Tower v0.3` `.npz` 직접 로더, `AcousticRAG K=3`, `OnlineFM`, Pull/Push, Post-Rescue)를 외부 크레이트 **0개**의 순수 Rust로 포팅한 실측 결과입니다:

| 연산 (`N=200` 단어, `T=36`, Apple Silicon) | Python + NumPy | **Rust 네이티브 (`-O`)** | 개선 효과 |
| :--- | :---: | :---: | :---: |
| **`qwen_two_tower_v0.3.npz` 로드** | `5.02 ms` | **`1.22 ms`** | **4.1배 빠름** |
| **멀티스케일 검색 + OnlineFM** | `1.230 ms` *(TT 단독)* | **`1.185 ms`** *(TT + FM 전체)* | **더 낮은 지연** |
| **오디오·음소 이중 검증 Post-Rescue** | `2.040 ms` | **`0.038 ms`** | **53.7배 빠름** |
| **프로세스 Peak RSS 메모리** | `37.0 MB` | **`6.06 MB`** | **6.1배 메모리 절감** |

> **런타임 현황**: 정식 `v0.6.0`부터 **Python 런타임 없이** 동작합니다. 단일 `16 MB` 앱 프로세스 안에서 C++20 MLX Metal GPU 추론(`libidiolect_mlx.dylib`, 모델 로드 `~61ms`, 문장 인식 `~80–95ms`)과 외부 의존성 0개 Rust 개인화 하네스(`crates/idiolect-core`, 단위 테스트 `33`개, Swift FFI)가 함께 동작합니다.

### 3. 네이티브 C++20 MLX · 이중 LoRA · 유휴 시간 자동 학습 실측 성능 (Apple Silicon Metal GPU)

| 구성 요소 | 크기 / 메모리 | 실측 속도 | 핵심 특징 |
| :--- | :---: | :---: | :--- |
| **네이티브 MLX ASR (`Idiolect-ASR 0.6B v0.8 8-bit`)** | `960 MB` 가중치 (`425 KB` dylib) | **`~61ms` 로드 · `~80–95ms` 추론** | Python `mlx_audio`와 100% 동일 출력, 사후 문자열 치환 없는 순수 신경망 디코딩 |
| **추임새 Clean ↔ Verbatim 핫스왑 (`verbatim_lora`)** | `4.6 MB` (`r=8`, 4개국어 `bf16`) | **`< 5 ms`** | 베이스 모델 재로드 없이 스타일 슬롯만 즉시 전환 |
| **Rust 개인화 하네스 (`crates/idiolect-core`)** | `6.06 MB` RSS (외부 크레이트 `0`개) | **`1.185ms` 검색** | 멀티스케일 `Two-Tower v0.3` (Pull/Push) + Zero Hard-Drop `K=3` K-Means `AcousticRAG` + `OnlineFM` |
| **드리밍 · 1단계 (Rust 프루닝 & 클러스터링)** | `rust_harness_state.bin` | **`< 2 ms`** | 오래된 클러스터 감쇠(`0.95`), 저가중치 노이즈 프루닝(확정어 보호), 전역 `K=3` K-Means 재클러스터링, 탄성 음소 앵커(`+0.04`) |
| **드리밍 · 2A단계 (인코더 18층 LayerNorm)** | `137 KB` (`74`개 텐서, `66K` 파라미터) | **`~3.0초` (12스텝 AdamW)** | `h0`(`[T, 896]` `fp16`) 기반 `mx::value_and_grad`, L2 Anchor(`λ=2.0`, 앵커 드리프트 `+0.0003`) + Keep/Discard 게이트 |
| **드리밍 · 2B단계 (디코더 상위 10층 LoRA)** | `646 KB` (`layers 18..27`, `q/v/o`, `r=4`) | **`~1.3초` (20스텝 AdamW)** | `af`(`[T, 1024]` `fp16`) 기반 `mx::value_and_grad`, 60:40 앵커 리플레이 + Keep/Discard 게이트, 단축키 입력 시 `<200ms` 즉시 양보 |
| **선택형 한국어 신경망 맞춤법 보정 (GEC)** | `124 MB` (`kogrammar-distil` 8-bit, MIT) | **`~27–32 ms` / 문장** | 네이티브 C++20 MLX 6-enc/3-dec BART, 영문·코드 토큰 보호 + GEC 원복 감지 가드레일 |

### 4. 정식 개인화 하네스 벤치마크 (`real_self_v1` 1-Shot & `public_v0`, [`bench/run.py`](bench/README.md))

| 평가 지표 | Handy (`Whisper-v3-Turbo`, 1.61GB) | Idiolect 기존 (`QwenV06Routed`) | **Idiolect 현재 (`Audio RAG V5`, 0.96GB)** |
| :--- | :---: | :---: | :---: |
| **본인 녹음 · 구어체 정리 (`clean.mer`)** | `0.4141` (추임새 `41.7%`) | `0.2929` | **`0.0909` (추임새 `0%`, Handy 대비 -78%)** |
| **본인 녹음 · 한영 영문 재현 (`mix.latin_term_recall`)** | `6.5%` | `67.7%` | **`83.9%` (Handy 대비 13배)** |
| **본인 녹음 · 전문용어 오류율 (`term.b_wer`)** | `0.9355` | `0.3226` | **`0.1613` (Handy 대비 -83%, 기존 대비 -50%)** |
| **본인 녹음 · 수정 후 재현율 (`learn.recall_post`)** | `6.3%` *(학습 불가)* | `75.0%` | **`87.5%`** |
| **본인 녹음 · 발음 적응 (`pron_k30`, 유성 22문장)** | `0.0627` *(고정)* | `0.0627` | **`0.0396` (-36.8%)** |
| **본인 녹음 · 지연 시간 (`p50_ms`)** | `545.4ms` | `133.4ms` | **`158.0ms` (3.5배 빠름)** |
| **공개 데이터 (`public_v0`, n=260) · 한영 영문 재현** | `8.0%` | `80.0%` | **`84.0%` (Handy 대비 10.5배)** |
| **공개 데이터 (`public_v0`, n=260) · `term.b_wer` / `u_wer`** | `0.7174` / `0.4359` | `0.1957` / `0.3095` | **`0.1739` / `0.1740`** |
| **공개 데이터 (`public_v0`, n=260) · 지연 시간 (`p50_ms`)** | `610.8ms` | `166.2ms` | **`195.2ms` (3.1배 빠름)** |

</details>

<details>
<summary><b>🧠 어떻게 동작하나요? (아키텍처 · Audio RAG V5 · 오디오 파이프라인)</b></summary>

<p align="center">
  <img src="assets/readme/architecture-figure-ko.svg" alt="Idiolect 전체 아키텍처 구조도" width="100%" />
</p>

- **1. 목소리 정돈 + 개인화 음향 인코딩**: Rust DSP로 스피커 에코 제거(AEC) → 배경 소음 억제 → 긴 침묵 압축을 거친 뒤, 개인화된 18층 `audio_tower` LayerNorm(`personal_audio_ln.safetensors`, `137 KB`)이 내 발음·억양·마이크 톤을 표준 음향 특징(`[T, 1024]`)으로 정렬합니다.
- **2. 해석 직전, 이전 목소리 + 단어 매칭으로 힌트 고르기 (`<1.2ms`)**: Rust `PersonalHarness`가 멀티스케일(`4/6/9`) `Two-Tower v0.3` + Z-score 피크 가드(Empirical Bayes Pull · Contrastive Push · 탄성 표준음소 앵커)와 가변 음절 슬라이싱 `AcousticRAG`(Zero Hard-Drop `K=3` 온라인 K-Means 클러스터링)를 동시에 조회하고, `OnlineFMReranker` + 온라인 `rank_w`로 상위 `vocab=` 힌트를 추립니다.
- **3. 이중 LoRA 순수 신경망 해석 + 선택형 GEC**: `Idiolect-ASR 0.6B` 디코더가 `style_lora`(Clean/Verbatim)와 `personal_lora`(내 어휘·표기·말투)를 독립 가산 합성해 `vocab=` 힌트만으로 직접 문장을 생성합니다(MLX 경로 사후 치환 `Post-Rescue` 없음). 선택형 한국어 BART GEC(`~28ms`)는 영문·코드 토큰 보호 및 원복 감지 가드레일 아래에서만 한국어 맞춤법을 보정합니다.
- **4. Wake → Dream 자동 개인화 루프 (프루닝 · 클러스터링 · 이중 신경망 학습)**: `PostEditWatcher`가 주입 후 ~20초간 입력창을 지켜보다가 오인식을 고치면 Rust 하네스에 **즉시 반영(`<2ms`)**하고 원본 음성 없이 `h0`(`[T, 896]` `fp16`) + `af`(`[T, 1024]` `fp16`) 특징만 저장합니다. 이후 Mac 유휴 시간(빈 시간에 자동 / 충전 중만 / 직접 누를 때만, 받아쓰기 시 `<200ms` 즉시 중단)에 **드리밍 3단계**가 돌며: **(1) Rust 클러스터 감쇠(`0.95`)·노이즈 프루닝·전역 `K=3` K-Means 재클러스터링**, **(2A) C++ MLX 18층 인코더 LayerNorm 학습(`137 KB`, `~3.0초`, L2 Anchor `λ=2.0`)**, **(2B) 상위 10층 디코더 Personal LoRA 학습(`646 KB`, `r=4`, `~1.3초`, 60:40 리플레이)**을 각각 Keep/Discard 안전 게이트로 검증해 커밋합니다.

<p align="center">
  <img src="assets/readme/pipeline-diagram-ko.svg" alt="Idiolect 온디바이스 실시간 음성 파이프라인" width="100%" />
</p>

- **Rust DSP 소음 억제**: 조용한 환경(`<-47 dBFS`)에서는 무손실 바이패스, 소음 감지 시 80Hz 하이패스 + 적응형 Wiener 억제 자동 적용.
- **CoreAudio HAL + AEC**: 내장 마이크 단독 수음으로 블루투스 A2DP 스테레오를 보호하고 실시간 스피커 에코 제거 수행.
- **프라이버시**: 모든 개인화 데이터는 로컬 SQLite(`0600`)와 제한 디렉토리(`0700`/`0600`)에만 저장하며 원본 PCM 음성은 즉시 폐기합니다.

</details>

<details>
<summary><b>🛠 소스에서 직접 빌드</b></summary>

> 요구 사항: macOS 15+ (Apple Silicon), Xcode Command Line Tools (`swift` 6.0+), Rust (`cargo`)

```sh
git clone https://github.com/CREE1116/idiolect.git
cd idiolect

cargo test --workspace            # Rust 코어 테스트 (33개 — DSP + 개인화 하네스 + 드리밍)
./scripts/build_app.sh            # dist/Idiolect.app 빌드
./scripts/build_dmg.sh            # dist/Idiolect-macos-arm64.dmg 패키징
open dist/Idiolect.app
```

</details>

---

## 링크 & 라이선스

- [아키텍처 명세서](ARCHITECTURE.md) · [벤치마크 하네스](bench/README.md) · [Python 코어 (`idiolect-core`)](packages/idiolect/README.md) · [Hugging Face 모델 (`Global v0.8`)](https://huggingface.co/lCREEl/idiolect-asr-0.6b-global-v0.8-8bit)
- [CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [MIT License](LICENSE)
