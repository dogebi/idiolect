# Idiolect (개인어) — 아키텍처 및 방법론 명세서

**Idiolect**는 macOS Apple Silicon용 100% 로컬 우선 Push-to-Talk(PTT) 개인화 음성 입력기입니다.  
네이티브 **Swift 6** 셸, 외부 크레이트 **0개**의 **Rust DSP·개인화 하네스 코어**(`crates/idiolect-core`, 단위 테스트 33개, Peak RSS `6.06 MB`), 그리고 단일 프로세스 내장 **C++20 MLX Metal GPU 추론·학습 엔진**(`native/idiolect-mlx`, `libidiolect_mlx.dylib`, `425 KB`, **Python 런타임 0%**)으로 구성됩니다.

<p align="center">
  <img src="assets/readme/architecture-figure-ko.svg" alt="Idiolect 전체 아키텍처 구조도 (Figure 1)" width="100%" />
</p>

> 공식 웹 기술 문서: [`site/docs/index.html`](https://cree1116.github.io/idiolect/docs/) · 벤치마크 하네스: [`bench/README.md`](bench/README.md)

---

## 1. 전체 시스템 레이어 아키텍처 (Zero-Python 단일 프로세스)

```text
+-----------------------------------------------------------------------------+
|  1. Swift 6 macOS Native Shell (Sources/IdiolectApp, 16 MB 단일 .app)       |
|  - HotkeyManager       : CGEventTap PTT + 140ms 단축키 가드 + Esc 취소       |
|  - AudioCaptureService : CoreAudio HAL 내장 마이크 수음 (Bluetooth A2DP 보호)|
|                          + 250ms 프리롤 링버퍼 + 실시간 스피커 AEC 루프백     |
|  - OriginTargetAnchor  : 발화 시작 PID / BundleID / AXUIElement / CFRange   |
|  - TextInjector        : 1순위 AX 직접 주입 -> 2순위 다중 UTI 클립보드 복원   |
|  - PostEditWatcher     : 입력 후 20s 120ms 폴링 + NBSP/ZWSP 정규화 범위 추적 |
|  - DreamScheduler      : 유휴/전원 감지 (60s 폴링) + <200ms 즉시 양보        |
+----------------------------+------------------------------+-----------------+
                             | C ABI (idiolect_core.h)      | C ABI (dlopen, DedicatedMLXThread)
                             v                              v
+-----------------------------------------+  +-----------------------------------+
| 2. Rust Core (crates/idiolect-core)     |  | 3. Native C++20 MLX Metal Engine  |
| (zero external crates, 33 unit tests)   |  | (native/idiolect-mlx, 425KB dylib)|
| - denoise.rs    : 무음 자동 바이패스 +   |  | - Idiolect-ASR 0.6B Global v0.8   |
|                   80Hz HPF + Wiener     |  |   (8-bit MLX, ~61ms 로드/~85ms추론)|
| - aec.rs        : 스피커 에코 제거       |  | - 이중 LoRA 가산 슬롯 (<5ms 스왑)  |
| - cadence.rs    : 긴 무음 압축 + EWMA   |  |   style(verbatim) + personal(r=4) |
| - two_tower.rs  : NPZ 직접 로드(1.22ms) |  | - 18층 인코더 LN 학습 (137KB, ~3s) |
| - acoustic_rag  : 가변슬라이스+K=3 KMeans|  |   L2 Anchor(λ=2.0) + Keep/Discard |
| - fm_reranker   : 8192-bucket AdaGrad FM|  | - 상위 10층 디코더 LoRA (646KB)    |
| - harness.rs    : Pull/Push + 프루닝/    |  |   value_and_grad ~1.3s/20 steps   |
|                   K=3 드리밍 정리        |  | - 선택형 한국어 BART GEC (~28ms)   |
| - phonetic.rs / codeswitch.rs / polish  |  |   영문 보호 + 원복 감지 가드레일   |
| - learning.rs / storage.rs (SQLite 0600)|  +-----------------------------------+
+-----------------------------------------+
```

---

## 2. 엔진별 처리 파이프라인 (2-Mode)

### A. Idiolect-ASR 0.6B Global v0.8 (네이티브 C++20 MLX, 권장)
1. **녹음 중 (Live Draft)**: `AppleOnDeviceSpeechEngine`이 추가 메모리 부담 없이 노치 HUD 실시간 자막만 표시합니다. (예전처럼 Apple 초안 텍스트로 `vocab` 후보를 사전 필터링하지 않습니다.)
2. **키를 뗀 직후 (Final Pass, `~85–95ms`)**:
   - **DSP 전처리**: Rust DSP(`denoise` → `aec` → `cadence` 긴 침묵 압축)를 거친 16kHz PCM을 C++20 MLX 오디오 인코더로 전달합니다.
   - **개인화 음향 인코딩**: Conv2d + Sinusoidal PE(`h0 [T, 896]`) → 개인화된 **18층 `audio_tower` LayerNorm (`personal_audio_ln.safetensors`, `137 KB`)** → Projector(`af [T, 1024]`).
   - **음향 기반 힌트 검색 (`1.185ms`)**: Rust `PersonalHarness`가 전체 단어장 풀(최대 120개)을 `af`로 직접 조회해 상위 4개의 `vocab=` 힌트를 생성합니다.
   - **순수 신경망 디코딩 + 이중 LoRA 슬롯**: `Idiolect-ASR 0.6B` 28층 디코더가 `mode=clean | vocab=...`으로 문장을 생성합니다. 상위 18~27층은 **독립 가산 이중 LoRA 슬롯**(`y = qlinear(x) + Δ_style + Δ_personal`)을 지원해 추임새 ON/OFF(`verbatim_lora`, `4.6 MB`, `<5ms`)를 바꿔도 `personal_lora`(`646 KB`)가 그대로 유지됩니다.
   - **MLX 경로 사후 치환 없음**: 디코더가 `vocab=`을 따르지 않은 문장을 문자열 규칙으로 덧씌우는 `Post-Rescue`는 MLX 경로에서 사용하지 않습니다.
   - **(선택) 한국어 BART GEC (`~28ms`)**: 사용자가 켠 경우에만 `kogrammar-distil` 8-bit(`124 MB`, MIT)가 한국어 Clean 문장의 맞춤법·띄어쓰기를 보정하되, **ASCII/영문·코드 토큰 불변 가드레일**과 **길이 가드레일(`0.75–1.25×`)**을 통과할 때만 채택합니다.

### B. Apple 온디바이스 기본 엔진 (`0 MB`)
- 별도 모델 다운로드 없이 `SFSpeechRecognizer` + `ContinuousPauseStitcher`로 받아쓰기를 수행하고, Rust `polish.rs`(순수 망설임 소리·사용자 등록 필러 제거, 개인 사전 치환, 앱별 기본 구두점)를 적용합니다.

---

## 3. 실시간 개인화 하네스 방법론 (`crates/idiolect-core`)

1. **Multiscale `Two-Tower v0.3` (`qwen_two_tower_v0.3.npz`, `0.71 MB`, 로드 `1.22ms`)**
   - `audio_tower` 1024차원 출력에서 **멀티스케일 슬라이딩 윈도우(`win = 4/6/9`, 약 `0.32s / 0.48s / 0.72s`)**를 추출해 공용 음소(UPA) 텍스트 임베딩과 내적 유사도를 계산합니다.
   - 고정 임계값 대신 문장 내 후보군 분포 기반 **Z-Score 피크 가드**로 엉뚱한 단어가 오탐으로 튀는 현상을 막습니다 (`FP 0/12`).
2. **Empirical Bayes Positive Pull + Contrastive Push + 탄성 음소 앵커**
   - **Positive Pull**: 관측 횟수 $n$에 따라 학습률 $\alpha = \operatorname{clip}\!\left(\frac{w}{1 + n}, 0.12, 0.65\right)$로 수축합니다(1-shot 교정은 빠르게, 다회 관측은 안정적으로 수렴).
   - **Contrastive Push**: `"팀호 → 티모"`처럼 오인식이 교정되면 오인식 단어 프로토타입을 해당 오디오 윈도우에서 $\beta = \frac{0.25}{1 + 0.5 \cdot \text{confirm}}$만큼 밀어내고, `OnlineFM` 네거티브 1-step을 동시 적용합니다(2~18자, 2어절 이하 가드레일).
   - **탄성 표준 음소 앵커**: 매 업데이트마다 $+0.08 \cdot v_{\text{std}}$를 더해 L2 정규화함으로써 300발화 이상 장기 사용 시에도 벡터 공간 붕괴(drift)를 방지합니다.
3. **가변 음절 슬라이싱 + Zero Hard-Drop `K=3` K-Means `AcousticRAG`**
   - 문장 내 단어 위치 비율과 추정 음절 길이에 맞는 구간만 잘라내 저장합니다.
   - 아웃라이어를 임의 임계값으로 삭제하지 않고(**Zero Hard-Drop**), 단어당 최대 `K=3`개의 다중 발음 클러스터를 유지하며 4개째가 들어오면 코사인 유사도가 가장 가까운 두 클러스터만 가중 병합(`consolidate()`)합니다.
4. **Online Wide+FM Reranker (`8192-bucket`, `dim=16`, AdaGrad)**
   - 음향 점수(`Two-Tower`, `AcousticRAG`) + 현재 앱(`bundleId`) + 언어 + 직전 발화 맥락을 결합해 최종 `vocab=` 상위 4개를 선별합니다.

---

## 4. Wake → Dream 3단계 온디바이스 개인화 방법론

<p align="center">
  <img src="assets/readme/dreaming-loop-ko.svg" alt="Wake to Dream 3단계 온디바이스 개인화 방법론 (Figure 2)" width="100%" />
</p>

### Wake Phase (깨어 있을 때 · `<2ms` 즉시 기억)
- **사후 수정 감지 & 오염 방지**: `PostEditWatcher`가 주입 후 20초간 입력창을 관찰하고, `learning.rs`가 음소·자모 유사도로 오타 교정과 단순 내용 변경(`화요일 → 목요일`)을 분리합니다.
- **GEC 원복 감지 (`lastPreGecText`)**: 한국어 GEC가 문장을 바꿨는데 사용자가 GEC 이전 원문으로 되돌린 경우, ASR은 정상이었으므로 교정 페널티와 학습 에피소드 저장을 자동으로 건너뜁니다.
- **경량 특징 링버퍼 (`episodes/`, 최대 120건, 원본 WAV 0%)**: 교정 시 단일 패스(`idiolect_mlx_encode_audio_with_h0`)로 추출한 `h0.f16`(`[T, 896]`)와 `af.f16`(`[T, 1024]`)만 저장합니다. 확정 교정이 저장되면 최근 90초 내 생성된 미확정 앵커를 자동 삭제해 오인식 앵커 오염을 차단합니다.

### Smart Idle Scheduler & `<200ms` 즉시 양보 (Preemption)
- 60초 주기로 macOS 유휴 시간(`CGEventSource`)과 전원 상태(`IOKit.ps`)를 확인합니다.
  - **빈 시간에 자동 (기본)**: 무입력 5분↑ + 저전력 모드 OFF + 배터리 30%↑ + 미반영 교정 3건↑ (또는 24시간 경과 & 1건↑)
  - **충전 중만**: AC 전원 연결 + 무입력 3분↑
  - **직접 누를 때만**: 수동 실행 전용
- C++ 학습 루프는 매 스텝마다 `std::atomic<bool> cancel_train`을 확인합니다. 받아쓰기 단축키가 눌리면 `<200ms` 안에 학습을 중단하고 메모리를 반환합니다.

### Dream Phase (빈 시간 3단계 정리 및 신경망 흡수)
1. **Stage 1 · Rust 프루닝 & 클러스터링 (`idiolect_harness_dream_consolidate`, `<2ms`)**
   - 모든 `AcousticRAG` 클러스터 가중치를 `× 0.95`로 시간 감쇠하고, 가중치 `< 0.25`인 일회성 노이즈 클러스터를 **프루닝(Pruning)**합니다(단, 확정어 `confirm ≥ 2`는 영구 보호).
   - 전역 `K=3` K-Means 재병합 후 `personal_tt`에 탄성 표준 음소 보정(`0.96·v + 0.04·std_v`)을 적용합니다.
2. **Stage 2A · C++20 MLX 18층 인코더 LayerNorm 학습 (`personal_audio_ln.safetensors`, `137 KB`, `~3.0초`)**
   - **목적**: 화자 고유 발음·억양·마이크 특성을 표준 음향 공간으로 정렬.
   - `h0`(`[T, 896]`)를 입력으로 `audio_tower` 전체 18층 LayerNorm + `ln_post`(`74`개 텐서 = `66,304` 파라미터)만 매번 베이스 가중치에서 시작해 12스텝 AdamW(`mx::value_and_grad`)로 학습합니다.
   - **Audio-Feature L2 Anchor**: $\mathcal{L} = \mathcal{L}_{\text{CE}} + 2.0 \cdot \operatorname{MSE}(af, af_0)$로 일반 발화·타 화자 회귀를 차단하고, Keep/Discard 게이트(교정 손실 `≥5%` 개선 & 앵커 증가 `≤+0.05`) 통과 시에만 원자적으로 커밋합니다.
3. **Stage 2B · C++20 MLX 상위 10층 디코더 Personal LoRA 학습 (`personal_lora.safetensors`, `646 KB`, `~1.3초`)**
   - **목적**: 고유명사·한영 표기·말투 습관을 디코더 가중치에 직접 각인.
   - 디코더 하위 `0~17층`은 100% 동결해 출력 `h18`을 1회 캐싱하고, 상위 `18~27층`의 `q/v/o_proj`(`r=4`, `60`개 행렬 = `327K` 파라미터)만 **60% 교정 + 40% 앵커 리플레이 믹스**로 20스텝 AdamW 학습합니다.
   - Keep/Discard 게이트(교정 손실 `≥8%` 개선 & 앵커 증가 `≤+0.05`) 통과 시에만 원자적으로 커밋·핫로드합니다.

---

## 5. 에블레이션 스터디 (Ablation Studies — 왜 각각의 기술이 필요한가?)

모든 수치는 실제 Apple Silicon 기기에서 본인 육성(`real_self_v1` / 실제 녹음 에피소드) 및 공개 데이터(`public_v0`)로 직접 측정한 결과입니다.

### Ablation 1 · `vocab=` 음향 힌트 검색 & Personal LoRA (MLX 순수 신경망, Post-Rescue 0%)
실제 사용자 육성 3건(`"Supabase로 512MB 배포할게요"`)에서 사후 문자열 치환(`Post-Rescue`) 없이 순수 모델 출력만 비교한 결과입니다:

| 구성 (Post-Rescue 완전 제거) | 녹음 1 | 녹음 2 | 녹음 3 | 핵심 증명 |
| :--- | :--- | :--- | :--- | :--- |
| **Base (`vocab` 없음)** | 슈퍼 베이스로 512메가바이트 배포할게요. | 스파 베이스로 512메가바이트 배포할게요. | 스파 베이스로 512MB 배포할게요. | 0/3 영문 실패 — 음향 힌트 필수 |
| **`+ Rust 음향 힌트 (vocab=Supabase)`** | **`Supabase로 512MB 배포할게요.`** | `Supabase로 512MB 메모리 할게요.` *(배포 오인식)* | **`Supabase로 512MB 배포할게요.`** | 3/3 영문 성공 — **Post-Rescue 불필요 증명** |
| **`+ Personal LoRA (layers 18..27)`** | **`supabase로 512MB 배포할게요`** | **`Supabase로 512MB 배포할게요`** *(배포까지 교정!)* | **`Supabase로 512MB 배포할게요`** | 비-vocab 어휘 오인식(`메모리→배포`)까지 디코더가 직접 교정 |

### Ablation 2 · 인코더 18층 LayerNorm + L2 Anchor (`λ=2.0`)의 필요성
| 구성 | 발음 적응 (`pron_k30` CER) | 네이티브 12스텝 교정 손실 | 정상 앵커 손실 변화 | 결론 |
| :--- | :---: | :---: | :---: | :--- |
| **정적 베이스 인코더 (LN 미학습)** | `0.0627` | `0.4000` | `0.0038` | 고유 발음·마이크 특성 미적응 |
| **`+ 18층 Audio-Tower LN (L2 Anchor λ=2.0)`** | **`0.0396` (-36.8%)** | **`0.2867` (-28.3%, `3.07s`)** | **`0.0041` (`+0.0003`)** | 일반 발화 드리프트 사실상 `0`으로 발음 인식만 정밀 개선 |

### Ablation 3 · 디코더 상위 10층 LoRA + 60:40 앵커 리플레이 + `+0.05` 게이트의 필요성
| 구성 | 학습 속도 (20스텝) | 앵커 손실 변화 | 비-교정 문장(앵커) 출력 | 결론 |
| :--- | :---: | :---: | :--- | :--- |
| **70:30 믹스 + `lr=3e-4` + `+0.08` 게이트** | `1.29s` | `0.0038 → 0.0780` (`+0.074`) | `헛수고였다.` → `헛수고였다!` *(부호 누출)* | 공격적 LR·느슨한 게이트는 앵커 문장 오염 유발 |
| **상위 10층(`18..27`) + 60:40 + `lr=1.2e-4` + `+0.05` 게이트** | **`~1.3s` (`646 KB`)** | **`≤ +0.05` 엄격 차단** | **원문 보존 (미통과 시 자동 롤백)** | 하위 `0~17층` 동결 + 60:40 리플레이로 과적합 방지 |

### Ablation 4 · Zero Hard-Drop `K=3` K-Means + 드리밍 프루닝 + 탄성 앵커의 필요성
| 메모리 관리 전략 | 비표준 다중 발음 보존 | 300발화+ 장기 드리프트 | 일회성 노이즈 축적 | 결론 |
| :--- | :---: | :---: | :---: | :--- |
| **고정 아웃라이어 컷오프 (Hard-Drop)** | ✕ 비표준 발음 영구 탈락 | 보통 | 낮음 | 개인 특유 발음 학습 불가 |
| **무제한 EMA (앵커·프루닝 없음)** | △ 단일 평균으로 뭉개짐 | ✕ 공간 붕괴 | ✕ 오탐 누적 | 장기 사용 시 정확도 저하 |
| **Zero Hard-Drop `K=3` + 감쇠(`0.95`)/프루닝 + 탄성 앵커** | **✓ 단어당 3개 서브 발음 보존** | **✓ 탄성 보정(`+0.08`/`+0.04`)** | **✓ `<0.25` 프루닝 (`confirm≥2` 보호)** | 단기 수용성과 장기 안정성 동시 달성 (`<2ms`) |

### Ablation 5 · 한국어 BART GEC 영문·코드 토큰 불변 + 원복 감지 가드레일의 필요성
| 구성 | 입력 (`ASR 출력`) | 출력 (`최종 주입`) | 문제 / 효과 |
| :--- | :--- | :--- | :--- |
| **순정 `kogrammar-distil` (가드레일 없음)** | `supabase로 125GB 배포할게요.` | `suppbase로 125GB 배포할게요.` | 한국어 BPE 모델이 영문 철자를 손상 |
| **`+ ASCII/영문 불변 + 원복 감지 가드레일`** | `supabase로 125GB 배포할게요.` | **`supabase로 125GB 배포할게요.`** | 영문·단위 변경 시 GEC 즉시 기각 + GEC 원복 시 ASR 오학습 차단 |

### Ablation 6 · Zero-Python 네이티브 C++20 MLX + Rust vs Python 데몬
| 지표 (`N=200` 단어, Apple Silicon) | Python + NumPy 데몬 | **네이티브 C++20 MLX + Rust** | 개선 효과 |
| :--- | :---: | :---: | :---: |
| **`.npz` Two-Tower 로드** | `5.02 ms` | **`1.22 ms`** | **4.1× 빠름** |
| **멀티스케일 검색 + OnlineFM** | `1.230 ms` *(TT 단독)* | **`1.185 ms`** *(TT + FM 전체)* | **더 낮은 지연** |
| **하네스 Peak RSS 메모리** | `37.0 MB` | **`6.06 MB`** | **6.1× 메모리 절감** |
| **앱 패키징 / 외부 런타임** | Python + `uv` 필수 | **`16 MB` 단일 `.app` (Python 0%)** | 설치 실패·데몬 포트 충돌 원천 제거 |

---

## 6. 정식 End-to-End 벤치마크 (`bench/run.py`)

| 벤치마크 (`real_self_v1` n=265 · `public_v0` n=260) | Handy (`Whisper-v3-Turbo`, 1.61GB) | Idiolect 기존 (`QwenV06Routed`) | **Idiolect 현재 (0.96GB)** |
| :--- | :---: | :---: | :---: |
| `clean.mer` (`real_self_v1`) | `0.4141` (추임새 `41.7%`) | `0.2929` | **`0.0909` (추임새 `0%`, -78%)** |
| `mix.latin_term_recall` (`real_self_v1` / `public_v0`) | `6.5%` / `8.0%` | `67.7%` / `80.0%` | **`83.9%` / `84.0%`** |
| `term.b_wer` (`real_self_v1` / `public_v0`) | `0.9355` / `0.7174` | `0.3226` / `0.1957` | **`0.1613` / `0.1739`** |
| `learn.recall_post` (`real_self_v1`) | `6.3%` *(학습 불가)* | `75.0%` | **`87.5%`** |
| `pron_k30` (유성 22문장 CER) | `0.0627` *(고정)* | `0.0627` | **`0.0396` (-36.8%)** |
| `speed.p50_ms` (`real_self_v1` / `public_v0`) | `545.4ms` / `610.8ms` | `133.4ms` / `166.2ms` | **`158.0ms` / `195.2ms` (3.1–3.5×)** |
