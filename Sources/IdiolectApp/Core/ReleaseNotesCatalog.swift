import Foundation

struct ReleaseNoteEntry: Identifiable, Equatable, Sendable {
    let version: String
    let date: String
    let headline: String
    let highlights: [String]

    var id: String { version }
}

enum ReleaseNotesCatalog {
    static let lastSeenVersionKey = "idiolect.last_seen_version"

    static let all: [ReleaseNoteEntry] = [
        ReleaseNoteEntry(
            version: "0.6.9",
            date: "2026-12-20",
            headline: "오디오 전처리 개선 · 무손실 PCM 전달 · 자기 오염 차단 · 선택형 수정 학습 노치 알림",
            highlights: [
                "Push-to-Talk 시작 직후 첫 64ms 목소리를 배경 소음으로 오인하던 노이즈 제거기 버그와 앞 무음 컷 버그를 고치고, Native MLX 경로에서는 무음을 자르지 않고 원본 16kHz PCM을 무손실 전달해 조용한 발화·첫 음절 인식률을 크게 높였습니다",
                "단축키를 뗀 직후 120ms 여유 버퍼를 수집하고 적응형 노이즈 플로어(SNR) 기반 꼬리 판정을 적용해 끝말 잘림을 방지했습니다",
                "원문 단어를 변형시키던 별도 한국어 BART 맞춤법 보정기, 일반 어절 단어장 자동 오염, 문장 전체 LoRA 자기 오염 경로를 제거하고 오디오 음향 매칭 단어만 힌트로 주입하도록 정리했습니다",
                "목소리 학습 화면에 '수정 학습 시 노치 알림' 선택 토글(기본 OFF)을 추가해 원할 때만 노치 알림을 켜고 확인할 수 있습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.6.8",
            date: "2026-12-20",
            headline: "호흡 경계 실시간 Qwen3-ASR 확정 · 메모리 프리패치 · 발음 지도 희소 연결",
            highlights: [
                "길게 말할 때 숨을 고르는 경계(0.48초 이상 무음)마다 백그라운드 Qwen3-ASR이 앞 구간을 먼저 확정해 노치에 실시간으로 표시하고, 키를 뗄 때는 마지막 짧은 꼬리만 처리해 체감 정제 속도를 크게 끌어올렸습니다",
                "단축키를 누르는 순간 페이지 아웃된 모델 가중치를 백그라운드에서 미리 깨우고, 방금 추출한 음성 특징을 백그라운드 학습에서 재사용해 중복 인코딩과 스레드 경합을 없앴습니다",
                "발음 지도에서 화자 공통 성분을 제거(평균 중심화)하고 진짜 가까운 상위 이웃만 연결하도록 개선해 모든 노드가 거미줄처럼 이어지던 문제를 해결했습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.6.7",
            date: "2026-12-18",
            headline: "받아쓰기 종료 후 정제 지연 단축 · 문장 기호 개인화 학습 지원",
            highlights: [
                "전용 음성 엔진 사용 시 녹음 종료 직후 불필요한 라이브 프리뷰 준비 대기를 즉시 취소하고, 앱 시작 시 Metal 셰이더와 맞춤법 보정기를 미리 예열해 정제 지연을 크게 줄였습니다",
                "받아쓰기 후 물음표(?), 느낌표(!), 괄호 물음표((?)), 쉼표(,) 등 문장 기호만 고친 수정도 단어장을 오염시키지 않고 빈 시간 자동 학습에 반영되도록 개선했습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.6.6",
            date: "2026-12-15",
            headline: "반복 출력 방지 안전장치 · 목소리 학습 실시간 진행률 표시 개선",
            highlights: [
                "받아쓰기 중 같은 구절이 반복 출력되는 현상을 즉시 감지해 차단하고, 발화 길이에 비례한 출력 상한을 적용해 안정성을 높였습니다",
                "수정 기록이 적거나 기준 문장이 부족한 초기 상태에서 무리하게 말투를 바꾸지 않도록 학습 안전 조건을 강화했습니다",
                "목소리 학습 중 진행률 막대가 '준비 중...'에 멈춰 있다가 끝날 때 한꺼번에 차던 문제를 수정해 실시간으로 부드럽게 표시되도록 개선했습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.6.5",
            date: "2026-12-15",
            headline: "빈 시간 자동 목소리 학습 완성 · 단어 인식 및 맞춤법 보호 대폭 강화",
            highlights: [
                "Mac을 쓰지 않는 빈 시간에 내 발음·억양과 자주 쓰는 표기·말투를 자동으로 정리하고 반영하는 온디바이스 학습을 완성했습니다 (빈 시간에 자동 / 충전 중만 / 직접 누를 때만 선택 가능, 받아쓰기 시작 시 즉시 멈춤)",
                "전용 음성 엔진에서 전체 단어장 풀을 소리 특징으로 직접 검색하도록 개선해 한영 전문용어(예: Supabase, PyTorch)가 누락되던 문제를 해결했습니다",
                "한국어 맞춤법 보정기가 영문·코드·단위 철자를 건드리지 못하도록 보호 장치를 추가하고, 사용자가 보정 결과를 원복하면 오학습하지 않도록 개선했습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.6.4",
            date: "2026-12-15",
            headline: "경량 온디바이스 한국어 맞춤법 보정기(네이티브 MLX BART · ~30ms) 추가",
            highlights: [
                "문체 · 문장부호에 '한국어 맞춤법 보정' ON/OFF 스위치를 추가했습니다 — 룰베이스 대신 경량 신경망(kogrammar-distil 8-bit MLX, MIT, ~30ms)이 원문과 한영 혼용을 보존하면서 자잘한 맞춤법·띄어쓰기만 최소한으로 다듬습니다",
                "네이티브 C++20 MLX 런타임(libidiolect_mlx.dylib)에 6층 인코더 / 3층 디코더 BART 추론기를 통합해 Python 없이 Apple Silicon Metal GPU에서 직접 동작합니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.6.3",
            date: "2026-12-15",
            headline: "목소리 적응 학습 네이티브 인프로세스 연동",
            highlights: [
                "목소리 적응 화면에서 '지금 학습하기'를 눌렀을 때 이전 HTTP 데몬에 연결하려다 실패하던 문제를 수정해, 네이티브 Rust 개인화 하네스가 즉시 발음 기억을 동기화·저장하도록 연결했습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.6.2",
            date: "2026-12-15",
            headline: "네이티브 MLX 전용 단일 OS 스레드 고정(스레드 로컬 스트림 오류 해결)",
            highlights: [
                "워밍업과 받아쓰기 추론이 서로 다른 GCD 워커 스레드에서 실행될 때 libmlx 스레드 로컬 스트림 누락으로 '네이티브 MLX 음성 인식에 실패했습니다'가 뜨던 문제를 전용 단일 OS 스레드(DedicatedMLXThread) 고정으로 완전히 해결했습니다",
                "통합 셀프 테스트(--self-test)에 크로스 스레드 Clean/Verbatim 실제 추론 검증을 추가했습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.6.1",
            date: "2026-12-15",
            headline: "Zero-Python 네이티브 MLX 런타임 감지 및 업그레이드 마이그레이션 핫픽스",
            highlights: [
                "단축키 시작 시 런타임 검사(isMLXRuntimeMissing)가 Python(.venv) 대신 네이티브 MLX 런타임(libmlx.dylib · libjaccl.dylib · mlx.metallib)을 우선 인식하도록 수정했습니다",
                "v0.5.x에서 업그레이드한 환경의 구버전 모델 저장소 설정(v0.6-8bit)을 v0.8-8bit로 자동 마이그레이션해 네이티브 런타임 다운로드 404 실패를 방지합니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.6.0",
            date: "2026-12-14",
            headline: "Zero-Python 네이티브 MLX + Rust 엔진 · v0.8 모델 · 추임새 자동 정리 ON/OFF · 스튜디오 개편",
            highlights: [
                "Python 데몬과 가상환경 없이 앱 단일 프로세스 안에서 C++20 MLX Metal GPU와 Rust 개인화 하네스가 직접 동작합니다 (모델 로드 ~61ms · 문장 인식 ~80–95ms, 원클릭 설치 시 Python/uv 불필요)",
                "Idiolect-ASR 0.6B Global v0.8 (8-bit MLX) 모델로 업그레이드해 한국어·영어·일본어·중국어 인식과 고유명사 복원 정확도를 크게 높였습니다",
                "문체 · 문장부호에 '추임새 자동 정리' ON/OFF 스위치를 추가했습니다 — 끄면 4.6 MB 경량 Verbatim LoRA가 모델 재로딩 없이 즉시 전환되어 말한 그대로 받아씁니다",
                "Rust 개인화 하네스(Two-Tower v0.3 · AcousticRAG K=3 · Contrastive Push · 오디오-음소 이중 검증 Post-Rescue)가 발음 기억을 로컬에 영구 저장하며 쓸수록 정확해집니다",
                "스튜디오에 '문체 · 문장부호' 전용 탭을 신설하고 HUD '메뉴바만' 모드, 4개국어 단축키 라벨, 리치 에디터(Muse 등) AX 앵커 탐색과 PCM 버퍼 25초 연장을 반영했습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.5.8",
            date: "2026-12-09",
            headline: "모델 다운로드 실시간 진행률 · 데몬 동시 기동 충돌 수정 · 런타임 상태 정합성 보강",
            highlights: [
                "Hugging Face 임시 캐시(.cache/huggingface/download/*.incomplete) 용량까지 실시간 집계해 모델 다운로드 프로그레스 바가 멈추지 않고 부드럽게 올라가도록 수정했습니다",
                "설치 직후 데몬 워밍업이 2번 동시 호출되어 포트 충돌(Address already in use)로 'MLX 데몬 시작 실패'가 뜨던 레이스를 제거하고, 데몬 기동을 single-flight로 직렬화했습니다",
                "모델·런타임이 삭제된 상태에서 이전 데몬이 남아 있어도 '상주 준비됨'으로 오표시되지 않도록 상태 판정과 새로고침 초기화 로직을 보강했습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.5.7",
            date: "2026-12-09",
            headline: "런타임·모델 무결성 실제 검증 및 데몬 자동 복구",
            highlights: [
                "Python 패키지(mlx-audio 등) 실제 import 검증과 모델 파일(config.json · 가중치 크기 · 토크나이저) 무결성 검증을 적용해 '정상인데 추론 실패'하던 문제를 해결했습니다",
                "/warmup 실패를 무시하던 버그를 고치고, 이전 데몬이 죽은 모델 경로를 물고 있거나 꼬였을 때 /shutdown으로 깔끔히 재기동하도록 개선했습니다",
                "'점검 및 복구' 버튼이 실제 패키지·모델·데몬 적재까지 끝까지 검증하고 문제 시 즉시 복구 또는 원인을 표시합니다",
                "하드코딩된 개발용 로컬 경로 폴백을 전부 제거해 모든 환경에서 앱 관리 폴더(Application Support/Idiolect)와 앱 번들 리소스만 사용하도록 통일했습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.5.6",
            date: "2026-12-09",
            headline: "모델 삭제 감지 · 런타임 점검 · 설치 버튼 복구",
            highlights: [
                "모델 폴더가 지워졌는데 '추론 실패'만 뜨던 문제를 고쳤습니다. 데몬이 모델 없음을 알리면 Apple 엔진으로 전환하고 설치 안내를 띄웁니다",
                "설정 > 음성·엔진에 런타임 점검(Python·데몬·모델 상태)과 '점검 및 복구' 버튼을 추가했습니다",
                "개발용 사본이 남아 있어도 설치 버튼이 숨지 않도록 설치 판단을 앱이 관리하는 모델 폴더 기준으로 바꿨습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.5.5",
            date: "2026-12-09",
            headline: "모델이 없을 때 조용히 에러만 나던 문제 수정",
            highlights: [
                "전용 모델·런타임이 지워져 있으면 받아쓰기는 Apple 온디바이스 엔진으로 바로 이어서 동작하고, 끝난 뒤 '지금 설치' 안내가 한 번 뜹니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.5.4",
            date: "2026-12-09",
            headline: "브라우저 전송 후 오감지 수정 · 음성 엔진 언어 표기 정리",
            highlights: [
                "브라우저(검색창·Threads 등)에서 입력 후 엔터로 전송했을 때 빈 입력창 대신 웹페이지 전체 텍스트가 수정으로 오감지되던 AX 폴백 버그를 수정했습니다",
                "음성 · 엔진 설정의 주 받아쓰기 언어 및 온보딩 언어 카드에서 낡은 모델 표기를 제거해 깔끔하게 정리했습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.5.3",
            date: "2026-12-09",
            headline: "DMG 없이 앱 안에서 바로 끝내는 원클릭 자동 업데이트",
            highlights: [
                "홈 배너와 설정 > 일반·개인정보의 '지금 업데이트' 버튼으로 GitHub Release .zip 다운로드, SHA256 무결성 검증, 압축 해제, quarantine 자동 제거, 원자적 번들 교체 및 자동 재실행까지 앱 안에서 한 번에 완료합니다",
                "업데이트 교체 중 오류가 발생해도 기존 앱 번들을 자동 롤백하며, ~/Library/Application Support/Idiolect/의 모델·단어장·발음 적응 데이터는 100% 보존됩니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.5.2",
            date: "2026-12-09",
            headline: "신규 사용자 원클릭 MLX 런타임 · 전용 모델 자동 설치",
            highlights: [
                "온보딩 3단계(단축키 & 음성 엔진)와 설정 > 음성·엔진 화면에 '전용 모델 설치 (~960 MB)' 원클릭 버튼을 추가했습니다",
                "터미널 없이 앱 안에서 uv/Python 격리 환경(mlx-audio, mlx-lm, idiolect-core) 생성부터 Hugging Face Idiolect-ASR 0.6B Global v0.6 다운로드(실시간 MB 진행률 표시·취소 지원) 및 자동 워밍업까지 한 번에 완료됩니다",
                "Qwen Two-Tower(qwen_two_tower_v0.1.npz) 번들 리소스 탐색 경로를 보강해 신규 설치 환경에서도 Audio RAG V5를 바로 사용할 수 있습니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.5.1",
            date: "2026-12-09",
            headline: "메뉴바 미니멀 학습 프로그레스바 · 노치 HUD 정리 · 아키텍처 문서 및 idiolect-core 패키징",
            highlights: [
                "노치 HUD에서 목소리 학습 캡슐을 제거해 받아쓰기 전용으로 깔끔하게 유지합니다",
                "메뉴바 강아지 아이콘 옆 숫자(3/12) 텍스트를 없애고, 아이콘 바로 아래에 얇은 2.5pt 진행 바가 차오르도록 개선했습니다",
                "논문 스타일 아키텍처 구조도(Figure 1, 한/영 SVG) 추가 및 Audio RAG V5 순수 NumPy 라이브러리(idiolect-core v0.2.0) PyPI 패키징",
                "슬림화된 Rust 정제 코어(polish.rs)에 맞춰 Swift 통합 셀프 테스트(--self-test) 정합성 수정"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.5.0",
            date: "2026-12-09",
            headline: "Audio RAG V5 라이브러리 분리 · 18층 Audio-Tower LN 발음 적응 · 발음 지식 그래프(Voice Wiki)",
            highlights: [
                "개인화 Audio RAG V5 (packages/idiolect 라이브러리 분리): Qwen 전용 Two-Tower(0.71 MB) + 1-Shot Accent EMA + Online Wide+FM 리랭커 + Confirmed-Only Phonetic NMS로 전문용어 오류율 -50%(0.1613), 한영 영문 재현율 83.9%를 달성했습니다",
                "18층 Audio-Tower LayerNorm-Only + Joint Co-Adaptation (132 KB, ~8초): 28층 LLM 디코더는 100% 동결한 채 발음·음색만 적응시키고, 직후 Two-Tower와 Wide+FM 추천 시스템까지 함께 리파인먼트합니다",
                "발음 지식 그래프(Idiolect Voice Wiki) & 청소 기능: 2D 발음 그래프(드래그·줌·1-hop 하이라이트)와 오른쪽 위키 카드(교정 백링크·[[이웃 링크]]) 및 원클릭 비우기 버튼을 추가했습니다",
                "Dynamic Notch 학습 진행 HUD · 메뉴바 강아지 진행 표시 · MLX 모드 Rust 텍스트 리파인 바이패스 · Electron 3-Tier AX 수정 감지 보강"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.4.0",
            date: "2026-12-08",
            headline: "Idiolect-ASR Global v0.6 · 발음 RAG (시간축 NMS) · 오디오+디코더 Personal LoRA",
            highlights: [
                "Idiolect-ASR 0.6B Global v0.6 (8-bit MLX, 960 MB): 23,822건 데이터로 한국어 실제 발화 오차 -44%(0.1536), Hard-Negative 오답 방어 91.7%, 2턴 문맥(ctx=) 100%, 메신저 구어체(style=casual) 및 추론 반복 안전장치를 적용했습니다",
                "발음 RAG (시간축 NMS, <0.5ms) & 발음 맵(포커스 레이더): 수정 발화와 정상 발화 모두에서 0.5초 발음 벡터를 축적해 앱·언어별 맞춤 표기(Docker vs 도커 vs ドッカー)를 자동 회상합니다",
                "End-to-End 오디오+디코더 Personal LoRA (r=4): 디코더뿐 아니라 audio_tower 상위 레이어와 프로젝터(228 KB)까지 함께 학습해 내 목소리·발음 습관에 직접 적응합니다",
                "스마트 오염 방지(토큰 LCS + 공백 무시 발음 구제) & Post-Edit Watcher 고도화(120ms 폴링, 연속 발화 시 즉시 커밋, 8초 정상 발화 자동 학습)"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.3.1",
            date: "2026-12-07",
            headline: "일본어·중국어 MLX 추론/LoRA 완전 연결 및 개인화 안정성 패치",
            highlights: [
                "일본어(ja-JP) · 중국어(zh-CN) MLX 추론 및 Personal LoRA 언어 전달 버그 수정 (4개 언어 엔드투엔드 완결)",
                "Personal LoRA 학습 필터링 강화: 미승인 보류 후보(pendingCandidate)를 제외하고 확정된 교정(autoApplied)만 학습",
                "200개 롤링 샘플 버퍼 상한 도달 시 자동 학습이 멈추던 카운터 버그를 타임스탬프 ID 기반 추적으로 해결",
                "Personal LoRA 저장 디렉터리(0700) 및 샘플·어댑터 파일(0600) 권한 강제 적용"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.3.0",
            date: "2026-12-07",
            headline: "Idiolect-ASR Global v0.5 (4개 언어 통합) · 한국어/English/日本語/中文 앱 UI 지원",
            highlights: [
                "Idiolect-ASR 0.6B Global v0.5 (8-bit MLX, 960 MB): 실제 원어민 육성 10,700건 + 합성 3,497건(총 14,197건, LoRA r=24)으로 한국어·영어·일본어·중국어를 단일 모델 1개로 통합 지원합니다",
                "4개 언어 앱 UI (한국어 · English · 日本語 · 中文): macOS 언어 자동 감지 및 설정에서 즉시 전환 가능하며, 온보딩 언어 선택 및 4개 언어 보이스 캘리브레이션을 제공합니다",
                "전 언어 추임새 제거(0% 잔존) · 중간 수정 · 양방향 vocab= 표기 준수(90–100% 적중) · 실제 육성 오차 대폭 개선(KO -34%, EN -72%, JA -34%, ZH -42%)",
                "로컬 개발용 인증서(Idiolect Dev) 자동 탐색 서명 및 릴리즈 노트 인앱 뷰어 추가"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.2.0",
            date: "2026-12-07",
            headline: "Idiolect-ASR v0.3 · 자동 소음 억제 · 새 홈 & 내 단어 통합",
            highlights: [
                "전용 모델 Idiolect-ASR 0.6B (v0.3): 양방향 단어장 언어 준수(영문/한글), 다중 한영 스위칭, 숫자·단위(512MB, 3시 30분, 35%) 자동 변환, 소음·고속 발화 강건성 강화",
                "제로-컨피그 자동 배경 소음 억제: 조용한 방에서는 원음 그대로 통과하고, 에어컨·팬·카페 잡음이 감지될 때만 Rust DSP가 자동으로 걸러냅니다",
                "Personal LoRA 자동 재적응: 베이스 모델이 업데이트되면 기존 발화 샘플로 새 모델에 맞춰 백그라운드에서 자동으로 다시 적응합니다",
                "홈 화면 개편: 쓰다듬기에 반응하는 강아지 컴패니언과 스크롤 가능한 최근 입력 기록(복사 · 인라인 수정 학습)",
                "내 단어 단일 리스트 통합: 복잡했던 어휘 사전/치환 단어장 탭과 되돌리기 버튼을 정리하고 행 전체 클릭 영역을 개선했습니다",
                "GitHub Releases 자동 업데이트 확인: 새 버전 출시 시 홈 화면과 설정에서 바로 알려줍니다"
            ]
        ),
        ReleaseNoteEntry(
            version: "0.1.0",
            date: "2026-12-07",
            headline: "첫 오픈소스 릴리즈",
            highlights: [
                "Apple 온디바이스(0 MB) 및 Idiolect-ASR 0.6B (8-bit MLX) 2-모드 로컬 음성 입력",
                "외부 크레이트 0개 Rust 정제 코어(<1ms) 및 순수 CoreAudio HAL 블루투스 A2DP 보호",
                "Dynamic Notch HUD, 온보딩 5문장 보이스 캘리브레이션, macOS .dmg / Homebrew 배포"
            ]
        )
    ]

    static var currentEntry: ReleaseNoteEntry? {
        let cur = AppUpdateChecker.normalizedVersion(AppUpdateChecker.currentVersion)
        return all.first { $0.version == cur } ?? all.first
    }

    static func unseenEntryOnLaunch() -> ReleaseNoteEntry? {
        let cur = AppUpdateChecker.normalizedVersion(AppUpdateChecker.currentVersion)
        let seen = UserDefaults.standard.string(forKey: lastSeenVersionKey)
        guard seen != cur else { return nil }
        return currentEntry
    }

    static func markCurrentVersionSeen() {
        let cur = AppUpdateChecker.normalizedVersion(AppUpdateChecker.currentVersion)
        UserDefaults.standard.set(cur, forKey: lastSeenVersionKey)
    }
}
