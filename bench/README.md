# Idiolect Bench v0 — 하네스 단위 평가 스펙

평가 대상은 **모델 하나가 아니라 "시스템" = 하네스 + 모델 조합**이다.
같은 모델이라도 DSP·추천기·polish·학습 루프 설정이 다르면 다른 시스템으로 본다.
"이 모델 좋아?"가 아니라 **"사용자가 PTT 키를 떼고 받는 최종 텍스트가 좋아지나?"**를 잰다.

## 1. 시스템 인터페이스 (SUT)

모든 후보(현재 v0.6 하네스, 바텀업 트랜스듀서 하네스 등)는 이 4개 메서드만 구현한다.

```python
class System:
    def reset(self, state_dir: Path) -> None          # 빈 개인 상태(사전·RAG·FM)로 초기화
    def enroll(self, terms: list[dict]) -> None        # 사용자가 사전에 등록한 용어 [{text, lang?, app?}]
    def transcribe(self, audio: np.ndarray, sr: int, ctx: dict) -> str
        # 마이크 PCM → DSP → 엔진 → 추천기 → polish → "주입될 최종 텍스트"
        # ctx = {app, lang?, prev_text?}
    def feedback(self, output: str, corrected: str, ctx: dict) -> None
        # PostEditWatcher가 잡은 사후 수정을 그대로 전달 (학습 루프)
```

- 러너가 `transcribe` 전체 벽시계 시간을 잰다 = **PTT 뗀 순간 → 텍스트** 지연.
- 시스템 내부 모듈별 지연은 선택적으로 `self.last_timings: dict[str, float]`에 넣으면 리포트에 같이 찍힌다.

## 2. 데이터 단위: 에피소드

개인화는 "시간에 따라 좋아지는가"라서 문장 단위가 아니라 **에피소드(한 사용자의 연속 세션)** 단위로 평가한다.

```jsonc
// episodes/*.jsonl, 한 줄 = 한 에피소드
{
  "id": "ko_dev_01",
  "split": "synthetic",            // synthetic | real_self | public
  "enroll": [{"text": "Supabase", "lang": "en"}, ...],   // 방해 용어 포함 (실제 발화되는 건 일부)
  "utterances": [
    {
      "id": "u00",
      "audio": "audio/ko_dev_01/u00.wav",     // bench/data/ 기준 상대경로
      "ctx": {"app": "vscode"},
      "ref": "수파베이스 RLS 정책 확인해 줘.",   // 깔끔한 정답 (필러 제거·자가정정 반영)
      "verbatim": "어 수파베이스 그 RLS 정책 좀 확인해 줘.",  // 실제 말한 것 (선택)
      "tags": ["clean", "mix", "term"],       // 어떤 트랙에 집계될지
      "terms": ["RLS"],                        // 반드시 맞아야 하는 개인 용어 (B-WER 대상)
      "correction": "Supabase RLS 정책 확인해 줘."  // 있으면 transcribe 후 feedback 호출
    }
  ]
}
```

- `correction`이 있는 발화 → 러너가 `feedback(output, correction)` 호출. 같은 용어가 에피소드 뒤쪽에 다시 나오면 **학습 효과**로 집계.
- `tags`에 `poison`이 붙은 발화 → correction이 의미 재작성(오염성 편집). 이후 control 발화가 나빠지면 오염.
- `tags`에 `silence`/`noise` → ref는 빈 문자열. 뭔가 출력하면 환각.

## 3. 트랙과 지표 (요구사항 1:1)

| 트랙 | 요구 | 주 지표 | 보조 지표 |
|---|---|---|---|
| **clean** | 말버릇 무음처리 | clean MER (정답=ref) | 필러 잔존율, **내용어 과삭제율** (verbatim에도 ref에도 있는 단어를 지운 비율) |
| **mix** | 다국어 혼용 | MER | 영문 용어 표기 정확도 (`Docker` vs `도커`, ctx.app 기준) |
| **term** | 개인화(용어) | **B-WER** = terms 재현 실패율 | **U-WER** (용어 외 나머지 오류율, 바이어싱 부작용), 미발화 용어 오삽입 수 |
| **learn** | 개인화(적응) | 학습 이득 = 교정 전 첫 등장 vs 교정 후 재등장 term 재현율 차 | 오염 Δ (poison 이후 control MER 변화) |
| **speed** | 작고 빠를 것 | 지연 p50/p95 (ms), 지연/오디오초 | 모델+자산 디스크 크기, peak RSS (시스템이 `footprint()` 제공 시) |
| **robust** | (공통) | 무음·잡음 환각율 | — |
| **retrieval** | 개인화(용어) 1단: 발음으로 거르기 | recall = 발화된 term이 엔진에 넘어간 후보 안에 있던 비율 | 후보 수, distractor_share (후보 중 미발화 비율) |
| **injection** | 개인화(용어) 2단: 모델에 넣기 | used_when_retrieved = 후보에 있었을 때 출력에 맞게 나온 비율 | hit_when_missed (후보 밖인데 맞힘), distractor_inserted (미발화 후보 삽입률) |
| **pron** | 개인화(발음) | `test_k{K}` = 본인 발화 K개로 적응한 뒤 held-out 본인 문장 MER (K-곡선) | `other_k{K}` = 다른 화자 MER, 적응으로 나빠지면 안 됨 |

retrieval/injection은 시스템이 `last_timings["candidates"]`로 그 발화에 주입한 후보를 노출할 때만 계산된다.
`feedback: false`인 발화는 채점만 하고 시스템에 되먹이지 않는다(pron 테스트용).

**MER (Mixed Error Rate)**: 한글·CJK는 글자 단위, 라틴/숫자는 단어 단위로 토큰화한 편집거리 ÷ 정답 토큰 수.
비교 전 정규화: 소문자, 구두점 제거, 공백 정리. 숫자 표기(`50` vs `오십`)는 v0에선 정규화하지 않는다 → 시스템이 맞춰야 할 몫.

## 4. 스플릿

| split | 내용 | 용도 | 커밋 |
|---|---|---|---|
| `synthetic` | macOS `say` TTS로 만든 한/영/혼용 에피소드 | 회귀 테스트, CI | 스크립트만 커밋, 오디오는 재생성 |
| `real_self` | **본인 목소리 녹음** (실제 말버릇·발음·용어) | 진짜 판단 기준 | **절대 커밋·학습 금지** |
| `public` | KsponSpeech eval_clean/eval_other 일부 등 | 외부 비교 기준점 | 다운로드는 각자, 경로만 |

`real_self` 만들기: `experiments/cohere-nano-bench/.venv/bin/python bench/record/record.py`로 녹음(약 15~20분, 102문장)한 다음
`python3 bench/build_real_self.py`를 실행한다. `--tts`를 붙이면 같은 프롬프트를 `say`로 읽은 파이프라인 점검용 `real_self_tts_v1`이 나온다.

규칙: 벤치 문장은 어떤 학습 데이터에도 넣지 않는다. `real_self`가 바뀌면 버전을 올린다(`real_self_v1`…).

## 5. 합격선 (v0, 바텀업 엔진 졸업 조건 초안)

현재 v0.6 하네스를 첫 실행으로 **베이스라인**을 박고, 새 시스템은 아래를 모두 만족해야 교체한다.

- speed: 지연 p95 ≤ 베이스라인, 디스크 ≤ 베이스라인 50%
- clean / mix MER: 베이스라인 대비 악화 ≤ 0.5%p
- term B-WER: 베이스라인보다 좋을 것, U-WER 악화 ≤ 0.5%p
- learn: 학습 이득 > 0, 오염 Δ ≤ 0.5%p
- robust: 환각율 0%

(숫자는 베이스라인 첫 실행 뒤에 확정한다.)

## 6. 실행

```bash
PY=./experiments/qwen3-asr-refine/.venv/bin/python   # numpy 필요
$PY bench/run.py --system path/to/system.py:MySystem --episodes bench/episodes/*.jsonl
$PY bench/run.py --selftest && $PY bench/metrics.py   # 러너·지표 자체 검증
```

리포트는 `bench/reports/<system>_<timestamp>.json` (gitignore).
