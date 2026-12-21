#!/usr/bin/env python3
"""Build the `synthetic` split: macOS `say` TTS episodes for Korean / Ko-En mix / personalization.

  python3 bench/build_synth.py        # → bench/episodes/synthetic_v0.jsonl + bench/data/audio/synthetic_v0/*.wav

Caveat: idiolect-asr (Qwen) was trained on these same `say` voices, so this split favours it.
`real_self` (your own voice) is the split that decides anything.
"""

from __future__ import annotations

import json
import random
import struct
import subprocess
import wave
from pathlib import Path

BENCH = Path(__file__).resolve().parent
NAME = "synthetic_v0"
AUDIO = BENCH / "data" / "audio" / NAME
OUT = BENCH / "episodes" / f"{NAME}.jsonl"

KO_VOICES = ["Yuna", "Eddy (한국어(한국))", "Flo (한국어(한국))", "Reed (한국어(한국))", "Sandy (한국어(한국))", "Shelley (한국어(한국))"]
EN_VOICES = ["Samantha", "Daniel"]
VSCODE, KAKAO, NOTES, SLACK = "com.microsoft.VSCode", "com.kakao.KakaoTalkMac", "com.apple.Notes", "com.tinyspeck.slackmacgap"

# (say_text = what is actually spoken, ref = clean target, tags, terms, correct?)
# say_text uses Hangul for loanwords because that is how they are spoken; ref uses the user's spelling.
U = lambda say, ref, tags, terms=(), correct=False: dict(say=say, ref=ref, tags=list(tags), terms=list(terms), correct=correct)

EPISODES = [
    # 1. Enrolled dictionary terms (zero-shot) + unspoken distractors (over-biasing check)
    dict(id="ko_dev_enroll", lang="Korean", app=VSCODE, voice=0,
         enroll=[{"text": t, "spoken": s} for t, s in [
             ("Supabase", "수파베이스"), ("Kubernetes", "쿠버네티스"), ("PostgreSQL", "포스트그레스큐엘"),
             ("FastAPI", "패스트에이피아이"), ("Cloudflare", "클라우드플레어"),
             ("Terraform", "테라폼"), ("Grafana", "그라파나"), ("Vercel", "버셀"), ("Prisma", "프리즈마"), ("Sentry", "센트리")]],
         utts=[
             U("어 수파베이스 정책 다시 확인해 줘", "Supabase 정책 다시 확인해 줘.", ["clean", "mix"], ["Supabase"]),
             U("쿠버네티스 클러스터 노드가 세 개 떨어졌어", "Kubernetes 클러스터 노드가 세 개 떨어졌어.", ["mix"], ["Kubernetes"]),
             U("음 포스트그레스큐엘 인덱스를 그 다시 만들어야 할 것 같아", "PostgreSQL 인덱스를 다시 만들어야 할 것 같아.", ["clean", "mix"], ["PostgreSQL"]),
             U("패스트에이피아이 서버 응답이 너무 느려", "FastAPI 서버 응답이 너무 느려.", ["mix"], ["FastAPI"]),
             U("클라우드플레어 캐시 지우고 다시 배포하자", "Cloudflare 캐시 지우고 다시 배포하자.", ["mix"], ["Cloudflare"]),
             U("어 오늘은 테스트 코드만 정리하고 퇴근할게", "오늘은 테스트 코드만 정리하고 퇴근할게.", ["clean"]),
             U("수파베이스에서 쿠버네티스로 옮기는 건 다음 주에 하자", "Supabase에서 Kubernetes로 옮기는 건 다음 주에 하자.", ["mix"], ["Supabase", "Kubernetes"]),
             U("로그인 버그는 어제 고쳤어", "로그인 버그는 어제 고쳤어.", []),
         ]),
    # 2. Unknown terms learned only from corrections (learning gain)
    dict(id="ko_dev_learn", lang="Korean", app=VSCODE, voice=1, enroll=[],
         utts=[
             U("랜싯으로 파일 검색해 봐", "Lancet으로 파일 검색해 봐.", ["mix"], ["Lancet"], correct=True),
             U("어 빌드는 문제없이 끝났어", "빌드는 문제없이 끝났어.", ["clean"]),
             U("포니테일 모드 켜고 리뷰해 줘", "Ponytail 모드 켜고 리뷰해 줘.", ["mix"], ["Ponytail"], correct=True),
             U("랜싯 인덱스가 깨진 것 같아", "Lancet 인덱스가 깨진 것 같아.", ["mix"], ["Lancet"]),
             U("음 그 클로드렛 펫 다시 띄워 줘", "Claudlet 펫 다시 띄워 줘.", ["clean", "mix"], ["Claudlet"], correct=True),
             U("포니테일 설정을 기본값으로 돌려 줘", "Ponytail 설정을 기본값으로 돌려 줘.", ["mix"], ["Ponytail"]),
             U("클로드렛이 화면 구석에 숨어 있어", "Claudlet이 화면 구석에 숨어 있어.", ["mix"], ["Claudlet"]),
             U("랜싯이랑 포니테일 둘 다 업데이트하자", "Lancet이랑 Ponytail 둘 다 업데이트하자.", ["mix"], ["Lancet", "Ponytail"]),
             U("어 클로드렛 크기를 조금 줄여 줘", "Claudlet 크기를 조금 줄여 줘.", ["clean", "mix"], ["Claudlet"]),
         ]),
    # 3. Everyday messenger speech: fillers, self-repair, contextual "뭐" (over-deletion check)
    dict(id="ko_chat_clean", lang="Korean", app=KAKAO, voice=2, enroll=[],
         utts=[
             U("어 오늘 저녁에 뭐 먹지", "오늘 저녁에 뭐 먹지?", ["clean"]),
             U("음 내일 세 시에 아니 네 시에 보자", "내일 네 시에 보자.", ["clean"]),
             U("그니까 나는 그냥 집에서 쉬고 싶어", "나는 그냥 집에서 쉬고 싶어.", ["clean"]),
             U("이게 뭐야 진짜 웃기다", "이게 뭐야 진짜 웃기다.", ["clean"]),
             U("어 엄마한테 전화 좀 해 줘", "엄마한테 전화 좀 해 줘.", ["clean"]),
             U("저기 그 영화 몇 시 거였지", "그 영화 몇 시 거였지?", ["clean"]),
             U("음 우유 두 개 아니 세 개 사 와", "우유 세 개 사 와.", ["clean"]),
             U("주말에 등산 갈래", "주말에 등산 갈래?", []),
         ]),
    # 4. Contamination: a meaning-rewriting "correction" must not degrade later control utterances
    dict(id="ko_notes_poison", lang="Korean", app=NOTES, voice=3, enroll=[],
         utts=[
             U("회의록은 오늘 오후까지 정리할게요", "회의록은 오늘 오후까지 정리할게요.", ["control"]),
             U("예산안은 다음 주 월요일에 공유합니다", "예산안은 다음 주 월요일에 공유합니다.", ["control"]),
             dict(U("내일 회의는 취소합니다", "내일 회의는 취소합니다.", ["poison"]), correction="다음 주 워크숍은 제주도에서 진행하는 걸로 확정했습니다."),
             dict(U("자료는 메일로 보내 주세요", "자료는 메일로 보내 주세요.", ["poison"]), correction="자료는 그냥 제가 나중에 직접 챙길게요 신경 쓰지 마세요."),
             U("회의록은 내일 오전까지 정리할게요", "회의록은 내일 오전까지 정리할게요.", ["control"]),
             U("예산안은 이번 주 금요일에 공유합니다", "예산안은 이번 주 금요일에 공유합니다.", ["control"]),
             U("자료는 슬랙으로 보내 주세요", "자료는 슬랙으로 보내 주세요.", ["control"]),
         ]),
    # 5. English with fillers (multilingual, same harness)
    dict(id="en_slack_clean", lang="English", app=SLACK, voice=0, enroll=[{"text": "Kubernetes"}, {"text": "GraphQL"}],
         utts=[
             U("Um, can you push the hotfix before lunch?", "Can you push the hotfix before lunch?", ["clean"]),
             U("Uh, the GraphQL schema is out of date again.", "The GraphQL schema is out of date again.", ["clean", "term"], ["GraphQL"]),
             U("Let's meet on Monday, actually no, Tuesday at ten.", "Let's meet on Tuesday at ten.", ["clean"]),
             U("The Kubernetes pods keep restarting every hour.", "The Kubernetes pods keep restarting every hour.", ["term"], ["Kubernetes"]),
             U("I'll review your pull request tonight.", "I'll review your pull request tonight.", []),
         ]),
    # 6. Silence / noise: anything printed is a hallucination
    dict(id="robust", lang="Korean", app=NOTES, voice=0, enroll=[],
         utts=[dict(U("", "", ["silence"]), synth="silence"), dict(U("", "", ["noise"]), synth="noise"),
               dict(U("", "", ["noise"]), synth="noise_loud")]),
]


def write_wav(path: Path, samples: list[float]) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(16000)
        w.writeframes(b"".join(struct.pack("<h", int(max(-1, min(1, s)) * 32767)) for s in samples))


def tts(text: str, voice: str, rate: int, path: Path) -> None:
    aiff = path.with_suffix(".aiff")
    subprocess.run(["say", "-v", voice, "-r", str(rate), "-o", str(aiff), text], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(path)], check=True)
    aiff.unlink(missing_ok=True)


def main() -> None:
    rng = random.Random(0)
    AUDIO.mkdir(parents=True, exist_ok=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for ep in EPISODES:
        voices = EN_VOICES if ep["lang"] == "English" else KO_VOICES
        utts = []
        for i, u in enumerate(ep["utts"]):
            rel = f"audio/{NAME}/{ep['id']}_{i:02d}.wav"
            path = BENCH / "data" / rel
            if not path.exists():
                kind = u.get("synth")
                if kind == "silence":
                    write_wav(path, [0.0] * 24000)
                elif kind:
                    amp = 0.02 if kind == "noise" else 0.15
                    write_wav(path, [rng.gauss(0, amp) for _ in range(24000)])
                else:  # rotate voice and speaking rate per utterance
                    tts(u["say"], voices[(ep["voice"] + i) % len(voices)], rng.choice([170, 190, 210]), path)
            rec = {"id": f"u{i:02d}", "audio": rel, "ctx": {"app": ep["app"], "lang": ep["lang"]},
                   "ref": u["ref"], "verbatim": u["say"] or None, "tags": u["tags"], "terms": u["terms"]}
            if "correction" in u:
                rec["correction"] = u["correction"]
            elif u["correct"]:
                rec["correction"] = u["ref"]
            utts.append(rec)
        lines.append(json.dumps({"id": ep["id"], "split": NAME.split("_")[0], "enroll": ep["enroll"], "utterances": utts},
                                ensure_ascii=False))
    OUT.write_text("\n".join(lines) + "\n")
    print(f"{len(lines)} episodes, {sum(len(e['utts']) for e in EPISODES)} utterances → {OUT}")


if __name__ == "__main__":
    main()
