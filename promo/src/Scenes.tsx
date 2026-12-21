import React from 'react';
import { useCurrentFrame } from 'remotion';
import { Bg, Camera } from './Stage';
import { AppIcon, C, Caption, Caret, Dog, Editor, FONT, HudPhase, Keycap, MacScreen, MONO, NotchHUD, life, mix, prog } from './ui';

const WIDE = { s: 0.8, fx: 720, fy: 450 };
const lerpCam = (a: typeof WIDE, b: typeof WIDE, t: number) => ({ s: mix(a.s, b.s, t), fx: mix(a.fx, b.fx, t), fy: mix(a.fy, b.fy, t) });

// ---------------------------------------------------------------- 1. Intro
// Same greeting as the site hero (scrubHero phase 1): hop 14px, pop 6%, one head shake ±11°, smile, sound rings.
// The bark sound is at BARK (audio/gen_audio.py: 0.47s).
const BARK = 14;
export const Intro: React.FC = () => {
	const f = useCurrentFrame();
	const appear = prog(f, 0, 10);
	const b = Math.min(1, Math.max(0, (f - 8) / 30)); // greeting phase 0..1 over 1s
	const env = Math.sin(b * Math.PI);
	const wag = Math.sin(b * Math.PI * 2) * 11 * env;
	const smile = prog(f, 10, 6) * (1 - prog(f, 40, 8));
	const settle = prog(f, 40, 22);
	const size = mix(340, 220, settle);
	const out = 1 - prog(f, 80, 10);
	return (
		<>
			<Bg />
			<div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', opacity: out }}>
				<div style={{ textAlign: 'center' }}>
					<div style={{ position: 'relative', display: 'inline-block', transform: `translateY(${-14 * env + mix(90, 0, settle)}px) scale(${(1 + 0.06 * env) * mix(0.9, 1, appear)})`, opacity: appear }}>
						{[0, 1, 2].map((i) => {
							const r = prog(f, BARK + i * 5, 36);
							return (
								<div key={i} style={{ position: 'absolute', inset: -44, borderRadius: '50%', border: '3px solid rgba(21,128,61,0.25)', opacity: r > 0 && r < 1 ? Math.min(1, r * 4) * (1 - r) * 0.9 : 0, transform: `scale(${mix(0.8, 1.36, r)})` }} />
							);
						})}
						<div style={{ transform: `rotate(${wag}deg)`, borderRadius: size * 0.22, boxShadow: '0 30px 60px -24px rgba(20,20,19,0.3)', overflow: 'hidden' }}>
							<Dog size={size} smile={smile} />
						</div>
					</div>
					<div style={{ fontSize: 76, fontWeight: 700, letterSpacing: -2, color: C.ink, marginTop: 40, opacity: prog(f, 48, 16) }}>
						말하면, 내 말투 그대로.
					</div>
					<div style={{ fontSize: 30, color: C.ink2, marginTop: 18, opacity: prog(f, 56, 16) }}>
						Idiolect · 쓸수록 정확해지는 Mac 로컬 음성 입력
					</div>
				</div>
			</div>
		</>
	);
};

// ---------------------------------------------------------------- 2. Dictation
const SPEECH = ['음…', '목요일에,', '어…', '슈퍼베이스로', '배포할게요'];

export const Dictation: React.FC = () => {
	const f = useCurrentFrame();
	const PRESS = 36;
	const RELEASE = 244;
	const DONE = 262;
	const zoomIn = prog(f, 26, 30);
	const zoomOut = prog(f, 330, 34);
	const NOTCH = { s: 1.9, fx: 720, fy: 150 };
	const cam = lerpCam(lerpCam(WIDE, NOTCH, zoomIn), { s: 1.06, fx: 720, fy: 330 }, zoomOut);

	const words = Math.floor(interp(f, PRESS + 10, RELEASE - 14, 0, SPEECH.length));
	const spoken = SPEECH.slice(0, words);
	const committed = spoken.slice(0, Math.max(0, spoken.length - 2)).join(' ');
	const volatile = spoken.slice(Math.max(0, spoken.length - 2)).join(' ');

	let phase: HudPhase = 'hidden';
	if (f >= PRESS && f < RELEASE) phase = 'recording';
	else if (f >= RELEASE && f < DONE) phase = 'refining';
	else if (f >= DONE && f < DONE + 40) phase = 'done';

	const injected = f >= DONE;
	const flash = 1 - prog(f, DONE, 30);

	return (
		<>
			<Bg />
			<Caption f={f} inAt={0} outAt={256} title="오른쪽 ⌥ Option을 누르고, 그냥 말하세요." sub="말하는 동안 노치에 실시간으로 보여요" />
			<Caption f={f} inAt={268} outAt={378} title="어, 음 같은 추임새는 덜어내고" sub="한영 표기는 내가 쓰는 그대로, 커서 위치에 바로" />
			<Camera {...cam} clip={zoomIn * (1 - zoomOut * 0.6)}>
				<MacScreen>
					<NotchHUD f={f} phase={phase} committed={committed} volatile={volatile} tray={phase === 'recording' && words > 0} />
					<Editor x={400} y={110} w={640} h={300} title="메모 — 배포 일정">
						<div style={{ color: '#6e6e73' }}>QA 끝나면 바로 올리기로 함.</div>
						<div>
							{injected && (
								<span style={{ background: `rgba(0,113,227,${0.16 * flash})`, borderRadius: 4 }}>목요일에 Supabase로 배포할게요.</span>
							)}
							<Caret f={f} />
						</div>
					</Editor>
				</MacScreen>
			</Camera>
			<Keycap pressed={f >= PRESS && f < RELEASE} opacity={life(f, 16, 266)} />
		</>
	);
};

function interp(f: number, a: number, b: number, from: number, to: number) {
	if (f <= a) return from;
	if (f >= b) return to;
	return from + ((f - a) / (b - a)) * (to - from);
}

// ---------------------------------------------------------------- 3. Learn
export const Learn: React.FC = () => {
	const f = useCurrentFrame();
	const SEL = 40;
	const TYPE1 = 70;
	const TYPE2 = 80;
	const LEARNED = 104;
	const zoom = prog(f, 0, 1);
	const camA = { s: 1.75, fx: 720, fy: 170 };
	const map = prog(f, 176, 26);

	const word = f < TYPE1 ? '팀호' : f < TYPE2 ? '티' : '티모';
	const selected = f >= SEL && f < TYPE1;
	const phase: HudPhase = f >= LEARNED && f < LEARNED + 70 ? 'learned' : 'hidden';

	return (
		<>
			<Bg />
			<Caption f={f} inAt={0} outAt={160} title="틀린 단어는, 한 번만 고쳐 주세요." sub="설정창도, 사전 등록도 필요 없어요" />
			<Caption f={f} inAt={188} outAt={318} title="고친 단어는 다음 문장부터 바로 맞아요" sub="내 목소리 쪽으로 당기고, 헷갈린 단어는 밀어내요" />
			<div style={{ opacity: 1 - map }}>
				<Camera {...camA} clip={zoom}>
					<MacScreen>
						<NotchHUD f={f} phase={phase} learned={['팀호', '티모']} tray={phase === 'learned'} />
						<Editor x={400} y={110} w={640} h={300} title="메모 — 배포 일정">
							<div style={{ color: '#6e6e73' }}>목요일에 Supabase로 배포할게요.</div>
							<div>
								내일{' '}
								<span style={{ background: selected ? 'rgba(0,113,227,0.28)' : 'transparent', borderRadius: 3 }}>{word}</span>
								{f >= TYPE1 && f < TYPE2 + 20 && <Caret f={0} />}랑 회의 잡아 줘.
							</div>
						</Editor>
					</MacScreen>
				</Camera>
			</div>
			<div style={{ opacity: map, transform: `translateY(${(1 - map) * 30}px)` }}>
				<VecMap f={f - 176} />
			</div>
		</>
	);
};

// Pronunciation map — same geometry/states as site/index.html #vec-studio.
const VM_STATES = [
	{ pos: [152, 92], neg: [286, 152], voice: [216, 132], negO: 1, posS: 1 },
	{ pos: [188, 118], neg: [344, 184], voice: [208, 128], negO: 0.75, posS: 1.08 },
	{ pos: [204, 124], neg: [368, 196], voice: [204, 124], negO: 0.24, posS: 1.22 },
];

const VecMap: React.FC<{ f: number }> = ({ f }) => {
	const t1 = prog(f, 40, 40);
	const t2 = 0; // only the 'after one fix' step here; idle refinement is the next scene
	const a = VM_STATES[0];
	const b = VM_STATES[1];
	const c = VM_STATES[2];
	const L = (k: 'pos' | 'neg' | 'voice', i: number) => mix(mix(a[k][i], b[k][i], t1), c[k][i], t2);
	const pos = [L('pos', 0), L('pos', 1)];
	const neg = [L('neg', 0), L('neg', 1)];
	const voice = [L('voice', 0), L('voice', 1)];
	const negO = mix(mix(a.negO, b.negO, t1), c.negO, t2);
	const posS = mix(mix(a.posS, b.posS, t1), c.posS, t2);
	const status = t2 > 0.5 ? '두 번째 말했을 때' : t1 > 0.5 ? '한 번 고친 직후' : '처음 말했을 때';
	return (
		<div
			style={{
				position: 'absolute',
				left: 360,
				top: 270,
				width: 1200,
				height: 740,
				background: '#fff',
				borderRadius: 28,
				boxShadow: '0 28px 60px -22px rgba(20,20,19,0.14), 0 0 0 1px rgba(20,20,19,0.06)',
				fontFamily: FONT,
			}}
		>
			<div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', padding: '30px 40px 0' }}>
				<span style={{ fontSize: 26, fontWeight: 700, color: C.ink }}>내 발음 지도</span>
				<span style={{ fontSize: 19, fontWeight: 600, color: C.green, background: 'rgba(21,128,61,0.1)', padding: '8px 18px', borderRadius: 30 }}>
					{status}
				</span>
			</div>
			<svg viewBox="0 0 460 270" width={1120} height={657} style={{ marginLeft: 40 }}>
				<g stroke="rgba(29,29,31,0.06)" strokeWidth="1">
					{[68, 135, 202].map((y) => <line key={y} x1="0" y1={y} x2="460" y2={y} />)}
					{[115, 230, 345].map((x) => <line key={x} x1={x} y1="0" x2={x} y2="270" />)}
				</g>
				<line x1={voice[0]} y1={voice[1]} x2={pos[0]} y2={pos[1]} stroke={C.green} strokeWidth="2" strokeDasharray="4 3" opacity="0.7" />
				<line x1={voice[0]} y1={voice[1]} x2={neg[0]} y2={neg[1]} stroke={C.red} strokeWidth="1.8" strokeDasharray="4 3" opacity={0.55 * negO} />
				<g fill="#9ca3af" fontSize="11">
					<circle cx="358" cy="74" r="5" fill="#d1d5db" />
					<text x="369" y="78">Kubernetes</text>
					<circle cx="96" cy="212" r="5" fill="#d1d5db" />
					<text x="107" y="216">Supabase</text>
					<circle cx="348" cy="222" r="5" fill="#d1d5db" />
					<text x="359" y="226">React Query</text>
				</g>
				<g transform={`translate(${neg[0]}, ${neg[1]})`} opacity={negO}>
					<circle r="14" fill="rgba(220,38,38,0.08)" />
					<circle r="5.5" fill={C.red} />
					<text x="12" y="4" fill="#b91c1c" fontSize="12" fontWeight="600">팀호</text>
				</g>
				<g transform={`translate(${pos[0]}, ${pos[1]}) scale(${posS})`}>
					<circle r="22" fill="rgba(21,128,61,0.09)" />
					<circle r="7" fill={C.green} />
					<text x="14" y="-8" fill={C.green} fontSize="13" fontWeight="700">티모</text>
				</g>
				<g transform={`translate(${voice[0]}, ${voice[1]})`}>
					<circle r="10" fill="rgba(0,113,227,0.14)" />
					<circle r="5" fill={C.blue} />
					<text x="12" y="16" fill="#0051a8" fontSize="13" fontWeight="600">내 목소리</text>
				</g>
			</svg>
		</div>
	);
};

// ---------------------------------------------------------------- 4. Dream
export const Dream: React.FC = () => {
	const f = useCurrentFrame();
	const MENU = { s: 3.4, fx: 1180, fy: 90 };
	const zoom = prog(f, 10, 34);
	const cam = lerpCam(WIDE, MENU, zoom);
	const dog = prog(f, 40, 70);
	const cards = prog(f, 112, 24);
	return (
		<>
			<Bg />
			<Caption f={f} inAt={0} outAt={112} title="Mac이 쉬는 동안, 조용히 배워요" sub="메뉴 막대의 강아지 아래 막대가 학습 진행률이에요" />
			<Caption f={f} inAt={124} outAt={290} title="빈 시간에 내 발음과 말투를 모델에 녹여요" sub="받아쓰기 키를 누르면 즉시 멈추고, 더 정확해질 때만 반영해요" />
			<div style={{ opacity: 1 - cards }}>
				<Camera {...cam} clip={zoom}>
					<MacScreen app="Finder" dogProgress={dog}>
						<div style={{ position: 'absolute', inset: 0, background: 'rgba(0,0,0,0.12)' }} />
					</MacScreen>
				</Camera>
			</div>
			<DreamCards f={f - 112} o={cards} />
		</>
	);
};

const DreamCards: React.FC<{ f: number; o: number }> = ({ f, o }) => {
	const s = [prog(f, 6, 20), prog(f, 40, 20), prog(f, 74, 20), prog(f, 110, 20)];
	const card = (i: number, bg: string, stroke: string, title: string, tc: string, body: React.ReactNode, sub: string) => (
		<div
			style={{
				width: 400,
				height: 430,
				borderRadius: 30,
				background: bg,
				border: `3px solid ${stroke}`,
				opacity: s[i],
				transform: `translateY(${(1 - s[i]) * 24}px)`,
				display: 'flex',
				flexDirection: 'column',
				alignItems: 'center',
				padding: '34px 20px',
				boxSizing: 'border-box',
			}}
		>
			<div style={{ fontSize: 29, fontWeight: 700, color: tc }}>{title}</div>
			<div style={{ flex: 1, display: 'grid', placeItems: 'center' }}>{body}</div>
			<div style={{ fontSize: 22, color: '#4b5563', textAlign: 'center', lineHeight: 1.45, whiteSpace: 'pre-line' }}>{sub}</div>
		</div>
	);
	const arrow = (c: string, i: number) => <div style={{ fontSize: 40, color: c, opacity: s[i], margin: '0 14px' }}>→</div>;
	return (
		<div style={{ position: 'absolute', left: 0, right: 0, top: 330, opacity: o, fontFamily: FONT }}>
			<div style={{ display: 'flex', justifyContent: 'center', alignItems: 'center' }}>
				{card(
					0,
					'#fff',
					'rgba(21,128,61,0.28)',
					'① 발음 묶기·정리',
					C.green,
					<svg viewBox="40 84 100 70" width={240} height={168}>
						<circle cx="72" cy="116" r="24" fill="rgba(21,128,61,0.08)" stroke={C.green} strokeWidth="1.2" strokeDasharray="3 2" />
						<circle cx="64" cy="111" r="4.5" fill={C.green} />
						<circle cx="80" cy="114" r="4.5" fill="#16a34a" />
						<circle cx="71" cy="126" r="4.5" fill="#22c55e" />
						<g opacity={prog(f, 20, 16)}>
							<circle cx="116" cy="134" r="4" fill={C.red} opacity="0.28" />
							<line x1="111" y1="129" x2="121" y2="139" stroke={C.red} strokeWidth="1.4" />
							<line x1="121" y1="129" x2="111" y2="139" stroke={C.red} strokeWidth="1.4" />
						</g>
					</svg>,
					'비슷한 발음은 묶고\n잡음은 덜어내요'
				)}
				{arrow(C.green, 1)}
				{card(
					1,
					'#fffbeb',
					'rgba(217,119,6,0.38)',
					'② 모델에 녹여내기',
					'#b45309',
					<div style={{ display: 'grid', gap: 16 }}>
						{['내 발음·억양 맞춤', '내 표기·말투 반영'].map((t) => (
							<div key={t} style={{ fontSize: 23, fontWeight: 600, color: '#92400e', background: '#fff', border: '2px solid rgba(217,119,6,0.35)', borderRadius: 16, padding: '14px 26px' }}>
								{t}
							</div>
						))}
					</div>,
					'원본 음성 없이 기기 안에서만'
				)}
				{arrow('#d97706', 2)}
				{card(
					2,
					'#f0fdf4',
					'rgba(21,128,61,0.35)',
					'③ 안전 확인 후 적용',
					C.green,
					<svg viewBox="356 92 48 48" width={120} height={120}>
						<circle cx="380" cy="116" r="22" fill="rgba(21,128,61,0.12)" />
						<path d="M 370 116 L 377 123 L 391 109" fill="none" stroke={C.green} strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round" pathLength={1} strokeDasharray={1} strokeDashoffset={1 - prog(f, 86, 18)} />
					</svg>,
					'더 정확해질 때만 반영\n못 미치면 자동 원복'
				)}
			</div>
			<div style={{ textAlign: 'center', marginTop: 40, opacity: s[3] }}>
				<span style={{ fontSize: 24, fontWeight: 600, color: '#0051a8', background: 'rgba(0,113,227,0.08)', border: '2px solid rgba(0,113,227,0.22)', borderRadius: 40, padding: '14px 32px' }}>
					빈 시간에 자동 · 충전 중만 · 직접 누를 때만 — 고를 수 있어요
				</span>
			</div>
		</div>
	);
};

// ---------------------------------------------------------------- 5. Studio (recreated from the real app, demo data)
const HISTORY = [
	{ app: '메모', t: '14:12', ms: '88ms', text: '목요일에 Supabase로 배포할게요.' },
	{ app: 'Slack', t: '14:09', ms: '91ms', text: '내일 티모랑 회의 잡아 줘. PR은 오늘 저녁에 올릴게요.' },
	{ app: 'VS Code', t: '14:02', ms: '84ms', text: 'useQuery 캐시 키에 userId를 넣어서 다시 불러오게 바꿔 주세요.' },
	{ app: 'Notion', t: '13:55', ms: '97ms', text: '이번 주 목표는 PyTorch 학습 스크립트 정리랑 벤치마크 다시 돌리기.' },
];

export const Studio: React.FC = () => {
	const f = useCurrentFrame();
	const win = prog(f, 6, 26);
	return (
		<>
			<Bg />
			<Caption f={f} inAt={0} outAt={200} title="기록도, 단어장도, 학습 상태도 한곳에서" sub="Idiolect Studio" />
			<div
				style={{
					position: 'absolute',
					left: 360,
					top: 250,
					width: 1200,
					height: 780,
					transform: `translateY(${(1 - win) * 40}px) scale(${mix(0.97, 1, win)})`,
					opacity: win,
					borderRadius: 16,
					overflow: 'hidden',
					background: C.dBg,
					boxShadow: '0 50px 100px -30px rgba(20,20,19,0.5), 0 0 0 1px rgba(0,0,0,0.5)',
					display: 'flex',
					fontFamily: FONT,
					color: C.dText,
				}}
			>
				<div style={{ width: 246, background: C.dSide, borderRight: `1px solid ${C.dLine}`, padding: '18px 14px', boxSizing: 'border-box', position: 'relative' }}>
					<div style={{ display: 'flex', gap: 8 }}>
						{['#ff5f57', '#febc2e', '#28c840'].map((c) => <span key={c} style={{ width: 12, height: 12, borderRadius: 6, background: c, opacity: 0.55 }} />)}
					</div>
					<div style={{ display: 'flex', alignItems: 'center', gap: 12, marginTop: 44, marginLeft: 12 }}>
						<AppIcon size={30} />
						<div>
							<div style={{ fontSize: 17, fontWeight: 700 }}>Idiolect</div>
							<div style={{ fontSize: 11, color: C.dText2 }}>1인용 로컬 음성 입력</div>
						</div>
					</div>
					<div style={{ fontSize: 11, color: C.dMuted, margin: '28px 12px 8px' }}>활동 · 개인화</div>
					{[
						['홈', true, ''],
						['단어장', false, 'NEW'],
						['문체 · 문장부호', false, ''],
						['목소리 학습', false, '2/3'],
					].map(([t, on, b]) => (
						<div key={t as string} style={{ display: 'flex', alignItems: 'center', padding: '10px 12px', borderRadius: 8, background: on ? 'rgba(243,240,232,0.09)' : 'transparent', fontSize: 14.5, fontWeight: on ? 600 : 500, marginBottom: 4 }}>
							<span style={{ flex: 1 }}>{t}</span>
							{b && (
								<span style={{ fontSize: 10.5, fontWeight: 700, color: b === 'NEW' ? '#0b0b0b' : C.dText2, background: b === 'NEW' ? '#6ee7b7' : 'rgba(243,240,232,0.08)', padding: '2px 8px', borderRadius: 10 }}>{b}</span>
							)}
						</div>
					))}
					<div style={{ fontSize: 11, color: C.dMuted, margin: '22px 12px 8px' }}>설정</div>
					{['입력 · 단축키', '음성 · 엔진', '일반 · 개인정보'].map((t) => (
						<div key={t} style={{ padding: '10px 12px', fontSize: 14.5, fontWeight: 500 }}>{t}</div>
					))}
					<div style={{ position: 'absolute', bottom: 20, left: 26, right: 26, display: 'flex', justifyContent: 'space-between', fontSize: 12, color: C.dMuted, fontFamily: MONO }}>
						<span>v0.6.7</span>
						<span>우측 ⌥ Option</span>
					</div>
				</div>
				<div style={{ flex: 1, padding: '40px 32px', boxSizing: 'border-box' }}>
					<div style={{ display: 'flex', alignItems: 'center', gap: 22, background: C.dCard, border: `1px solid ${C.dLine}`, borderRadius: 14, padding: 22 }}>
						<div style={{ borderRadius: 16, overflow: 'hidden' }}>
							<AppIcon size={86} />
						</div>
						<div>
							<div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
								<span style={{ fontSize: 21, fontWeight: 700 }}>Idiolect</span>
								<span style={{ fontSize: 11.5, fontWeight: 600, color: '#6ee7b7', background: 'rgba(52,211,153,0.14)', padding: '3px 10px', borderRadius: 10 }}>내 목소리 적용됨</span>
							</div>
							<div style={{ fontSize: 14, color: C.dText2, marginTop: 6 }}>내 말투와 어휘를 기억하고 있어요. 우측 ⌥ Option 키로 바로 말해보세요.</div>
							<div style={{ fontSize: 13, color: C.dText2, marginTop: 10, display: 'flex', gap: 18 }}>
								<span>어휘 <b style={{ color: C.dText }}>{Math.round(mix(0, 44, prog(f, 30, 40)))}</b></span>
								<span>발음 샘플 <b style={{ color: C.dText }}>{Math.round(mix(0, 25, prog(f, 30, 40)))}</b></span>
								<span style={{ color: '#6ee7b7' }}>발음 맵 {Math.round(mix(0, 52, prog(f, 30, 40)))}</span>
							</div>
						</div>
					</div>
					<div style={{ display: 'flex', alignItems: 'center', margin: '28px 0 14px', gap: 10 }}>
						<span style={{ fontSize: 17, fontWeight: 700 }}>최근 입력 기록</span>
						<span style={{ fontSize: 12, color: C.dText2, background: 'rgba(243,240,232,0.08)', padding: '2px 9px', borderRadius: 9 }}>{HISTORY.length}</span>
					</div>
					{HISTORY.map((h, i) => {
						const a = prog(f, 40 + i * 14, 20);
						return (
							<div key={i} style={{ opacity: a, transform: `translateY(${(1 - a) * 16}px)`, background: C.dCard, border: `1px solid ${C.dLine}`, borderRadius: 12, padding: '14px 18px', marginBottom: 12 }}>
								<div style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 12.5 }}>
									<span style={{ fontWeight: 700, background: 'rgba(243,240,232,0.08)', padding: '2px 9px', borderRadius: 6 }}>{h.app}</span>
									<span style={{ fontFamily: MONO, color: C.dText2 }}>{h.t}</span>
									<span style={{ fontFamily: MONO, color: C.dMuted }}>{h.ms}</span>
									<span style={{ flex: 1 }} />
									<span style={{ color: C.dText2 }}>복사</span>
									<span style={{ color: C.dText2 }}>수정 학습</span>
								</div>
								<div style={{ fontSize: 16, fontWeight: 600, marginTop: 9 }}>{h.text}</div>
							</div>
						);
					})}
				</div>
			</div>
		</>
	);
};

// ---------------------------------------------------------------- 6. Numbers
export const Numbers: React.FC = () => {
	const f = useCurrentFrame();
	const stats = [
		['0', '서버로 나가는 음성', '인식도 학습도 전부 Mac 안에서'],
		['~0.16초', '문장 인식 지연 (중앙값)', 'Apple Silicon Metal GPU'],
		['16MB', '앱 하나로 끝', 'Python도, 가상환경도 없이'],
	];
	const bars = [
		['Handy (Whisper v3 Turbo)', 0.4141, '#b8b3a7'],
		['Idiolect', 0.0909, C.green],
	] as const;
	return (
		<>
			<Bg />
			<Caption f={f} inAt={0} outAt={200} title="내 Mac 안에서, 빠르고 정확하게" />
			<div style={{ position: 'absolute', top: 260, left: 0, right: 0, display: 'flex', justifyContent: 'center', gap: 40, fontFamily: FONT }}>
				{stats.map(([n, l, s], i) => {
					const a = prog(f, 16 + i * 12, 22);
					return (
						<div key={n} style={{ width: 430, background: '#fff', borderRadius: 28, padding: '40px 36px', boxShadow: '0 20px 50px -24px rgba(20,20,19,0.2), 0 0 0 1px rgba(20,20,19,0.06)', opacity: a, transform: `translateY(${(1 - a) * 24}px)` }}>
							<div style={{ fontSize: 84, fontWeight: 800, letterSpacing: -3, color: C.ink }}>{n}</div>
							<div style={{ fontSize: 28, fontWeight: 700, color: C.ink, marginTop: 8 }}>{l}</div>
							<div style={{ fontSize: 21, color: C.ink2, marginTop: 10 }}>{s}</div>
						</div>
					);
				})}
			</div>
			<div style={{ position: 'absolute', top: 650, left: 260, right: 260, fontFamily: FONT, opacity: prog(f, 70, 20) }}>
				<div style={{ fontSize: 26, fontWeight: 700, color: C.ink, marginBottom: 24 }}>
					추임새 섞인 말 받아쓰기 오류율 <span style={{ fontWeight: 500, color: C.ink2 }}>· 낮을수록 좋음</span>
				</div>
				{bars.map(([name, v, col], i) => {
					const g = prog(f, 84 + i * 10, 40);
					return (
						<div key={name} style={{ display: 'flex', alignItems: 'center', marginBottom: 20 }}>
							<div style={{ width: 340, fontSize: 24, fontWeight: 600, color: C.ink }}>{name}</div>
							<div style={{ height: 46, width: (v / 0.45) * 1000 * g, background: col, borderRadius: 10 }} />
							<div style={{ marginLeft: 18, fontSize: 26, fontWeight: 700, fontFamily: MONO, color: C.ink, opacity: g }}>{(v * 100).toFixed(1)}%</div>
						</div>
					);
				})}
				<div style={{ fontSize: 17, color: C.ink3, marginTop: 6 }}>본인 육성 265문장 · clean MER · 오픈소스 벤치마크(bench/run.py)</div>
			</div>
		</>
	);
};

// ---------------------------------------------------------------- 7. Outro
export const Outro: React.FC = () => {
	const f = useCurrentFrame();
	const a = prog(f, 0, 24);
	return (
		<>
			<Bg />
			<div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center', fontFamily: FONT, opacity: a }}>
				<div style={{ textAlign: 'center' }}>
					<div style={{ display: 'inline-block', borderRadius: 40, boxShadow: '0 30px 60px -24px rgba(20,20,19,0.3)' }}>
						<AppIcon size={170} />
					</div>
					<div style={{ fontSize: 88, fontWeight: 800, letterSpacing: -2.5, color: C.ink, marginTop: 30 }}>Idiolect</div>
					<div style={{ fontSize: 30, color: C.ink2, marginTop: 10 }}>쓸수록 내 말귀를 알아듣는 Mac 음성 입력</div>
					<div style={{ marginTop: 44, display: 'inline-block', fontFamily: MONO, fontSize: 25, color: C.ivory, background: C.ink, padding: '18px 30px', borderRadius: 14, opacity: prog(f, 18, 18) }}>
						cree1116.github.io/idiolect
					</div>
					<div style={{ fontSize: 22, color: C.ink3, marginTop: 26, opacity: prog(f, 28, 18) }}>무료 · MIT 오픈소스 · Apple Silicon · macOS 15+</div>
				</div>
			</div>
		</>
	);
};
