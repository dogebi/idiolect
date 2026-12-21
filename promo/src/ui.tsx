import React from 'react';
import { Easing, Img, interpolate, staticFile } from 'remotion';

// Colors follow Sources/IdiolectApp/UI/Theme/IdiolectTheme.swift and site/styles.css.
export const C = {
	ivory: '#F6F3EC',
	ivory2: '#EFECE3',
	ink: '#141413',
	ink2: '#6e6e73',
	ink3: '#86868b',
	green: '#15803d',
	red: '#dc2626',
	blue: '#0071e3',
	// Studio dark mode
	dBg: '#121211',
	dSide: '#171715',
	dCard: '#1C1C19',
	dElev: '#252521',
	dText: '#F3F0E8',
	dText2: '#AAA79F',
	dMuted: '#7B7871',
	dLine: 'rgba(243,240,232,0.13)',
	// Notch HUD
	hText: '#F4F4F6',
	hText2: '#A1A1AA',
	hMuted: '#71717A',
	hEmerald: '#34D399',
};

export const FONT =
	'-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", "Apple SD Gothic Neo", sans-serif';
export const MONO = 'ui-monospace, "SF Mono", Menlo, monospace';

const EASE = Easing.bezier(0.22, 1, 0.36, 1);

/** 0→1 between frame `start` and `start+dur`, eased. */
export const prog = (f: number, start: number, dur: number) =>
	interpolate(f, [start, start + dur], [0, 1], { extrapolateLeft: 'clamp', extrapolateRight: 'clamp', easing: EASE });

export const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** fade in at `inAt`, fade out at `outAt` (both over 12 frames). */
export const life = (f: number, inAt: number, outAt: number) => prog(f, inAt, 12) * (1 - prog(f, outAt, 12));

export const Caption: React.FC<{ f: number; inAt: number; outAt: number; title: string; sub?: string; top?: number }> = ({
	f,
	inAt,
	outAt,
	title,
	sub,
	top = 70,
}) => {
	const o = life(f, inAt, outAt);
	const y = (1 - prog(f, inAt, 18)) * 18;
	return (
		<div style={{ position: 'absolute', top, left: 0, right: 0, textAlign: 'center', opacity: o, transform: `translateY(${y}px)` }}>
			<div style={{ fontSize: 58, fontWeight: 700, letterSpacing: -1.5, color: C.ink }}>{title}</div>
			{sub && <div style={{ fontSize: 27, color: C.ink2, marginTop: 14 }}>{sub}</div>}
		</div>
	);
};

export const AppIcon: React.FC<{ size: number }> = ({ size }) => (
	<Img src={staticFile('AppIcon.svg')} style={{ width: size, height: size }} />
);

/** Menu-bar puppy glyph with optional progress bar (IdiolectTheme.menuBarDogIcon), drawn from the app icon geometry. */
export const MenuDog: React.FC<{ progress?: number; color?: string; size?: number }> = ({ progress, color = '#fff', size = 21 }) => {
	const dog = progress !== undefined ? 16.5 : 21;
	return (
		<svg viewBox="0 0 21 21" width={size} height={size}>
			<g transform={`translate(${(21 - dog) / 2}, ${progress !== undefined ? 0 : 1.5}) scale(${dog / 600}) translate(-212,-280)`}>
				<path d="M372 368 C274 392 230 472 236 556 C242 626 292 660 344 650 L376 590 Z" fill={color} stroke={color} strokeWidth="38" strokeLinejoin="round" />
				<path d="M652 368 C750 392 794 472 788 556 C782 626 732 660 680 650 L648 590 Z" fill={color} stroke={color} strokeWidth="38" strokeLinejoin="round" />
				<rect x="336" y="296" width="352" height="434" rx="176" ry="196" fill={color} />
				<rect x="412" y="468" width="40" height="78" rx="20" fill="#3b352c" />
				<rect x="572" y="468" width="40" height="78" rx="20" fill="#3b352c" />
				<ellipse cx="512" cy="600" rx="44" ry="30" fill="#3b352c" />
			</g>
			{progress !== undefined && (
				<>
					<rect x="1.5" y="17.8" width="18" height="2.5" rx="1.25" fill={color} opacity={0.3} />
					<rect x="1.5" y="17.8" width={18 * progress} height="2.5" rx="1.25" fill={color} />
				</>
			)}
		</svg>
	);
};

export type HudPhase = 'hidden' | 'recording' | 'refining' | 'done' | 'learned';

/**
 * Notch HUD, sized like FloatingHUDPanel.swift NotchHUDView (hardware notch, notchWidth 200, height 34):
 * compact = notch+132, expanded tray = max(notch+230, 420), tray adds 34pt.
 */
export const NotchHUD: React.FC<{
	f: number;
	phase: HudPhase;
	committed?: string;
	volatile?: string;
	learned?: [string, string];
	tray: boolean;
}> = ({ f, phase, committed = '', volatile = '', learned, tray }) => {
	const notchW = 200;
	const notchH = 34;
	const expanded = phase !== 'hidden';
	const w = !expanded ? notchW : tray ? Math.max(notchW + 230, 420) : notchW + 132;
	const h = expanded && tray ? notchH + 34 : notchH;
	const r = tray ? 18 : 14;
	const wing = expanded ? 1 : 0;
	return (
		<div
			style={{
				position: 'absolute',
				top: 0,
				left: '50%',
				width: w,
				height: h,
				marginLeft: -w / 2,
				background: '#000',
				borderBottomLeftRadius: r,
				borderBottomRightRadius: r,
				boxShadow: 'inset 0 -0.6px 0 rgba(255,255,255,0.08)',
				transition: 'none',
				overflow: 'hidden',
				fontFamily: FONT,
				zIndex: 50,
			}}
		>
			<div style={{ display: 'flex', height: notchH, alignItems: 'center', opacity: wing }}>
				<div style={{ flex: 1, paddingLeft: 18, display: 'flex', alignItems: 'center', gap: 5 }}>
					{phase === 'recording' && <Wave f={f} />}
					{phase === 'refining' && (
						<>
							<Spinner f={f} />
							<span style={{ fontSize: 10.5, fontWeight: 500, color: C.hText2 }}>정제</span>
						</>
					)}
					{phase === 'done' && (
						<>
							<Check />
							<span style={{ fontSize: 10.5, fontWeight: 600, color: C.hText }}>완료</span>
						</>
					)}
					{phase === 'learned' && (
						<>
							<Check />
							<span style={{ fontSize: 10.5, fontWeight: 600, color: C.hText }}>학습됨</span>
						</>
					)}
				</div>
				<div style={{ width: notchW }} />
				<div style={{ flex: 1, paddingRight: 18, display: 'flex', justifyContent: 'flex-end' }}>
					{phase === 'recording' && (
						<div
							style={{
								width: 18,
								height: 18,
								borderRadius: 9,
								background: 'rgba(255,255,255,0.08)',
								color: C.hMuted,
								fontSize: 9,
								fontWeight: 700,
								display: 'grid',
								placeItems: 'center',
							}}
						>
							✕
						</div>
					)}
					{phase === 'learned' && (
						<span
							style={{
								fontSize: 10,
								fontWeight: 500,
								color: C.hText2,
								padding: '3px 7px',
								borderRadius: 10,
								background: 'rgba(255,255,255,0.1)',
							}}
						>
							되돌리기
						</span>
					)}
				</div>
			</div>
			{expanded && tray && (
				<div
					style={{
						height: 34,
						padding: '0 20px 10px',
						display: 'flex',
						alignItems: 'center',
						justifyContent: 'center',
						whiteSpace: 'nowrap',
						overflow: 'hidden',
					}}
				>
					{phase === 'learned' && learned ? (
						<span style={{ fontFamily: MONO, fontSize: 12, fontWeight: 500, color: C.hText }}>
							{learned[0]} → {learned[1]}
						</span>
					) : (
						<span style={{ fontSize: 12.5, direction: 'rtl', overflow: 'hidden', textOverflow: 'ellipsis' }}>
							<bdi>
								<span style={{ fontWeight: 500, color: C.hText }}>{committed}</span>
								<span style={{ color: C.hText2 }}>{committed && volatile ? ' ' : ''}{volatile}</span>
							</bdi>
						</span>
					)}
				</div>
			)}
		</div>
	);
};

// NotchWaveformBars: 2.2pt capsules, height max(4, level*16)
const Wave: React.FC<{ f: number }> = ({ f }) => (
	<div style={{ display: 'flex', alignItems: 'center', gap: 2.4, height: 18 }}>
		{Array.from({ length: 7 }, (_, i) => {
			const lv = 0.25 + 0.75 * Math.abs(Math.sin(f * 0.37 + i * 1.3) * Math.sin(f * 0.11 + i * 0.7));
			return <div key={i} style={{ width: 2.2, height: Math.max(4, lv * 16), borderRadius: 2, background: C.hText }} />;
		})}
	</div>
);

const Spinner: React.FC<{ f: number }> = ({ f }) => (
	<svg width={11} height={11} viewBox="0 0 20 20" style={{ transform: `rotate(${f * 24}deg)` }}>
		<circle cx="10" cy="10" r="7.5" stroke={C.hText} strokeOpacity={0.25} strokeWidth="2.6" fill="none" />
		<path d="M10 2.5 A7.5 7.5 0 0 1 17.5 10" stroke={C.hText} strokeWidth="2.6" fill="none" strokeLinecap="round" />
	</svg>
);

const Check: React.FC = () => (
	<svg width={12.5} height={12.5} viewBox="0 0 20 20">
		<circle cx="10" cy="10" r="10" fill={C.hEmerald} />
		<path d="M5.5 10.3 L8.6 13.3 L14.6 7" stroke="#000" strokeWidth="2.2" fill="none" strokeLinecap="round" strokeLinejoin="round" />
	</svg>
);

/** MacBook-ish display at 1440×900 points, with menu bar. Children render inside the desktop. */
export const MacScreen: React.FC<{ children: React.ReactNode; dogProgress?: number; app?: string }> = ({
	children,
	dogProgress,
	app = '메모',
}) => (
	<div
		style={{
			width: 1440 + 36,
			height: 900 + 36,
			padding: 18,
			background: '#0b0b0b',
			borderRadius: 34,
			boxShadow: '0 60px 120px -40px rgba(20,20,19,0.45), 0 0 0 2px #2a2a2a',
		}}
	>
		<div
			style={{
				position: 'relative',
				width: 1440,
				height: 900,
				borderRadius: 14,
				overflow: 'hidden',
				background: 'radial-gradient(120% 90% at 30% 20%, #d9cdb6 0%, #b9a98d 38%, #6e6152 100%)',
				fontFamily: FONT,
			}}
		>
			{/* menu bar */}
			<div
				style={{
					position: 'absolute',
					top: 0,
					left: 0,
					right: 0,
					height: 34,
					background: 'rgba(30,28,24,0.28)',
					backdropFilter: 'blur(20px)',
					display: 'flex',
					alignItems: 'center',
					padding: '0 16px',
					color: '#fff',
					fontSize: 13.5,
					zIndex: 40,
				}}
			>
				<span style={{ fontSize: 16, marginRight: 20 }}></span>
				<span style={{ fontWeight: 700, marginRight: 18 }}>{app}</span>
				<span style={{ marginRight: 18, opacity: 0.92 }}>파일</span>
				<span style={{ marginRight: 18, opacity: 0.92 }}>편집</span>
				<span style={{ opacity: 0.92 }}>보기</span>
				<div style={{ flex: 1 }} />
				<div style={{ display: 'flex', alignItems: 'center', gap: 16 }}>
					<MenuDog progress={dogProgress} />
					<span>12월 20일 (일) 오후 2:14</span>
				</div>
			</div>
			{children}
		</div>
	</div>
);

/** Light Notes-style editor window. */
export const Editor: React.FC<{
	x: number;
	y: number;
	w: number;
	h: number;
	title: string;
	children: React.ReactNode;
}> = ({ x, y, w, h, title, children }) => (
	<div
		style={{
			position: 'absolute',
			left: x,
			top: y,
			width: w,
			height: h,
			background: '#FDFCF9',
			borderRadius: 12,
			boxShadow: '0 30px 60px -20px rgba(0,0,0,0.45), 0 0 0 0.5px rgba(0,0,0,0.25)',
			overflow: 'hidden',
		}}
	>
		<div style={{ height: 44, display: 'flex', alignItems: 'center', padding: '0 16px', borderBottom: '1px solid rgba(0,0,0,0.07)' }}>
			{['#ff5f57', '#febc2e', '#28c840'].map((c) => (
				<span key={c} style={{ width: 12, height: 12, borderRadius: 6, background: c, marginRight: 8 }} />
			))}
			<span style={{ marginLeft: 14, fontSize: 13.5, fontWeight: 600, color: '#3a3a3c' }}>{title}</span>
		</div>
		<div style={{ padding: '24px 30px', fontSize: 19, lineHeight: 1.65, color: '#1d1d1f' }}>{children}</div>
	</div>
);

export const Caret: React.FC<{ f: number }> = ({ f }) => (
	<span
		style={{
			display: 'inline-block',
			width: 2,
			height: 22,
			marginLeft: 1,
			verticalAlign: -4,
			background: C.blue,
			opacity: Math.floor(f / 15) % 2 === 0 ? 1 : 0,
		}}
	/>
);

/** Big keycap overlay: right Option. */
export const Keycap: React.FC<{ pressed: boolean; opacity: number }> = ({ pressed, opacity }) => (
	<div style={{ position: 'absolute', right: 120, bottom: 90, opacity, textAlign: 'center' }}>
		<div
			style={{
				width: 150,
				height: 120,
				borderRadius: 22,
				background: pressed ? '#e6e2d8' : '#fff',
				boxShadow: pressed
					? '0 2px 0 #cfc9bc, 0 6px 14px -6px rgba(0,0,0,0.25)'
					: '0 8px 0 #d6d0c3, 0 22px 34px -12px rgba(0,0,0,0.3)',
				transform: `translateY(${pressed ? 6 : 0}px)`,
				display: 'flex',
				flexDirection: 'column',
				alignItems: 'flex-end',
				justifyContent: 'space-between',
				padding: '14px 18px',
				boxSizing: 'border-box',
				fontFamily: FONT,
				color: C.ink,
			}}
		>
			<span style={{ fontSize: 34 }}>⌥</span>
			<span style={{ fontSize: 18, fontWeight: 600 }}>option</span>
		</div>
		<div style={{ marginTop: 18, fontSize: 20, fontWeight: 600, color: C.ink2 }}>
			{pressed ? '누르고 말하는 중…' : '오른쪽 ⌥ Option'}
		</div>
	</div>
);

/** Mascot from site/index.html #dog-btn; `smile` 0..1 perks the ears and swaps to happy eyes (site .smiling). */
export const Dog: React.FC<{ size: number; smile: number }> = ({ size, smile }) => (
	<svg viewBox="0 0 1024 1024" width={size} height={size} style={{ display: 'block' }}>
		<rect width="1024" height="1024" rx="224" fill={C.ivory} />
		<g stroke={C.ink} strokeWidth="38" strokeLinecap="round" strokeLinejoin="round">
			<path
				d="M372 368 C274 392 230 472 236 556 C242 626 292 660 344 650 L376 590 Z"
				fill={C.ink}
				transform={`rotate(${-14 * smile} 512 368) translate(0 ${-18 * smile})`}
			/>
			<path
				d="M652 368 C750 392 794 472 788 556 C782 626 732 660 680 650 L648 590 Z"
				fill={C.ink}
				transform={`rotate(${14 * smile} 512 368) translate(0 ${-18 * smile})`}
			/>
			<rect x="336" y="296" width="352" height="434" rx="176" ry="196" fill={C.ivory} />
		</g>
		<g opacity={1 - smile}>
			<rect x="412" y="468" width="40" height="78" rx="20" fill={C.ink} />
			<rect x="572" y="468" width="40" height="78" rx="20" fill={C.ink} />
		</g>
		<g opacity={smile} fill="none" stroke={C.ink} strokeWidth="30" strokeLinecap="round" strokeLinejoin="round">
			<path d="M402 518 Q432 478 462 518" />
			<path d="M562 518 Q592 478 622 518" />
		</g>
		<ellipse cx="512" cy="601" rx="38" ry="25" fill={C.ink} />
		<line x1="512" y1="622" x2="512" y2="662" stroke={C.ink} strokeWidth="24" strokeLinecap="round" />
	</svg>
);
