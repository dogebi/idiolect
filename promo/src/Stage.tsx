import React from 'react';
import { C } from './ui';

// Viewport where the Mac screen is shown. Screen element is 1476×936 (1440×900 display + 18px bezel).
export const VP = { x: 160, y: 250, w: 1600, h: 790 };

/**
 * Camera: maps display point (fx, fy) (1440×900 space) to the viewport point (vx, vy) at scale s.
 * Wide shot: s≈0.8, focus at display center.
 */
export const Camera: React.FC<{
	s: number;
	fx: number;
	fy: number;
	vx?: number;
	vy?: number;
	clip?: number; // 0 = no clip (wide), 1 = rounded clip on
	children: React.ReactNode;
}> = ({ s, fx, fy, vx = VP.w / 2, vy = VP.h / 2, clip = 1, children }) => {
	const tx = vx - (fx + 18) * s;
	const ty = vy - (fy + 18) * s;
	return (
		<div
			style={{
				position: 'absolute',
				left: VP.x,
				top: VP.y,
				width: VP.w,
				height: VP.h,
				overflow: clip > 0 ? 'hidden' : 'visible',
				borderRadius: 28 * clip,
				boxShadow: clip > 0 ? `0 40px 80px -40px rgba(20,20,19,${0.35 * clip})` : 'none',
			}}
		>
			<div style={{ position: 'absolute', left: 0, top: 0, transformOrigin: '0 0', transform: `translate(${tx}px, ${ty}px) scale(${s})` }}>
				{children}
			</div>
		</div>
	);
};

// Scenes call <Bg/>; the real background is drawn once, full-frame, by FullBg in Root (outside the safe-area scale).
export const Bg: React.FC = () => null;

export const FullBg: React.FC = () => (
	<div
		style={{
			position: 'absolute',
			inset: 0,
			background: `radial-gradient(90% 70% at 50% 0%, #ffffff 0%, ${C.ivory} 55%, ${C.ivory2} 100%)`,
		}}
	/>
);
