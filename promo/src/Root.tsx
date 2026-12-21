import React from 'react';
import { AbsoluteFill, Composition, Series } from 'remotion';
import { Dictation, Dream, Intro, Learn, Numbers, Outro, Studio } from './Scenes';
import { FONT } from './ui';
import { FullBg } from './Stage';

// Content is laid out for 1920×1080 and shrunk into a safe area so fullscreen playback has breathing room.
const SAFE = 0.86;

const SCENES: [React.FC, number][] = [
	[Intro, 90],
	[Dictation, 390],
	[Learn, 330],
	[Dream, 300],
	[Studio, 210],
	[Numbers, 210],
	[Outro, 150],
];
const TOTAL = SCENES.reduce((n, [, d]) => n + d, 0);

const Promo: React.FC = () => (
	<AbsoluteFill style={{ fontFamily: FONT, background: '#F6F3EC' }}>
		<FullBg />
		<AbsoluteFill style={{ transform: `scale(${SAFE})`, transformOrigin: '50% 50%' }}>
		<Series>
			{SCENES.map(([S, d], i) => (
				<Series.Sequence key={i} durationInFrames={d}>
					<S />
				</Series.Sequence>
			))}
		</Series>
		</AbsoluteFill>
	</AbsoluteFill>
);

export const Root: React.FC = () => (
	<Composition id="Promo" component={Promo} durationInFrames={TOTAL} fps={30} width={1920} height={1080} />
);
