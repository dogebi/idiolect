use crate::json::{obj, JsonValue};

#[derive(Debug, Clone)]
pub struct CadenceStats {
    pub ewma_speech_ratio: f32,
    pub median_pause_ms: f32,
    pub comma_pause_threshold_ms: f32,
    pub stitch_grace_ms: f32,
    pub sample_count: i64,
}

impl CadenceStats {
    pub fn to_json(&self) -> JsonValue {
        obj(vec![
            ("ewma_speech_ratio", JsonValue::Number(self.ewma_speech_ratio as f64)),
            ("median_pause_ms", JsonValue::Number(self.median_pause_ms as f64)),
            (
                "comma_pause_threshold_ms",
                JsonValue::Number(self.comma_pause_threshold_ms as f64),
            ),
            ("stitch_grace_ms", JsonValue::Number(self.stitch_grace_ms as f64)),
            ("sample_count", JsonValue::Number(self.sample_count as f64)),
        ])
    }

    pub fn from_json(v: &JsonValue) -> Option<Self> {
        Some(Self {
            ewma_speech_ratio: v.get("ewma_speech_ratio")?.as_f64()? as f32,
            median_pause_ms: v.get("median_pause_ms")?.as_f64()? as f32,
            comma_pause_threshold_ms: v.get("comma_pause_threshold_ms")?.as_f64()? as f32,
            stitch_grace_ms: v.get("stitch_grace_ms")?.as_f64()? as f32,
            sample_count: v.get("sample_count")?.as_i64()?,
        })
    }
}

impl Default for CadenceStats {
    fn default() -> Self {
        Self {
            ewma_speech_ratio: 0.65,
            median_pause_ms: 420.0,
            comma_pause_threshold_ms: 520.0,
            stitch_grace_ms: 1400.0,
            sample_count: 0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PcmAnalysisSummary {
    pub input_samples: usize,
    pub output_samples: usize,
    pub duration_ms: u64,
    pub speech_ms: u64,
    pub pause_segments: Vec<u64>,
    pub compacted_silences: usize,
    pub cadence: CadenceStats,
}

impl PcmAnalysisSummary {
    pub fn to_json(&self) -> JsonValue {
        obj(vec![
            ("input_samples", JsonValue::Number(self.input_samples as f64)),
            ("output_samples", JsonValue::Number(self.output_samples as f64)),
            ("duration_ms", JsonValue::Number(self.duration_ms as f64)),
            ("speech_ms", JsonValue::Number(self.speech_ms as f64)),
            (
                "pause_segments",
                JsonValue::Array(
                    self.pause_segments
                        .iter()
                        .map(|&p| JsonValue::Number(p as f64))
                        .collect(),
                ),
            ),
            (
                "compacted_silences",
                JsonValue::Number(self.compacted_silences as f64),
            ),
            ("cadence", self.cadence.to_json()),
        ])
    }
}

pub fn analyze_and_compact_pcm(
    samples: &[f32],
    sample_rate: u32,
    cadence: &mut CadenceStats,
    update_cadence: bool,
) -> (Vec<f32>, PcmAnalysisSummary) {
    let sr = sample_rate.max(8000) as usize;
    let frame_len = (sr * 20) / 1000; // 20ms frames
    if samples.is_empty() || frame_len == 0 {
        return (
            Vec::new(),
            PcmAnalysisSummary {
                input_samples: 0,
                output_samples: 0,
                duration_ms: 0,
                speech_ms: 0,
                pause_segments: Vec::new(),
                compacted_silences: 0,
                cadence: cadence.clone(),
            },
        );
    }

    let mut frame_rms = Vec::with_capacity((samples.len() + frame_len - 1) / frame_len);
    for chunk in samples.chunks(frame_len) {
        let sum_sq: f32 = chunk.iter().map(|&x| x * x).sum();
        let rms = (sum_sq / chunk.len() as f32).sqrt();
        frame_rms.push(rms);
    }

    let mut sorted_rms = frame_rms.clone();
    sorted_rms.sort_by(|a, b| a.total_cmp(b));
    let p15 = sorted_rms[(sorted_rms.len() * 15) / 100];
    // Cap upper threshold at 0.018 so continuous short utterances never misclassify soft onset syllables as silence.
    let threshold = (p15 * 2.2).clamp(0.006, 0.018);

    // 120ms hangover (6 frames of 20ms)
    let hangover_frames = 6usize;
    let mut active = vec![false; frame_rms.len()];
    let mut hangover = 0usize;
    for (idx, &rms) in frame_rms.iter().enumerate() {
        if rms >= threshold {
            active[idx] = true;
            hangover = hangover_frames;
        } else if hangover > 0 {
            active[idx] = true;
            hangover -= 1;
        }
    }

    // Also include 3 frames (60ms) pre-speech onset pad so plosives aren't clipped.
    for idx in 0..active.len() {
        if active[idx] {
            let start = idx.saturating_sub(3);
            for j in start..idx {
                active[j] = true;
            }
        }
    }

    let min_long_silence_frames = 18usize; // 360ms
    let keep_silence_frames = 9usize; // 180ms natural breath padding

    let mut compacted = Vec::with_capacity(samples.len());
    let mut pause_segments = Vec::new();
    let mut compacted_silences = 0usize;
    let mut speech_frames = 0usize;

    let mut i = 0usize;
    while i < active.len() {
        if active[i] {
            speech_frames += 1;
            let start = i * frame_len;
            let end = ((i + 1) * frame_len).min(samples.len());
            compacted.extend_from_slice(&samples[start..end]);
            i += 1;
        } else {
            let run_start = i;
            while i < active.len() && !active[i] {
                i += 1;
            }
            let run_len = i - run_start;
            let run_ms = (run_len * 20) as u64;

            let is_leading = run_start == 0;
            let is_trailing = i == active.len();

            if !is_leading && !is_trailing && run_ms >= 180 {
                pause_segments.push(run_ms);
            }

            let frames_to_keep = if is_leading || is_trailing {
                run_len.min(4) // max 80ms edge silence
            } else if run_len > min_long_silence_frames {
                compacted_silences += 1;
                keep_silence_frames
            } else {
                run_len
            };

            if frames_to_keep > 0 {
                // For leading silence, keep the frames immediately BEFORE speech onset (`i - frames_to_keep .. i`),
                // never the distant start of the buffer, so soft plosive onsets aren't separated from speech.
                let (start_frame, end_frame) = if is_leading {
                    (i.saturating_sub(frames_to_keep), i)
                } else {
                    (run_start, run_start + frames_to_keep)
                };
                let start = start_frame * frame_len;
                let end = (end_frame * frame_len).min(samples.len());
                compacted.extend_from_slice(&samples[start..end]);
            }
        }
    }

    let duration_ms = ((samples.len() as u64) * 1000) / (sr as u64);
    let speech_ms = (speech_frames * 20) as u64;

    if update_cadence && speech_ms >= 300 {
        let alpha = 0.20_f32;
        let speech_ratio = (speech_ms as f32 / duration_ms.max(1) as f32).clamp(0.1, 1.0);
        cadence.ewma_speech_ratio = (1.0 - alpha) * cadence.ewma_speech_ratio + alpha * speech_ratio;

        if !pause_segments.is_empty() {
            let mut sorted_pauses = pause_segments.clone();
            sorted_pauses.sort_unstable();
            let med = sorted_pauses[sorted_pauses.len() / 2] as f32;
            cadence.median_pause_ms = (1.0 - alpha) * cadence.median_pause_ms + alpha * med;
            cadence.comma_pause_threshold_ms = (cadence.median_pause_ms * 1.25).clamp(360.0, 950.0);
            cadence.stitch_grace_ms = (cadence.median_pause_ms * 3.1).clamp(1100.0, 2600.0);
        }
        cadence.sample_count += 1;
    }

    let summary = PcmAnalysisSummary {
        input_samples: samples.len(),
        output_samples: compacted.len(),
        duration_ms,
        speech_ms,
        pause_segments,
        compacted_silences,
        cadence: cadence.clone(),
    };

    (compacted, summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compacts_long_internal_breath_pauses_and_adapts_cadence() {
        let sr = 16000;
        let mut pcm = Vec::new();
        // 400ms speech
        pcm.extend((0..(sr * 4 / 10)).map(|i| ((i as f32) * 0.1).sin() * 0.2));
        // 1200ms silence pause
        pcm.extend(std::iter::repeat(0.0_f32).take(sr * 12 / 10));
        // 400ms speech
        pcm.extend((0..(sr * 4 / 10)).map(|i| ((i as f32) * 0.1).sin() * 0.2));

        let mut cadence = CadenceStats::default();
        let (out, summary) = analyze_and_compact_pcm(&pcm, sr as u32, &mut cadence, true);

        assert!(out.len() < pcm.len() * 65 / 100);
        assert_eq!(summary.compacted_silences, 1);
        assert_eq!(summary.pause_segments.len(), 1);
        assert_eq!(cadence.sample_count, 1);
    }
}
