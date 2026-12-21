//! Zero-dependency real-time 16kHz adaptive background noise suppressor with automatic bypass.
//!
//! Design goals:
//! - **Quiet room = untouched original audio**: Tracks the broadband stationary noise floor via
//!   minimum-statistics / slow downward tracking. When the noise floor is below `-47 dBFS`
//!   (`rms < 0.0045`), the wet mix smoothly stays at `0.0` so clean studio/home speech passes
//!   through without spectral coloration.
//! - **Noisy room (AC, fan, cafe, traffic) = automatic suppression**: When sustained background
//!   noise exceeds `-47 dBFS`, smoothly ramps in an 80Hz high-pass filter + decision-directed
//!   Wiener spectral gain (with a conservative `-18 dB` floor to prevent metallic musical noise).

use std::f32::consts::PI;

const FFT_SIZE: usize = 512;
const HOP_SIZE: usize = 256; // 16ms at 16kHz
const NUM_BINS: usize = FFT_SIZE / 2 + 1;
const SAMPLE_RATE: f32 = 16_000.0;

/// Threshold above which background noise is considered audible enough to engage suppression.
/// 0.0045 linear RMS ≈ -47 dBFS.
const NOISE_ENGAGE_RMS: f32 = 0.0045;
/// Noise level at which suppression reaches full strength (wet = 1.0).
/// 0.014 linear RMS ≈ -37 dBFS.
const NOISE_FULL_RMS: f32 = 0.014;
/// Minimum spectral gain floor (-18 dB) prevents harsh robotic/musical-noise artifacts.
const MIN_SPECTRAL_GAIN: f32 = 0.125;

#[derive(Clone, Copy, Default)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    #[inline]
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    fn norm_sq(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
}

fn fft_in_place(buf: &mut [Complex], inverse: bool) {
    let n = buf.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let ang = sign * 2.0 * PI / (len as f32);
        let wlen = Complex::new(ang.cos(), ang.sin());
        let mut i = 0;
        while i < n {
            let mut w = Complex::new(1.0, 0.0);
            for k in 0..half {
                let u = buf[i + k];
                let v_raw = buf[i + k + half];
                let v = Complex::new(
                    v_raw.re * w.re - v_raw.im * w.im,
                    v_raw.re * w.im + v_raw.im * w.re,
                );
                buf[i + k] = Complex::new(u.re + v.re, u.im + v.im);
                buf[i + k + half] = Complex::new(u.re - v.re, u.im - v.im);
                let next_re = w.re * wlen.re - w.im * wlen.im;
                let next_im = w.re * wlen.im + w.im * wlen.re;
                w = Complex::new(next_re, next_im);
            }
            i += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f32);
        for c in buf.iter_mut() {
            c.re *= inv_n;
            c.im *= inv_n;
        }
    }
}

pub struct AutoNoiseSuppressor {
    window: [f32; FFT_SIZE],
    /// 80Hz 1st-order high-pass filter state (applied on wet path only)
    hp_prev_x: f32,
    hp_prev_y: f32,
    hp_alpha: f32,

    /// Input FIFO & overlap-add output buffer
    in_buf: Vec<f32>,
    prev_in_hop: [f32; HOP_SIZE],
    prev_dry_hop: [f32; HOP_SIZE],
    ola_tail: [f32; HOP_SIZE],

    /// Per-bin stationary noise power spectrum estimate
    noise_psd: [f32; NUM_BINS],
    prev_gain: [f32; NUM_BINS],
    prev_clean_psd: [f32; NUM_BINS],

    /// Smoothed broadband noise floor RMS & wet/dry crossfade
    noise_floor_rms: f32,
    wet_mix: f32,
    frame_count: u64,
    prev_hop_rms: f32,
    steady_frames: u32,
    noise_initialized: bool,
}

impl Default for AutoNoiseSuppressor {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoNoiseSuppressor {
    pub fn new() -> Self {
        let mut window = [0.0f32; FFT_SIZE];
        // Periodic Hann window (perfect COLA reconstruction at 50% overlap)
        for (i, w) in window.iter_mut().enumerate() {
            *w = 0.5 * (1.0 - (2.0 * PI * (i as f32) / (FFT_SIZE as f32)).cos());
        }
        let rc = 1.0 / (2.0 * PI * 80.0);
        let dt = 1.0 / SAMPLE_RATE;
        let hp_alpha = rc / (rc + dt);

        Self {
            window,
            hp_prev_x: 0.0,
            hp_prev_y: 0.0,
            hp_alpha,
            in_buf: Vec::with_capacity(FFT_SIZE * 2),
            prev_in_hop: [0.0; HOP_SIZE],
            prev_dry_hop: [0.0; HOP_SIZE],
            ola_tail: [0.0; HOP_SIZE],
            noise_psd: [0.0; NUM_BINS],
            prev_gain: [1.0; NUM_BINS],
            prev_clean_psd: [0.0; NUM_BINS],
            noise_floor_rms: 0.0,
            wet_mix: 0.0,
            frame_count: 0,
            prev_hop_rms: 0.0,
            steady_frames: 0,
            noise_initialized: false,
        }
    }

    pub fn reset(&mut self) {
        self.hp_prev_x = 0.0;
        self.hp_prev_y = 0.0;
        self.in_buf.clear();
        self.prev_in_hop.fill(0.0);
        self.prev_dry_hop.fill(0.0);
        self.ola_tail.fill(0.0);
        self.noise_psd.fill(0.0);
        self.prev_gain.fill(1.0);
        self.prev_clean_psd.fill(0.0);
        self.noise_floor_rms = 0.0;
        self.wet_mix = 0.0;
        self.frame_count = 0;
        self.prev_hop_rms = 0.0;
        self.steady_frames = 0;
        self.noise_initialized = false;
    }

    /// Returns whether background noise suppression is currently engaged (`wet_mix > 0.05`).
    pub fn is_engaged(&self) -> bool {
        self.wet_mix > 0.05
    }

    /// Processes an arbitrary chunk of 16kHz mono float32 PCM and returns cleaned samples.
    pub fn process(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        self.in_buf.extend_from_slice(input);

        let mut out = Vec::with_capacity(self.in_buf.len());
        while self.in_buf.len() >= HOP_SIZE {
            let mut dry_hop = [0.0f32; HOP_SIZE];
            dry_hop.copy_from_slice(&self.in_buf[..HOP_SIZE]);
            self.in_buf.drain(..HOP_SIZE);

            let cleaned_hop = self.process_hop(&dry_hop);
            out.extend_from_slice(&cleaned_hop);
        }
        out
    }

    fn process_hop(&mut self, dry_hop: &[f32; HOP_SIZE]) -> [f32; HOP_SIZE] {
        // 1. Compute broadband RMS of this 16ms hop & apply 80Hz high-pass on wet input
        let mut hp_hop = [0.0f32; HOP_SIZE];
        let mut hop_energy = 0.0f32;
        for i in 0..HOP_SIZE {
            let x = dry_hop[i];
            hop_energy += x * x;
            let y = self.hp_alpha * (self.hp_prev_y + x - self.hp_prev_x);
            self.hp_prev_x = x;
            self.hp_prev_y = y;
            hp_hop[i] = y;
        }
        let hop_rms = (hop_energy / (HOP_SIZE as f32)).sqrt();

        // 2. Assemble 512-sample windowed frame [prev_in_hop | hp_hop]
        let mut spec = [Complex::default(); FFT_SIZE];
        for i in 0..HOP_SIZE {
            spec[i] = Complex::new(self.prev_in_hop[i] * self.window[i], 0.0);
            spec[i + HOP_SIZE] = Complex::new(hp_hop[i] * self.window[i + HOP_SIZE], 0.0);
        }
        self.prev_in_hop = hp_hop;
        fft_in_place(&mut spec, false);

        // 3. Update noise floor tracker without ever mistaking immediate Push-to-Talk speech onset for noise.
        //    Stationary room noise stays energy-steady across consecutive frames (< 0.08 RMS, <= 35% frame-to-frame delta);
        //    immediate voice onset fluctuates rapidly and never bootstraps the noise floor.
        self.frame_count += 1;
        let max_adj = hop_rms.max(self.prev_hop_rms).max(1e-6);
        let rel_delta = (hop_rms - self.prev_hop_rms).abs() / max_adj;
        if hop_rms < 0.08 && (self.frame_count == 1 || rel_delta <= 0.35) {
            self.steady_frames = self.steady_frames.saturating_add(1);
        } else {
            self.steady_frames = 0;
        }
        self.prev_hop_rms = hop_rms;

        if !self.noise_initialized {
            if self.steady_frames >= 5 {
                self.noise_initialized = true;
                self.noise_floor_rms = hop_rms;
                for k in 0..NUM_BINS {
                    self.noise_psd[k] = spec[k].norm_sq();
                }
            }
        } else {
            // Fast downward tracking when room gets quieter; very slow upward tracking only on steady near-floor frames
            if hop_rms < self.noise_floor_rms {
                self.noise_floor_rms = 0.88 * self.noise_floor_rms + 0.12 * hop_rms;
            } else if self.steady_frames >= 4 && hop_rms < self.noise_floor_rms * 1.45 {
                self.noise_floor_rms = 0.985 * self.noise_floor_rms + 0.015 * hop_rms;
            }

            let is_likely_noise = hop_rms <= self.noise_floor_rms * 1.6 + 1e-5;
            for k in 0..NUM_BINS {
                let p = spec[k].norm_sq();
                if p < self.noise_psd[k] {
                    self.noise_psd[k] = 0.88 * self.noise_psd[k] + 0.12 * p;
                } else if is_likely_noise {
                    self.noise_psd[k] = 0.96 * self.noise_psd[k] + 0.04 * p;
                }
            }
        }

        // 4. Auto-decide wet/dry mix based on detected stationary noise floor
        let target_wet = if self.noise_floor_rms <= NOISE_ENGAGE_RMS {
            0.0
        } else if self.noise_floor_rms >= NOISE_FULL_RMS {
            1.0
        } else {
            (self.noise_floor_rms - NOISE_ENGAGE_RMS) / (NOISE_FULL_RMS - NOISE_ENGAGE_RMS)
        };
        // Smooth transition (~40-60ms) avoids any audible pop when noise turns on/off
        self.wet_mix = 0.80 * self.wet_mix + 0.20 * target_wet;

        // 5. Decision-directed Wiener spectral gain (only applied on wet path)
        for k in 0..NUM_BINS {
            let p_noisy = spec[k].norm_sq();
            let p_noise = (self.noise_psd[k] * 1.45).max(1e-12); // gentle 1.45x oversubtraction
            let post_snr = (p_noisy / p_noise).max(0.0);
            let inst_prior = (post_snr - 1.0).max(0.0);
            let dd_prior = 0.90 * (self.prev_clean_psd[k] / p_noise) + 0.10 * inst_prior;
            let raw_gain = dd_prior / (1.0 + dd_prior);
            let gain = raw_gain.clamp(MIN_SPECTRAL_GAIN, 1.0);
            // Smooth gain slightly across frames to suppress musical noise
            let smooth_gain = 0.35 * self.prev_gain[k] + 0.65 * gain;
            self.prev_gain[k] = smooth_gain;
            self.prev_clean_psd[k] = smooth_gain * smooth_gain * p_noisy;

            // Extra gentle attenuation below 80Hz (bins 0..=2 at 31.25Hz/bin)
            let final_gain = if k <= 2 { smooth_gain * 0.25 } else { smooth_gain };
            spec[k].re *= final_gain;
            spec[k].im *= final_gain;
            if k > 0 && k < NUM_BINS - 1 {
                spec[FFT_SIZE - k] = Complex::new(spec[k].re, -spec[k].im);
            }
        }

        // 6. Inverse FFT + 50% overlap-add synthesis
        fft_in_place(&mut spec, true);
        let mut wet_hop = [0.0f32; HOP_SIZE];
        for i in 0..HOP_SIZE {
            wet_hop[i] = (self.ola_tail[i] + spec[i].re).clamp(-1.0, 1.0);
            self.ola_tail[i] = spec[i + HOP_SIZE].re;
        }

        // 7. Time-aligned dry/wet blend (wet_hop aligns with prev_dry_hop because of 1-hop framing)
        let mut out_hop = [0.0f32; HOP_SIZE];
        let w = self.wet_mix;
        if w < 1e-4 {
            out_hop = self.prev_dry_hop;
        } else if w > 0.999 {
            out_hop = wet_hop;
        } else {
            let dry_w = 1.0 - w;
            for i in 0..HOP_SIZE {
                out_hop[i] = (dry_w * self.prev_dry_hop[i] + w * wet_hop[i]).clamp(-1.0, 1.0);
            }
        }
        self.prev_dry_hop = *dry_hop;
        out_hop
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(samples: &[f32]) -> f32 {
        if samples.is_empty() {
            return 0.0;
        }
        let sum: f32 = samples.iter().map(|s| s * s).sum();
        (sum / (samples.len() as f32)).sqrt()
    }

    #[test]
    fn bypasses_untouched_in_quiet_room() {
        let mut ns = AutoNoiseSuppressor::new();
        // 0.2s very quiet room (-65 dBFS) followed by 0.4s speech-like 440Hz tone
        let mut signal = Vec::new();
        for i in 0..3200 {
            let t = i as f32 / SAMPLE_RATE;
            signal.push(0.0004 * (2.0 * PI * 120.0 * t).sin());
        }
        for i in 0..6400 {
            let t = i as f32 / SAMPLE_RATE;
            signal.push(0.25 * (2.0 * PI * 440.0 * t).sin());
        }

        let out = ns.process(&signal);
        assert!(!ns.is_engaged(), "quiet room must bypass noise suppression");
        // Compare aligned speech region (1-hop = 256 sample latency)
        let in_rms = rms(&signal[4000..8000]);
        let out_rms = rms(&out[4256..8256]);
        assert!(
            (in_rms - out_rms).abs() < 0.005,
            "clean speech RMS should remain untouched: in={in_rms}, out={out_rms}"
        );
    }

    #[test]
    fn automatically_suppresses_stationary_background_noise_and_preserves_speech() {
        let mut ns = AutoNoiseSuppressor::new();
        // Deterministic pseudo-random stationary background hum + broadband noise (RMS ~0.04)
        let mut state: u32 = 0x1234_5678;
        let mut next_noise = || -> f32 {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((state >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            u * 0.06
        };

        // 0.5s pure noisy room, then 0.5s speech (500Hz + 1200Hz) + same noise, then 0.5s noise
        let mut noise_only_end = Vec::new();
        let mut full = Vec::new();
        for i in 0..8000 {
            let t = i as f32 / SAMPLE_RATE;
            let hum = 0.03 * (2.0 * PI * 60.0 * t).sin();
            full.push(hum + next_noise());
        }
        for i in 0..8000 {
            let t = i as f32 / SAMPLE_RATE;
            let hum = 0.03 * (2.0 * PI * 60.0 * t).sin();
            let voice = 0.25 * (2.0 * PI * 500.0 * t).sin() + 0.15 * (2.0 * PI * 1200.0 * t).sin();
            full.push(voice + hum + next_noise());
        }
        for i in 0..8000 {
            let t = i as f32 / SAMPLE_RATE;
            let hum = 0.03 * (2.0 * PI * 60.0 * t).sin();
            let n = hum + next_noise();
            noise_only_end.push(n);
            full.push(n);
        }

        let out = ns.process(&full);
        assert!(ns.is_engaged(), "noisy room must automatically engage suppression");

        let raw_noise_rms = rms(&noise_only_end[2000..7000]);
        let clean_noise_rms = rms(&out[18000..23000]);
        let attenuation_db = 20.0 * (raw_noise_rms / clean_noise_rms.max(1e-7)).log10();
        assert!(
            attenuation_db >= 10.0,
            "expected >=10 dB background noise attenuation, got {attenuation_db:.2} dB"
        );

        let speech_rms = rms(&out[10000..15000]);
        assert!(
            speech_rms >= 0.14,
            "speech should be preserved during noise suppression, got rms={speech_rms:.3}"
        );
    }
}
