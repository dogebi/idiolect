use std::collections::VecDeque;
use std::f32::consts::PI;

pub const BLOCK_SIZE: usize = 128; // 8 ms at 16 kHz
pub const FFT_SIZE: usize = 256;
pub const HALF_BINS: usize = FFT_SIZE / 2 + 1; // 129
pub const PARTITIONS: usize = 16; // 128 ms causal tail
pub const MIC_LOOKAHEAD: usize = 256; // 16 ms causal absorption for CoreAudio mic/tap jitter

#[derive(Debug, Clone, Copy, Default)]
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
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }

    #[inline]
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    #[inline]
    fn scale(self, s: f32) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    #[inline]
    fn norm_sq(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
}

fn fft_256(buf: &mut [Complex; FFT_SIZE], inverse: bool) {
    // Bit-reversal permutation for 2^8 = 256
    for i in 0..FFT_SIZE {
        let j = (i as u8).reverse_bits() as usize;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0f32 } else { -1.0f32 };
    let mut len = 2usize;
    while len <= FFT_SIZE {
        let half = len / 2;
        let angle = sign * (2.0 * PI / (len as f32));
        let wlen = Complex::new(angle.cos(), angle.sin());
        let mut start = 0usize;
        while start < FFT_SIZE {
            let mut w = Complex::new(1.0, 0.0);
            for j in 0..half {
                let u = buf[start + j];
                let v = buf[start + j + half].mul(w);
                buf[start + j] = u.add(v);
                buf[start + j + half] = u.sub(v);
                w = w.mul(wlen);
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (FFT_SIZE as f32);
        for c in buf.iter_mut() {
            *c = c.scale(inv_n);
        }
    }
}

#[inline]
fn real_256_to_half_spec(time: &[f32; FFT_SIZE]) -> [Complex; HALF_BINS] {
    let mut buf = [Complex::default(); FFT_SIZE];
    for (dst, &x) in buf.iter_mut().zip(time.iter()) {
        *dst = Complex::new(x, 0.0);
    }
    fft_256(&mut buf, false);
    let mut out = [Complex::default(); HALF_BINS];
    out.copy_from_slice(&buf[..HALF_BINS]);
    out
}

#[inline]
fn half_spec_to_real_256(half: &[Complex; HALF_BINS]) -> [f32; FFT_SIZE] {
    let mut buf = [Complex::default(); FFT_SIZE];
    buf[0] = Complex::new(half[0].re, 0.0);
    buf[FFT_SIZE / 2] = Complex::new(half[HALF_BINS - 1].re, 0.0);
    for k in 1..(FFT_SIZE / 2) {
        buf[k] = half[k];
        buf[FFT_SIZE - k] = half[k].conj();
    }
    fft_256(&mut buf, true);
    let mut out = [0.0f32; FFT_SIZE];
    for (dst, c) in out.iter_mut().zip(buf.iter()) {
        *dst = c.re;
    }
    out
}

/// Real-time Partitioned Block Frequency-Domain Adaptive Filter (PBFDAF)
/// with double-talk step-size protection and soft residual echo suppression.
pub struct AecProcessor {
    pending_mic: Vec<f32>,
    pending_ref: Vec<f32>,
    mic_delay: VecDeque<f32>,
    prev_ref: [f32; BLOCK_SIZE],
    x_partitions: [[Complex; HALF_BINS]; PARTITIONS],
    weights: [[Complex; HALF_BINS]; PARTITIONS],
    power_est: [f32; HALF_BINS],
    res_gain: [f32; HALF_BINS],
    frame_counter: usize,
}

impl Default for AecProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl AecProcessor {
    pub fn new() -> Self {
        let mut mic_delay = VecDeque::with_capacity(MIC_LOOKAHEAD + BLOCK_SIZE);
        mic_delay.resize(MIC_LOOKAHEAD, 0.0);
        Self {
            pending_mic: Vec::with_capacity(BLOCK_SIZE * 4),
            pending_ref: Vec::with_capacity(BLOCK_SIZE * 4),
            mic_delay,
            prev_ref: [0.0; BLOCK_SIZE],
            x_partitions: [[Complex::default(); HALF_BINS]; PARTITIONS],
            weights: [[Complex::default(); HALF_BINS]; PARTITIONS],
            power_est: [0.0; HALF_BINS],
            res_gain: [1.0; HALF_BINS],
            frame_counter: 0,
        }
    }

    pub fn reset(&mut self) {
        self.pending_mic.clear();
        self.pending_ref.clear();
        self.mic_delay.clear();
        self.mic_delay.resize(MIC_LOOKAHEAD, 0.0);
        self.prev_ref = [0.0; BLOCK_SIZE];
        self.x_partitions = [[Complex::default(); HALF_BINS]; PARTITIONS];
        self.weights = [[Complex::default(); HALF_BINS]; PARTITIONS];
        self.power_est = [0.0; HALF_BINS];
        self.res_gain = [1.0; HALF_BINS];
        self.frame_counter = 0;
    }

    pub fn process(&mut self, mic: &[f32], ref_sig: &[f32]) -> Vec<f32> {
        if mic.is_empty() {
            return Vec::new();
        }
        self.pending_mic.extend_from_slice(mic);
        if ref_sig.len() >= mic.len() {
            self.pending_ref.extend_from_slice(&ref_sig[..mic.len()]);
        } else {
            self.pending_ref.extend_from_slice(ref_sig);
            self.pending_ref
                .extend(std::iter::repeat_n(0.0, mic.len() - ref_sig.len()));
        }

        let avail = self.pending_mic.len().min(self.pending_ref.len());
        let num_blocks = avail / BLOCK_SIZE;
        if num_blocks == 0 {
            return Vec::new();
        }

        let mut output = Vec::with_capacity(num_blocks * BLOCK_SIZE);
        let mut mic_blk = [0.0f32; BLOCK_SIZE];
        let mut ref_blk = [0.0f32; BLOCK_SIZE];
        let mut out_blk = [0.0f32; BLOCK_SIZE];

        for b in 0..num_blocks {
            let start = b * BLOCK_SIZE;
            let end = start + BLOCK_SIZE;
            mic_blk.copy_from_slice(&self.pending_mic[start..end]);
            ref_blk.copy_from_slice(&self.pending_ref[start..end]);
            self.process_block(&mic_blk, &ref_blk, &mut out_blk);
            output.extend_from_slice(&out_blk);
        }

        let consumed = num_blocks * BLOCK_SIZE;
        self.pending_mic.drain(..consumed);
        self.pending_ref.drain(..consumed);
        output
    }

    fn process_block(
        &mut self,
        mic_in: &[f32; BLOCK_SIZE],
        ref_in: &[f32; BLOCK_SIZE],
        out: &mut [f32; BLOCK_SIZE],
    ) {
        // 1. Causal lookahead buffer on mic input
        let mut d = [0.0f32; BLOCK_SIZE];
        for (idx, &m) in mic_in.iter().enumerate() {
            self.mic_delay.push_back(m);
            d[idx] = self.mic_delay.pop_front().unwrap_or(0.0);
        }

        // 2. Shift reference partition history and compute overlap-save FFT
        for p in (1..PARTITIONS).rev() {
            self.x_partitions[p] = self.x_partitions[p - 1];
        }
        let mut ref_time = [0.0f32; FFT_SIZE];
        ref_time[..BLOCK_SIZE].copy_from_slice(&self.prev_ref);
        ref_time[BLOCK_SIZE..].copy_from_slice(ref_in);
        self.prev_ref = *ref_in;
        self.x_partitions[0] = real_256_to_half_spec(&ref_time);

        let ref_energy = ref_in.iter().map(|x| x * x).sum::<f32>() / (BLOCK_SIZE as f32);
        let mut total_ref_power = 0.0f32;
        for p in 0..PARTITIONS {
            // Check sparse representative bins + full norm on partition 0
            if p == 0 {
                for k in 0..HALF_BINS {
                    total_ref_power += self.x_partitions[0][k].norm_sq();
                }
            } else {
                total_ref_power += self.x_partitions[p][8].norm_sq()
                    + self.x_partitions[p][24].norm_sq()
                    + self.x_partitions[p][48].norm_sq();
            }
        }

        // 3. Clean bypass when there is essentially zero reference playback signal
        if ref_energy < 1e-8 && total_ref_power < 1e-4 {
            out.copy_from_slice(&d);
            for g in self.res_gain.iter_mut() {
                *g = 0.7 * *g + 0.3;
            }
            return;
        }

        // 4. Filter prediction Y_hat[k] = sum_p W[p][k] * X[p][k]
        let mut y_spec = [Complex::default(); HALF_BINS];
        for p in 0..PARTITIONS {
            let x_p = &self.x_partitions[p];
            let w_p = &self.weights[p];
            for k in 0..HALF_BINS {
                y_spec[k] = y_spec[k].add(w_p[k].mul(x_p[k]));
            }
        }
        let y_time = half_spec_to_real_256(&y_spec);
        let mut y_hat = [0.0f32; BLOCK_SIZE];
        y_hat.copy_from_slice(&y_time[BLOCK_SIZE..]);

        // 5. Linear error e[n] = d[n] - y_hat[n]
        let mut e = [0.0f32; BLOCK_SIZE];
        let mut e_d = 0.0f32;
        let mut e_e = 0.0f32;
        let mut e_y = 0.0f32;
        for i in 0..BLOCK_SIZE {
            let err = d[i] - y_hat[i];
            e[i] = err;
            e_d += d[i] * d[i];
            e_e += err * err;
            e_y += y_hat[i] * y_hat[i];
        }

        // 6. Double-talk detector to guard near-end speech while still allowing fast convergence
        let near_end_double_talk = e_e > 1.25 * e_y && e_d > 1.55 * e_y && e_y > 1e-6;
        let mu = if near_end_double_talk { 0.06f32 } else { 0.48f32 };

        let mut e_time = [0.0f32; FFT_SIZE];
        e_time[BLOCK_SIZE..].copy_from_slice(&e);
        let e_spec = real_256_to_half_spec(&e_time);

        // 7. Normalized per-bin power estimation & partitioned weight update
        for k in 0..HALF_BINS {
            let mut bin_pow = 0.0f32;
            for p in 0..PARTITIONS {
                bin_pow += self.x_partitions[p][k].norm_sq();
            }
            self.power_est[k] = 0.85 * self.power_est[k] + 0.15 * bin_pow;
            let step = mu / (self.power_est[k] + 1e-3);
            let ek = e_spec[k];
            for p in 0..PARTITIONS {
                let grad = ek.mul(self.x_partitions[p][k].conj()).scale(step);
                let updated = self.weights[p][k].add(grad);
                let mag_sq = updated.norm_sq();
                self.weights[p][k] = if mag_sq > 400.0 {
                    updated.scale(20.0 / mag_sq.sqrt())
                } else {
                    updated
                };
            }
        }

        // 8. Round-robin time-domain overlap-save constraint on 2 partitions per block
        for offset in 0..2 {
            let p = (self.frame_counter * 2 + offset) % PARTITIONS;
            let mut w_time = half_spec_to_real_256(&self.weights[p]);
            for x in w_time[BLOCK_SIZE..].iter_mut() {
                *x = 0.0;
            }
            self.weights[p] = real_256_to_half_spec(&w_time);
        }
        self.frame_counter = self.frame_counter.wrapping_add(1);

        // 9. Soft residual echo suppressor (only attenuates bins dominated by predicted echo)
        let mut out_spec = [Complex::default(); HALF_BINS];
        for k in 0..HALF_BINS {
            let echo_p = y_spec[k].norm_sq();
            let err_p = e_spec[k].norm_sq();
            let target_gain = if echo_p > 1e-6 {
                let ratio = echo_p / (err_p + echo_p + 1e-7);
                (1.0 - 0.65 * ratio).clamp(0.18, 1.0)
            } else {
                1.0
            };
            self.res_gain[k] = 0.62 * self.res_gain[k] + 0.38 * target_gain;
            out_spec[k] = e_spec[k].scale(self.res_gain[k]);
        }

        let cleaned_time = half_spec_to_real_256(&out_spec);
        for (dst, &s) in out.iter_mut().zip(cleaned_time[BLOCK_SIZE..].iter()) {
            *dst = s.clamp(-1.0, 1.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_broadband_ref(n: usize) -> Vec<f32> {
        let mut state: u32 = 0x1234_5678;
        let mut out = Vec::with_capacity(n);
        let mut prev = 0.0f32;
        for i in 0..n {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let white = ((state >> 16) as f32 / 32768.0) - 1.0;
            // Light low-pass shaping + tonal components like music/speech
            prev = 0.65 * prev + 0.35 * white;
            let tone = 0.12 * (2.0 * PI * 320.0 * (i as f32) / 16000.0).sin();
            out.push((prev * 0.45 + tone).clamp(-0.9, 0.9));
        }
        out
    }

    fn simulate_room_echo(ref_sig: &[f32]) -> Vec<f32> {
        let mut echo = vec![0.0f32; ref_sig.len()];
        for i in 0..ref_sig.len() {
            let mut y = 0.0f32;
            if i >= 24 {
                y += 0.65 * ref_sig[i - 24];
            }
            if i >= 72 {
                y += 0.25 * ref_sig[i - 72];
            }
            echo[i] = y;
        }
        echo
    }

    fn rms_energy(xs: &[f32]) -> f32 {
        if xs.is_empty() {
            return 0.0;
        }
        xs.iter().map(|x| x * x).sum::<f32>() / (xs.len() as f32)
    }

    fn cosine_correlation(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let mut dot = 0.0f32;
        let mut na = 0.0f32;
        let mut nb = 0.0f32;
        for i in 0..n {
            dot += a[i] * b[i];
            na += a[i] * a[i];
            nb += b[i] * b[i];
        }
        if na < 1e-12 || nb < 1e-12 {
            return 0.0;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    #[test]
    fn cancels_delayed_speaker_echo_by_at_least_12db() {
        let n = 32000; // 2.0s at 16 kHz
        let ref_sig = synthetic_broadband_ref(n);
        let mic = simulate_room_echo(&ref_sig);

        let mut aec = AecProcessor::new();
        let cleaned = aec.process(&mic, &ref_sig);
        assert_eq!(cleaned.len(), n);

        // Evaluate ERLE on second half after convergence
        let start = n / 2;
        let mic_e = rms_energy(&mic[start..]);
        let out_e = rms_energy(&cleaned[start..]);
        let erle_db = 10.0 * (mic_e / out_e.max(1e-12)).log10();
        assert!(
            erle_db >= 12.0,
            "Expected ERLE >= 12 dB after convergence, got {:.2} dB (mic_e={:.5}, out_e={:.5})",
            erle_db,
            mic_e,
            out_e
        );
    }

    #[test]
    fn preserves_near_end_voice_during_double_talk() {
        let n = 32000;
        let ref_sig = synthetic_broadband_ref(n);
        let echo = simulate_room_echo(&ref_sig);
        let near_end: Vec<f32> = (0..n)
            .map(|i| 0.35 * (2.0 * PI * 440.0 * (i as f32) / 16000.0).sin())
            .collect();
        let mic: Vec<f32> = echo
            .iter()
            .zip(near_end.iter())
            .map(|(e, s)| (e + s).clamp(-1.0, 1.0))
            .collect();

        let mut aec = AecProcessor::new();
        let cleaned = aec.process(&mic, &ref_sig);
        assert_eq!(cleaned.len(), n);

        // Compare second half aligned for MIC_LOOKAHEAD
        let eval_start = n / 2 + MIC_LOOKAHEAD;
        let aligned_clean = &cleaned[eval_start..];
        let aligned_near = &near_end[eval_start - MIC_LOOKAHEAD..n - MIC_LOOKAHEAD];

        let corr = cosine_correlation(aligned_clean, aligned_near);
        let clean_e = rms_energy(aligned_clean);
        let near_e = rms_energy(aligned_near);
        assert!(
            corr > 0.78,
            "Expected strong near-end preservation correlation > 0.78, got {:.3}",
            corr
        );
        assert!(
            clean_e > near_e * 0.45 && clean_e < near_e * 1.8,
            "Expected preserved near-end energy near {:.4}, got {:.4}",
            near_e,
            clean_e
        );
    }

    #[test]
    fn bypasses_cleanly_when_reference_is_silent() {
        let n = 4096;
        let mic: Vec<f32> = (0..n)
            .map(|i| 0.4 * (2.0 * PI * 260.0 * (i as f32) / 16000.0).sin())
            .collect();
        let ref_sig = vec![0.0f32; n];

        let mut aec = AecProcessor::new();
        let cleaned = aec.process(&mic, &ref_sig);
        assert_eq!(cleaned.len(), n);

        let corr = cosine_correlation(&cleaned[MIC_LOOKAHEAD..], &mic[..n - MIC_LOOKAHEAD]);
        assert!(
            corr > 0.99,
            "Expected lossless bypass correlation > 0.99 when reference is silent, got {:.4}",
            corr
        );
    }
}
