//! Pure-Rust Zero-Dependency Online Factorization Machine (FM) Reranker.
//!
//! Learns pairwise feature interactions `(app x term)`, `(prev_term x term)`,
//! `(lang x term)`, `(tt_sim x freq)` via per-feature AdaGrad + L2 regularization.

use std::collections::HashMap;

#[inline]
fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[derive(Debug, Clone)]
pub struct OnlineFMReranker {
    pub num_buckets: usize,
    pub k_dim: usize,
    pub lr: f32,
    pub l2_w: f32,
    pub l2_v: f32,

    pub w0: f32,
    w: Vec<f32>,
    v: Vec<f32>, // flat [num_buckets * k_dim]
    g_w0: f32,
    g_w: Vec<f32>,
    g_v: Vec<f32>,
    pub updates: u64,
}

impl OnlineFMReranker {
    pub fn new(num_buckets: usize, k_dim: usize) -> Self {
        let mut v = vec![0.0f32; num_buckets * k_dim];
        // Deterministic lightweight LCG normal-ish init (~[-0.12, 0.12])
        let mut state: u64 = 42_000_042;
        for slot in v.iter_mut() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / (u32::MAX as f32 * 0.5) - 1.0; // [-1, 1]
            *slot = u * 0.12;
        }

        let mut fm = Self {
            num_buckets,
            k_dim,
            lr: 0.25,
            l2_w: 1e-4,
            l2_v: 5e-4,
            w0: -0.35,
            w: vec![0.0f32; num_buckets],
            v,
            g_w0: 1.0,
            g_w: vec![1.0f32; num_buckets],
            g_v: vec![1.0f32; num_buckets * k_dim],
            updates: 0,
        };
        fm.init_continuous_priors();
        fm
    }

    #[inline]
    fn bucket(&self, key: &str) -> usize {
        (fnv1a_64(key.as_bytes()) as usize) % self.num_buckets
    }

    fn init_continuous_priors(&mut self) {
        let priors = [
            ("num:tt_sim", 2.40f32),
            ("num:audio_sim", 2.20f32),
            ("num:freq", 0.65f32),
            ("num:recency", 0.55f32),
            ("num:corr", 0.80f32),
            ("num:explicit", 0.70f32),
        ];
        for (k, val) in priors {
            let b = self.bucket(k);
            self.w[b] = val;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn featurize(
        &self,
        term: &str,
        tt_sim: f32,
        audio_sim: f32,
        freq: f32,
        recency: f32,
        corr: f32,
        explicit: bool,
        app: &str,
        lang: &str,
        prev_terms: &[String],
    ) -> Vec<(usize, f32)> {
        let mut feats: HashMap<usize, f32> = HashMap::with_capacity(16);
        let mut add = |key: &str, val: f32| {
            if val == 0.0 {
                return;
            }
            let b = self.bucket(key);
            *feats.entry(b).or_insert(0.0) += val;
        };

        let t_low = term.trim().to_lowercase();
        if t_low.is_empty() {
            return Vec::new();
        }
        add(&format!("term:{t_low}"), 1.0);
        if tt_sim > 0.0 {
            add("num:tt_sim", tt_sim);
        }
        if audio_sim > 0.0 {
            add("num:audio_sim", audio_sim);
        }
        if freq > 0.0 {
            add("num:freq", freq);
        }
        if recency > 0.0 {
            add("num:recency", recency);
        }
        if corr > 0.0 {
            add("num:corr", corr);
        }
        if explicit {
            add("num:explicit", 1.0);
        }
        if !app.is_empty() {
            add(&format!("app:{app}"), 1.0);
            add(&format!("cross:app={app}|term={t_low}"), 1.0);
        }
        if !lang.is_empty() {
            add(&format!("lang:{lang}"), 1.0);
            add(&format!("cross:lang={lang}|term={t_low}"), 0.7);
        }
        let start = prev_terms.len().saturating_sub(3);
        for pt in &prev_terms[start..] {
            let pl = pt.trim().to_lowercase();
            if !pl.is_empty() && pl != t_low {
                add(&format!("prev:{pl}"), 0.8);
                add(&format!("cross:prev={pl}|term={t_low}"), 0.9);
            }
        }
        feats.into_iter().collect()
    }

    fn predict_logit_and_aux(&self, feats: &[(usize, f32)]) -> (f32, Vec<f32>) {
        let mut sum_vx = vec![0.0f32; self.k_dim];
        let mut sum_sq = vec![0.0f32; self.k_dim];
        let mut linear = 0.0f32;

        for &(idx, val) in feats {
            linear += self.w[idx] * val;
            let base = idx * self.k_dim;
            for f in 0..self.k_dim {
                let vx = self.v[base + f] * val;
                sum_vx[f] += vx;
                sum_sq[f] += vx * vx;
            }
        }
        let mut inter = 0.0f32;
        for f in 0..self.k_dim {
            inter += sum_vx[f] * sum_vx[f] - sum_sq[f];
        }
        (self.w0 + linear + 0.5 * inter, sum_vx)
    }

    pub fn predict_proba(&self, feats: &[(usize, f32)]) -> f32 {
        let (logit, _) = self.predict_logit_and_aux(feats);
        1.0 / (1.0 + (-logit.clamp(-12.0, 12.0)).exp())
    }

    pub fn update(&mut self, feats: &[(usize, f32)], label: f32, sample_weight: f32) -> f32 {
        if feats.is_empty() {
            return 0.0;
        }
        let (logit, sum_vx) = self.predict_logit_and_aux(feats);
        let p = 1.0 / (1.0 + (-logit.clamp(-12.0, 12.0)).exp());
        let err = (p - label) * sample_weight;

        self.g_w0 += err * err;
        self.w0 -= (self.lr / self.g_w0.sqrt()) * err;

        for &(idx, val) in feats {
            let grad_w = err * val + self.l2_w * self.w[idx];
            self.g_w[idx] += grad_w * grad_w;
            self.w[idx] -= (self.lr / self.g_w[idx].sqrt()) * grad_w;

            let base = idx * self.k_dim;
            for f in 0..self.k_dim {
                let v_if = self.v[base + f];
                let grad_v = err * val * (sum_vx[f] - v_if * val) + self.l2_v * v_if;
                self.g_v[base + f] += grad_v * grad_v;
                self.v[base + f] -= (self.lr / self.g_v[base + f].sqrt()) * grad_v;
            }
        }
        self.updates += 1;
        p
    }

    pub fn export_touched_buckets(&self) -> Vec<(u32, f32, f32, Vec<f32>, Vec<f32>)> {
        let mut out = Vec::new();
        for idx in 0..self.num_buckets {
            if self.g_w[idx] > 1.0 + 1e-6 || self.w[idx].abs() > 1e-6 {
                let base = idx * self.k_dim;
                out.push((
                    idx as u32,
                    self.w[idx],
                    self.g_w[idx],
                    self.v[base..base + self.k_dim].to_vec(),
                    self.g_v[base..base + self.k_dim].to_vec(),
                ));
            }
        }
        out
    }

    pub fn restore_state(
        &mut self,
        w0: f32,
        g_w0: f32,
        updates: u64,
        buckets: &[(u32, f32, f32, Vec<f32>, Vec<f32>)],
    ) {
        self.w0 = w0;
        self.g_w0 = g_w0.max(1.0);
        self.updates = updates;
        for (idx_u32, w_val, gw_val, v_vec, gv_vec) in buckets {
            let idx = *idx_u32 as usize;
            if idx >= self.num_buckets || v_vec.len() != self.k_dim || gv_vec.len() != self.k_dim {
                continue;
            }
            self.w[idx] = *w_val;
            self.g_w[idx] = gw_val.max(1.0);
            let base = idx * self.k_dim;
            self.v[base..base + self.k_dim].copy_from_slice(v_vec);
            self.g_v[base..base + self.k_dim].copy_from_slice(gv_vec);
        }
    }

    pub fn g_w0(&self) -> f32 {
        self.g_w0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn online_fm_learns_app_term_affinity() {
        let mut fm = OnlineFMReranker::new(4096, 8);
        let f_pos = fm.featurize("PyTorch", 0.6, 0.0, 0.2, 0.5, 0.0, true, "com.microsoft.VSCode", "Korean", &[]);
        let f_neg = fm.featurize("PyTorch", 0.6, 0.0, 0.2, 0.5, 0.0, true, "com.kakao.KakaoTalkMac", "Korean", &[]);
        for _ in 0..8 {
            fm.update(&f_pos, 1.0, 1.0);
            fm.update(&f_neg, 0.0, 1.0);
        }
        assert!(fm.predict_proba(&f_pos) > fm.predict_proba(&f_neg) + 0.25);
    }
}
