//! Unified Personalization Harness Engine (`PersonalHarness`).
//!
//! Combines:
//!   - Multiscale `AudioTextTwoTower` (`wins = [4, 6, 9]` + Z-score peak guard)
//!   - `AcousticRAG` with syllable-proportional variable slicing & Zero Hard-Drop `K = 3` K-means
//!   - `OnlineFMReranker` (context-aware AdaGrad FM)
//!   - Count-adaptive Empirical Bayes Pull + Elastic Standard Phoneme Tether (`+0.08 * std_v`)
//!   - Contrastive Push (`beta = 0.25 / (1 + 0.5 * confirm[neg])`, guardrails: 2..=18 chars, <=2 words)
//!   - Online regularized logistic `rank_w` learning
//!   - Audio-Phonetic Dual-Verified `audio_verified_post_rescue`

use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::acoustic_rag::AcousticRAG;
use crate::fm_reranker::OnlineFMReranker;
use crate::phonetic::cross_script_similarity;
use crate::two_tower::{
    dot, extract_term_audio_vector, l2_normalize_in_place, to_upa_phonemes, AudioTextTwoTower,
};

fn upa_similarity(a: &str, b: &str) -> f32 {
    let pa: Vec<char> = to_upa_phonemes(a).chars().filter(|c| !c.is_whitespace()).collect();
    let pb: Vec<char> = to_upa_phonemes(b).chars().filter(|c| !c.is_whitespace()).collect();
    if pa.is_empty() || pb.is_empty() {
        return 0.0;
    }
    let n = pa.len();
    let m = pb.len();
    let mut dp: Vec<usize> = (0..=m).collect();
    for i in 1..=n {
        let mut prev = dp[0];
        dp[0] = i;
        for j in 1..=m {
            let tmp = dp[j];
            let cost = usize::from(pa[i - 1] != pb[j - 1]);
            dp[j] = (dp[j] + 1).min(dp[j - 1] + 1).min(prev + cost);
            prev = tmp;
        }
    }
    1.0 - (dp[m] as f32) / (n.max(m) as f32)
}

#[inline]
fn phonetic_dual_sim(a: &str, b: &str) -> f32 {
    cross_script_similarity(a, b).max(upa_similarity(a, b))
}

#[derive(Debug, Clone)]
pub struct HarnessRetrieval {
    pub vocab_hints: Vec<String>,
    pub audio_matched_terms: Vec<String>,
    pub scores: Vec<(String, f32)>,
}

pub struct PersonalHarness {
    pub two_tower: Option<AudioTextTwoTower>,
    pub acoustic_rag: AcousticRAG,
    pub fm: OnlineFMReranker,
    pub personal_tt: HashMap<String, Vec<f32>>,
    pub obs_count: HashMap<String, u32>,
    pub confirm: HashMap<String, u32>,
    /// Online-learned linear fusion weights: [w_vocab_prior, w_audio_tt, w_fm, w_hist]
    pub rank_w: [f32; 4],
    pub prev_terms: Vec<String>,
}

impl Default for PersonalHarness {
    fn default() -> Self {
        Self::new()
    }
}

impl PersonalHarness {
    pub fn new() -> Self {
        Self {
            two_tower: None,
            acoustic_rag: AcousticRAG::new(),
            fm: OnlineFMReranker::new(8192, 16),
            personal_tt: HashMap::new(),
            obs_count: HashMap::new(),
            confirm: HashMap::new(),
            rank_w: [0.25, 1.40, 0.85, 0.35],
            prev_terms: Vec::new(),
        }
    }

    pub fn load_two_tower_npz(&mut self, path: &Path) -> Result<(), String> {
        let tt = AudioTextTwoTower::load_npz(path)?;
        self.two_tower = Some(tt);
        Ok(())
    }

    /// Retrieve top-K personalized `vocab=` hints from current audio features `[T, D]`.
    pub fn retrieve(
        &mut self,
        af: &[f32],
        t: usize,
        d: usize,
        vocab_pool: &[String],
        app: &str,
        lang: &str,
        top_k: usize,
    ) -> HarnessRetrieval {
        let mut tt_scores: HashMap<String, f32> = HashMap::new();
        let mut audio_matched: Vec<String> = Vec::new();
        let mut seen_matched: HashSet<String> = HashSet::new();

        if let Some(tt) = self.two_tower.as_mut() {
            let hits = tt.multiscale_hits(
                af,
                t,
                d,
                vocab_pool,
                &self.personal_tt,
                &[4, 6, 9],
                top_k.max(4),
                true,
            );
            for (term, sc) in hits {
                let k = term.to_lowercase();
                tt_scores.insert(k.clone(), sc);
                if seen_matched.insert(k) {
                    audio_matched.push(term);
                }
            }
        }

        let rag_hits = self.acoustic_rag.query_windows(af, t, d, top_k.max(4), 0.58);
        let mut rag_scores: HashMap<String, f32> = HashMap::new();
        for (term, sc) in rag_hits {
            let k = term.to_lowercase();
            rag_scores.insert(k.clone(), sc);
            if seen_matched.insert(k) {
                audio_matched.push(term);
            }
        }

        // Fuse candidates using online rank_w + FM
        let mut cand_terms: Vec<String> = Vec::new();
        let mut seen_cand: HashSet<String> = HashSet::new();
        for t_s in &audio_matched {
            if seen_cand.insert(t_s.to_lowercase()) {
                cand_terms.push(t_s.clone());
            }
        }
        for t_s in vocab_pool {
            if seen_cand.insert(t_s.to_lowercase()) {
                cand_terms.push(t_s.clone());
            }
        }

        let mut scored: Vec<(String, f32)> = Vec::with_capacity(cand_terms.len());
        for term in cand_terms {
            let k = term.to_lowercase();
            let tt_s = *tt_scores.get(&k).unwrap_or(&0.0);
            let rag_s = *rag_scores.get(&k).unwrap_or(&0.0);
            let audio_s = tt_s.max(rag_s);
            let n_conf = *self.confirm.get(&k).unwrap_or(&0) as f32;
            let hist_s = (n_conf / (n_conf + 3.0)).min(1.0);
            let explicit_prior = 1.0f32;

            let feats = self.fm.featurize(
                &term,
                tt_s,
                rag_s,
                hist_s,
                hist_s,
                if n_conf > 0.0 { 1.0 } else { 0.0 },
                true,
                app,
                lang,
                &self.prev_terms,
            );
            let fm_p = self.fm.predict_proba(&feats);

            let total = self.rank_w[0] * explicit_prior
                + self.rank_w[1] * audio_s
                + self.rank_w[2] * fm_p
                + self.rank_w[3] * hist_s;

            // Only inject vocab hints when the current utterance's audio actually matched the term
            // (never force unrelated terms into the decoder prompt based solely on prior app frequency).
            if audio_s > 0.0 {
                scored.push((term, total));
            }
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);

        let vocab_hints = scored.iter().map(|(t, _)| t.clone()).collect();
        HarnessRetrieval {
            vocab_hints,
            audio_matched_terms: audio_matched,
            scores: scored,
        }
    }

    /// Count-adaptive Empirical Bayes Pull + gentle Elastic Standard Phoneme Tether (Zero Hard-Drop).
    pub fn blend_accent_prototype(
        &mut self,
        af: &[f32],
        t: usize,
        d: usize,
        term: &str,
        is_correction: bool,
    ) {
        let Some(tt) = self.two_tower.as_mut() else {
            return;
        };
        let q_wins = tt.encode_audio_windows(af, t, d, 6, 3);
        if q_wins.is_empty() {
            return;
        }
        let k = term.trim().to_lowercase();
        let std_v = tt.encode_term(term);
        let cur_v = self.personal_tt.get(&k).cloned().unwrap_or_else(|| std_v.clone());

        // Pick best matching audio window for this term
        let mut best_q = &q_wins[0];
        let mut best_s = f32::NEG_INFINITY;
        for q in &q_wins {
            let s = dot(q, &cur_v);
            if s > best_s {
                best_s = s;
                best_q = q;
            }
        }

        let n_obs = *self.obs_count.get(&k).unwrap_or(&0) as f32;
        let obs_w = if is_correction { 2.0f32 } else { 1.0f32 };
        let alpha = (obs_w / (1.0 + n_obs + obs_w - 1.0)).clamp(0.12, 0.65);

        let mut next_v = vec![0.0f32; cur_v.len()];
        for i in 0..cur_v.len() {
            // Empirical Bayes pull + gentle elastic standard-phoneme tether (+0.08 * std_v)
            next_v[i] = (1.0 - alpha) * cur_v[i] + alpha * best_q[i] + 0.08 * std_v[i];
        }
        l2_normalize_in_place(&mut next_v);

        self.personal_tt.insert(k.clone(), next_v);
        *self.obs_count.entry(k.clone()).or_insert(0) += 1;
        *self.confirm.entry(k).or_insert(0) += if is_correction { 2 } else { 1 };
    }

    /// Contrastive Push: gently repel misheard prototype away from user's spoken audio window.
    pub fn push_away_misheard_prototype(
        &mut self,
        af: &[f32],
        t: usize,
        d: usize,
        misheard_term: &str,
        pos_term: &str,
    ) -> bool {
        let neg = misheard_term.trim();
        let pos = pos_term.trim();
        let neg_len = neg.chars().count();
        if !(2..=18).contains(&neg_len) || neg.split_whitespace().count() > 2 {
            return false;
        }
        let neg_k = neg.to_lowercase();
        let pos_k = pos.to_lowercase();
        if neg_k.is_empty() || neg_k == pos_k {
            return false;
        }

        let Some(tt) = self.two_tower.as_mut() else {
            return false;
        };
        let q_wins = tt.encode_audio_windows(af, t, d, 6, 3);
        if q_wins.is_empty() {
            return false;
        }
        let std_neg = tt.encode_term(neg);
        let v_pos = self
            .personal_tt
            .get(&pos_k)
            .cloned()
            .unwrap_or_else(|| tt.encode_term(pos));
        let v_neg = self
            .personal_tt
            .get(&neg_k)
            .cloned()
            .unwrap_or_else(|| std_neg.clone());

        let mut mid = vec![0.0f32; v_pos.len()];
        for i in 0..mid.len() {
            mid[i] = 0.5 * v_pos[i] + 0.5 * v_neg[i];
        }
        let mut best_q = &q_wins[0];
        let mut best_s = f32::NEG_INFINITY;
        for q in &q_wins {
            let s = dot(q, &mid);
            if s > best_s {
                best_s = s;
                best_q = q;
            }
        }

        let conf = *self.confirm.get(&neg_k).unwrap_or(&0) as f32;
        let beta = 0.25 / (1.0 + 0.5 * conf);
        let mut v_new = vec![0.0f32; v_neg.len()];
        for i in 0..v_new.len() {
            v_new[i] = v_neg[i] - beta * best_q[i] + 0.05 * std_neg[i];
        }
        l2_normalize_in_place(&mut v_new);
        self.personal_tt.insert(neg_k, v_new);
        true
    }

    /// Unified online learning update after an accepted utterance or user correction.
    #[allow(clippy::too_many_arguments)]
    pub fn learn(
        &mut self,
        af: &[f32],
        t: usize,
        d: usize,
        text: &str,
        target_terms: &[String],
        is_correction: bool,
        misheard_term: &str,
        app: &str,
        lang: &str,
    ) {
        for term in target_terms {
            let clean = term.trim();
            if clean.is_empty() {
                continue;
            }
            // 1. Positive Pull on Two-Tower personal prototype
            self.blend_accent_prototype(af, t, d, clean, is_correction);

            // 2. Syllable-proportional variable slicing into AcousticRAG + K=3 online K-means
            if let Some(vec) = extract_term_audio_vector(af, t, d, clean, text) {
                self.acoustic_rag
                    .add_vector(clean, vec, if is_correction { 1.5 } else { 1.0 });
            }

            // 3. FM positive 1-step
            let feats = self.fm.featurize(
                clean,
                0.7,
                0.7,
                0.5,
                1.0,
                if is_correction { 1.0 } else { 0.0 },
                true,
                app,
                lang,
                &self.prev_terms,
            );
            self.fm.update(&feats, 1.0, if is_correction { 1.5 } else { 1.0 });

            // 4. Contrastive Push if correction with misheard_term
            if is_correction && !misheard_term.trim().is_empty() {
                if self.push_away_misheard_prototype(af, t, d, misheard_term, clean) {
                    let neg_feats = self.fm.featurize(
                        misheard_term,
                        0.6,
                        0.0,
                        0.2,
                        0.5,
                        0.0,
                        false,
                        app,
                        lang,
                        &self.prev_terms,
                    );
                    self.fm.update(&neg_feats, 0.0, 1.0);
                }
            }
        }

        // Keep AcousticRAG bounded via Zero Hard-Drop K=3 online K-means
        self.acoustic_rag.consolidate(3);

        // Update recent context window
        for term in target_terms {
            let clean = term.trim();
            if !clean.is_empty() {
                self.prev_terms.push(clean.to_string());
            }
        }
        if self.prev_terms.len() > 12 {
            let drain_n = self.prev_terms.len() - 12;
            self.prev_terms.drain(0..drain_n);
        }
    }

    pub fn unique_term_count(&self) -> usize {
        let mut uniq: HashSet<&str> = HashSet::new();
        for k in self.acoustic_rag.clusters.keys() {
            uniq.insert(k.as_str());
        }
        for k in self.personal_tt.keys() {
            uniq.insert(k.as_str());
        }
        uniq.len()
    }

    pub fn clear_memory(&mut self) {
        self.acoustic_rag.clusters.clear();
        self.personal_tt.clear();
        self.obs_count.clear();
        self.confirm.clear();
        self.prev_terms.clear();
        self.rank_w = [0.25, 1.40, 0.85, 0.35];
        self.fm = OnlineFMReranker::new(self.fm.num_buckets, self.fm.k_dim);
    }

    /// Saves all learned personal harness state (AcousticRAG clusters, personal Two-Tower
    /// prototypes, observation/confirm counts, rank_w, recent context, and touched FM buckets)
    /// into a compact binary file with atomic rename.
    pub fn save_state(&self, path: &Path) -> Result<(), String> {
        let mut buf: Vec<u8> = Vec::with_capacity(4096);
        let push_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let push_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let push_f32 = |b: &mut Vec<u8>, v: f32| b.extend_from_slice(&v.to_le_bytes());
        let push_str = |b: &mut Vec<u8>, s: &str| {
            let bytes = s.as_bytes();
            b.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            b.extend_from_slice(bytes);
        };
        let push_f32_vec = |b: &mut Vec<u8>, v: &[f32]| {
            b.extend_from_slice(&(v.len() as u32).to_le_bytes());
            for &x in v {
                b.extend_from_slice(&x.to_le_bytes());
            }
        };

        // Magic + version
        buf.extend_from_slice(b"IDHRN001");
        for &w in &self.rank_w {
            push_f32(&mut buf, w);
        }

        // obs_count
        push_u32(&mut buf, self.obs_count.len() as u32);
        for (k, &v) in &self.obs_count {
            push_str(&mut buf, k);
            push_u32(&mut buf, v);
        }

        // confirm
        push_u32(&mut buf, self.confirm.len() as u32);
        for (k, &v) in &self.confirm {
            push_str(&mut buf, k);
            push_u32(&mut buf, v);
        }

        // prev_terms
        push_u32(&mut buf, self.prev_terms.len() as u32);
        for t in &self.prev_terms {
            push_str(&mut buf, t);
        }

        // personal_tt
        push_u32(&mut buf, self.personal_tt.len() as u32);
        for (k, vec) in &self.personal_tt {
            push_str(&mut buf, k);
            push_f32_vec(&mut buf, vec);
        }

        // acoustic_rag clusters
        push_u32(&mut buf, self.acoustic_rag.clusters.len() as u32);
        for (k, entries) in &self.acoustic_rag.clusters {
            push_str(&mut buf, k);
            push_u32(&mut buf, entries.len() as u32);
            for e in entries {
                push_str(&mut buf, &e.term);
                push_f32(&mut buf, e.weight);
                push_f32_vec(&mut buf, &e.vec);
            }
        }

        // OnlineFMReranker sparse state
        push_f32(&mut buf, self.fm.w0);
        push_f32(&mut buf, self.fm.g_w0());
        push_u64(&mut buf, self.fm.updates);
        let touched = self.fm.export_touched_buckets();
        push_u32(&mut buf, touched.len() as u32);
        for (idx, w_val, gw_val, v_vec, gv_vec) in &touched {
            push_u32(&mut buf, *idx);
            push_f32(&mut buf, *w_val);
            push_f32(&mut buf, *gw_val);
            push_f32_vec(&mut buf, v_vec);
            push_f32_vec(&mut buf, gv_vec);
        }

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
        let tmp = path.with_extension("bin.tmp");
        std::fs::write(&tmp, &buf).map_err(|e| format!("write tmp: {e}"))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("rename: {e}"))?;
        Ok(())
    }

    pub fn load_state(&mut self, path: &Path) -> Result<(), String> {
        let data = std::fs::read(path).map_err(|e| format!("read: {e}"))?;
        if data.len() < 8 || &data[0..8] != b"IDHRN001" {
            return Err("invalid harness state magic".to_string());
        }
        let mut pos = 8usize;
        let read_u32 = |d: &[u8], p: &mut usize| -> Result<u32, String> {
            if *p + 4 > d.len() {
                return Err("eof u32".to_string());
            }
            let v = u32::from_le_bytes(d[*p..*p + 4].try_into().unwrap());
            *p += 4;
            Ok(v)
        };
        let read_u64 = |d: &[u8], p: &mut usize| -> Result<u64, String> {
            if *p + 8 > d.len() {
                return Err("eof u64".to_string());
            }
            let v = u64::from_le_bytes(d[*p..*p + 8].try_into().unwrap());
            *p += 8;
            Ok(v)
        };
        let read_f32 = |d: &[u8], p: &mut usize| -> Result<f32, String> {
            if *p + 4 > d.len() {
                return Err("eof f32".to_string());
            }
            let v = f32::from_le_bytes(d[*p..*p + 4].try_into().unwrap());
            *p += 4;
            Ok(v)
        };
        let read_str = |d: &[u8], p: &mut usize| -> Result<String, String> {
            let len = read_u32(d, p)? as usize;
            if *p + len > d.len() {
                return Err("eof str".to_string());
            }
            let s = std::str::from_utf8(&d[*p..*p + len])
                .map_err(|e| format!("utf8: {e}"))?
                .to_string();
            *p += len;
            Ok(s)
        };
        let read_f32_vec = |d: &[u8], p: &mut usize| -> Result<Vec<f32>, String> {
            let len = read_u32(d, p)? as usize;
            if *p + len * 4 > d.len() {
                return Err("eof f32 vec".to_string());
            }
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                v.push(read_f32(d, p)?);
            }
            Ok(v)
        };

        let mut rank_w = [0.0f32; 4];
        for slot in &mut rank_w {
            *slot = read_f32(&data, &mut pos)?;
        }

        let obs_len = read_u32(&data, &mut pos)? as usize;
        let mut obs_count = HashMap::with_capacity(obs_len);
        for _ in 0..obs_len {
            let k = read_str(&data, &mut pos)?;
            let v = read_u32(&data, &mut pos)?;
            obs_count.insert(k, v);
        }

        let conf_len = read_u32(&data, &mut pos)? as usize;
        let mut confirm = HashMap::with_capacity(conf_len);
        for _ in 0..conf_len {
            let k = read_str(&data, &mut pos)?;
            let v = read_u32(&data, &mut pos)?;
            confirm.insert(k, v);
        }

        let prev_len = read_u32(&data, &mut pos)? as usize;
        let mut prev_terms = Vec::with_capacity(prev_len);
        for _ in 0..prev_len {
            prev_terms.push(read_str(&data, &mut pos)?);
        }

        let pt_len = read_u32(&data, &mut pos)? as usize;
        let mut personal_tt = HashMap::with_capacity(pt_len);
        for _ in 0..pt_len {
            let k = read_str(&data, &mut pos)?;
            let vec = read_f32_vec(&data, &mut pos)?;
            personal_tt.insert(k, vec);
        }

        let rag_len = read_u32(&data, &mut pos)? as usize;
        let mut clusters: HashMap<String, Vec<crate::acoustic_rag::AcousticCluster>> =
            HashMap::with_capacity(rag_len);
        for _ in 0..rag_len {
            let k = read_str(&data, &mut pos)?;
            let n_entries = read_u32(&data, &mut pos)? as usize;
            let mut entries = Vec::with_capacity(n_entries);
            for _ in 0..n_entries {
                let term = read_str(&data, &mut pos)?;
                let weight = read_f32(&data, &mut pos)?;
                let vec = read_f32_vec(&data, &mut pos)?;
                entries.push(crate::acoustic_rag::AcousticCluster { term, vec, weight });
            }
            clusters.insert(k, entries);
        }

        let w0 = read_f32(&data, &mut pos)?;
        let g_w0 = read_f32(&data, &mut pos)?;
        let updates = read_u64(&data, &mut pos)?;
        let n_buckets = read_u32(&data, &mut pos)? as usize;
        let mut buckets = Vec::with_capacity(n_buckets);
        for _ in 0..n_buckets {
            let idx = read_u32(&data, &mut pos)?;
            let w_val = read_f32(&data, &mut pos)?;
            let gw_val = read_f32(&data, &mut pos)?;
            let v_vec = read_f32_vec(&data, &mut pos)?;
            let gv_vec = read_f32_vec(&data, &mut pos)?;
            buckets.push((idx, w_val, gw_val, v_vec, gv_vec));
        }

        self.rank_w = rank_w;
        self.obs_count = obs_count;
        self.confirm = confirm;
        self.prev_terms = prev_terms;
        self.personal_tt = personal_tt;
        self.acoustic_rag.clusters = clusters;
        self.fm = OnlineFMReranker::new(self.fm.num_buckets, self.fm.k_dim);
        self.fm.restore_state(w0, g_w0, updates, &buckets);
        Ok(())
    }

    /// Exports 2D-projected AcousticRAG + Personal Two-Tower memory map matching `AcousticRAGMapResponse`.
    pub fn rag_map_json(&self) -> String {
        use crate::json::{obj, JsonValue};

        // Aggregate per-term representative vector (mean of clusters, or personal_tt)
        let mut items: Vec<(String, Vec<f32>, usize)> = Vec::new();
        for (k, entries) in &self.acoustic_rag.clusters {
            if entries.is_empty() {
                continue;
            }
            let d = entries[0].vec.len();
            let mut mean = vec![0.0f32; d];
            let mut wsum = 0.0f32;
            for e in entries {
                if e.vec.len() == d {
                    for i in 0..d {
                        mean[i] += e.vec[i] * e.weight;
                    }
                    wsum += e.weight;
                }
            }
            if wsum > 0.0 {
                for x in &mut mean {
                    *x /= wsum;
                }
            }
            l2_normalize_in_place(&mut mean);
            let cnt = (*self.obs_count.get(k).unwrap_or(&(entries.len() as u32))) as usize;
            items.push((entries[0].term.clone(), mean, cnt.max(entries.len())));
        }
        items.sort_by(|a, b| a.0.cmp(&b.0));

        let n = items.len();
        if n == 0 {
            return obj(vec![
                ("nodes", JsonValue::Array(Vec::new())),
                ("edges", JsonValue::Array(Vec::new())),
                ("total_vectors", JsonValue::Number(0.0)),
            ])
            .to_string();
        }

        // Mean-center acoustic vectors to remove shared single-speaker anisotropy so only
        // genuine phonetic similarity remains (otherwise all words from the same speaker have raw cos > 0.5).
        let dim = items[0].1.len();
        let mut mean_vec = vec![0.0f32; dim];
        if n >= 2 {
            for (_, v, _) in &items {
                for (m, &val) in mean_vec.iter_mut().zip(v.iter()) {
                    *m += val;
                }
            }
            let inv_n = 1.0f32 / (n as f32);
            for m in &mut mean_vec {
                *m *= inv_n;
            }
        }
        let centered: Vec<Vec<f32>> = items
            .iter()
            .map(|(_, v, _)| {
                if n < 2 {
                    return v.clone();
                }
                let mut c: Vec<f32> = v.iter().zip(mean_vec.iter()).map(|(&a, &b)| a - b).collect();
                let norm = c.iter().map(|x| x * x).sum::<f32>().sqrt();
                if norm > 1e-6 {
                    for x in &mut c {
                        *x /= norm;
                    }
                    c
                } else {
                    v.clone()
                }
            })
            .collect();

        // Deterministic 2D random-orthogonal projection of centered vectors into [0.1, 0.9]
        let mut raw_xy: Vec<(f32, f32)> = Vec::with_capacity(n);
        for v in &centered {
            let mut sx = 0.0f32;
            let mut sy = 0.0f32;
            for (i, &val) in v.iter().enumerate() {
                let a = (i as f32) * 0.37 + 0.13;
                sx += val * a.cos();
                sy += val * a.sin();
            }
            raw_xy.push((sx, sy));
        }
        let min_x = raw_xy.iter().map(|p| p.0).fold(f32::INFINITY, f32::min);
        let max_x = raw_xy.iter().map(|p| p.0).fold(f32::NEG_INFINITY, f32::max);
        let min_y = raw_xy.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
        let max_y = raw_xy.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
        let span_x = (max_x - min_x).max(1e-5);
        let span_y = (max_y - min_y).max(1e-5);

        // Compute centered similarities and adaptively keep only sparse, genuinely related phonetic edges
        // using the distribution's upper tail (mean + 0.75 * std, min 0.25) and at most top-2 per node.
        let mut all_sims: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n);
        let mut pair_vals: Vec<f32> = Vec::new();
        for i in 0..n {
            let mut sims: Vec<(usize, f32)> = Vec::with_capacity(n.saturating_sub(1));
            for j in 0..n {
                if i == j {
                    continue;
                }
                let s_centered = dot(&centered[i], &centered[j]);
                sims.push((j, s_centered));
                if j > i {
                    pair_vals.push(s_centered);
                }
            }
            sims.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            all_sims.push(sims);
        }

        let adaptive_edge_cutoff: f32 = if pair_vals.is_empty() {
            0.35
        } else {
            let mean = pair_vals.iter().sum::<f32>() / (pair_vals.len() as f32);
            let var = pair_vals
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f32>()
                / (pair_vals.len() as f32);
            (mean + 0.75 * var.sqrt()).max(0.25)
        };

        let mut edge_pairs: std::collections::BTreeMap<(usize, usize), f32> =
            std::collections::BTreeMap::new();
        for (i, sims) in all_sims.iter().enumerate() {
            for &(j, sc) in sims.iter().take(2) {
                if sc >= adaptive_edge_cutoff {
                    let key = if i < j { (i, j) } else { (j, i) };
                    let display_sim = (0.5 + 0.5 * sc).clamp(0.0, 1.0);
                    edge_pairs
                        .entry(key)
                        .and_modify(|v| *v = v.max(display_sim))
                        .or_insert(display_sim);
                }
            }
        }

        let edges_json: Vec<JsonValue> = edge_pairs
            .into_iter()
            .map(|((i, j), sim)| {
                obj(vec![
                    ("from", JsonValue::Number(i as f64)),
                    ("to", JsonValue::Number(j as f64)),
                    ("similarity", JsonValue::Number(sim as f64)),
                ])
            })
            .collect();

        let mut nodes_json: Vec<JsonValue> = Vec::with_capacity(n);
        for i in 0..n {
            let (ref term_i, _, cnt_i) = items[i];
            let neighbors: Vec<JsonValue> = all_sims[i]
                .iter()
                .filter(|&&(_, sc)| sc >= 0.25)
                .take(3)
                .map(|&(j, sc)| {
                    let display_sim = (0.5 + 0.5 * sc).clamp(0.0, 1.0);
                    obj(vec![
                        ("term", JsonValue::String(items[j].0.clone())),
                        ("similarity", JsonValue::Number(display_sim as f64)),
                    ])
                })
                .collect();

            let x = if n == 1 {
                0.5
            } else {
                0.1 + 0.8 * ((raw_xy[i].0 - min_x) / span_x)
            };
            let y = if n == 1 {
                0.5
            } else {
                0.1 + 0.8 * ((raw_xy[i].1 - min_y) / span_y)
            };

            nodes_json.push(obj(vec![
                ("id", JsonValue::Number(i as f64)),
                ("term", JsonValue::String(term_i.clone())),
                ("language", JsonValue::String("Korean".to_string())),
                ("app_bundle", JsonValue::String(String::new())),
                ("count", JsonValue::Number(cnt_i as f64)),
                ("is_correction", JsonValue::Bool(true)),
                ("x", JsonValue::Number(x as f64)),
                ("y", JsonValue::Number(y as f64)),
                ("neighbors", JsonValue::Array(neighbors)),
            ]));
        }

        obj(vec![
            ("nodes", JsonValue::Array(nodes_json)),
            ("edges", JsonValue::Array(edges_json)),
            ("total_vectors", JsonValue::Number(self.acoustic_rag.total_vectors() as f64)),
        ])
        .to_string()
    }

    /// Dreaming Phase 1 (Episodic Hygiene):
    /// Gently decays stale cluster weights, prunes ultra-low-weight noise clusters while
    /// preserving confirmed terms (`confirm >= 2`), runs global K=3 K-means consolidation,
    /// and applies a soft elastic phoneme tether on `personal_tt` to prevent long-term drift.
    pub fn dream_consolidate(&mut self, decay: f32, min_weight: f32) -> (usize, usize) {
        let d = decay.clamp(0.75, 0.995);
        let floor = min_weight.clamp(0.05, 1.0);
        let mut pruned = 0usize;

        let keys: Vec<String> = self.acoustic_rag.clusters.keys().cloned().collect();
        for k in keys {
            let confirmed = *self.confirm.get(&k).unwrap_or(&0);
            if let Some(entries) = self.acoustic_rag.clusters.get_mut(&k) {
                for ent in entries.iter_mut() {
                    ent.weight *= d;
                }
                if confirmed < 2 {
                    let before = entries.len();
                    entries.retain(|e| e.weight >= floor);
                    pruned += before.saturating_sub(entries.len());
                } else if entries.len() > 1 {
                    let before = entries.len();
                    entries.retain(|e| e.weight >= floor * 0.5);
                    if entries.is_empty() {
                        // Should never happen when confirmed >= 2, but keep safe
                    }
                    pruned += before.saturating_sub(entries.len());
                }
            }
            if self.acoustic_rag.clusters.get(&k).is_some_and(|v| v.is_empty()) {
                self.acoustic_rag.clusters.remove(&k);
            }
        }

        self.acoustic_rag.consolidate(3);

        if let Some(tt) = self.two_tower.as_mut() {
            for (k, vec) in self.personal_tt.iter_mut() {
                let std_v = tt.encode_term(k);
                if std_v.len() == vec.len() {
                    for i in 0..vec.len() {
                        vec[i] = 0.96 * vec[i] + 0.04 * std_v[i];
                    }
                    l2_normalize_in_place(vec);
                }
            }
        }

        (pruned, self.acoustic_rag.total_vectors())
    }
}

/// Strip common Korean trailing particles from a token to compare stem phonetically.
fn split_ko_particle(token: &str) -> (&str, &str) {
    const PARTICLES: &[&str] = &[
        "에서는", "으로는", "이라고", "에서도", "으로", "에서", "에게", "한테", "부터", "까지",
        "처럼", "보다", "이랑", "하고", "은", "는", "이", "가", "을", "를", "의", "에", "로",
        "도", "만", "와", "과", "야",
    ];
    for p in PARTICLES {
        if let Some(stem) = token.strip_suffix(p) {
            if stem.chars().count() >= 2 {
                return (stem, p);
            }
        }
    }
    (token, "")
}

/// Audio-Phonetic Dual-Verified Post-Rescue:
/// Only replaces a Korean/split loanword span when:
///   1. Candidate term was ALREADY matched acoustically by Two-Tower / AcousticRAG, AND
///   2. `cross_script_similarity(spoken_span, candidate) >= 0.72`.
pub fn audio_verified_post_rescue(text: &str, audio_hits: &[String], min_sim: f32) -> (String, usize) {
    if text.trim().is_empty() || audio_hits.is_empty() {
        return (text.to_string(), 0);
    }
    let text_low = text.to_lowercase();
    let candidates: Vec<&String> = audio_hits
        .iter()
        .filter(|h| !h.trim().is_empty() && !text_low.contains(&h.to_lowercase()))
        .collect();
    if candidates.is_empty() {
        return (text.to_string(), 0);
    }

    let tokens: Vec<&str> = text.split_whitespace().collect();
    if tokens.is_empty() {
        return (text.to_string(), 0);
    }

    let mut out_tokens: Vec<String> = Vec::with_capacity(tokens.len());
    let mut rescued = 0usize;
    let mut i = 0usize;

    while i < tokens.len() {
        // 1. Check 2-word split loanword span first (e.g. "파이 토치" -> "PyTorch")
        let mut matched_two = false;
        if i + 1 < tokens.len() {
            let t1 = tokens[i];
            let (t2_stem, t2_part) = split_ko_particle(tokens[i + 1]);
            let merged = format!("{t1}{t2_stem}");
            let mut best_cand: Option<&str> = None;
            let mut best_sim = min_sim;
            for c in &candidates {
                let sim = phonetic_dual_sim(&merged, c);
                if sim >= best_sim {
                    best_sim = sim;
                    best_cand = Some(c.as_str());
                }
            }
            if let Some(c) = best_cand {
                out_tokens.push(format!("{c}{t2_part}"));
                rescued += 1;
                i += 2;
                matched_two = true;
            }
        }
        if matched_two {
            continue;
        }

        // 2. Check 1-word span (e.g. "파이토치를" -> "PyTorch를")
        let tok = tokens[i];
        let trimmed = tok.trim_end_matches(|c: char| matches!(c, '.' | ',' | '?' | '!' | ';'));
        let punct = &tok[trimmed.len()..];
        let (stem, part) = split_ko_particle(trimmed);

        let mut best_cand: Option<&str> = None;
        let mut best_sim = min_sim;
        if stem.chars().count() >= 2 {
            for c in &candidates {
                let sim = phonetic_dual_sim(stem, c);
                if sim >= best_sim {
                    best_sim = sim;
                    best_cand = Some(c.as_str());
                }
            }
        }
        if let Some(c) = best_cand {
            out_tokens.push(format!("{c}{part}{punct}"));
            rescued += 1;
        } else {
            out_tokens.push(tok.to_string());
        }
        i += 1;
    }

    (out_tokens.join(" "), rescued)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn post_rescue_replaces_phonetic_loanword_and_preserves_particle() {
        let hits = vec!["React".to_string(), "TypeScript".to_string(), "Supabase".to_string()];
        let (out, n) = audio_verified_post_rescue("오늘 리액트를 설치했어.", &hits, 0.72);
        assert_eq!(n, 1);
        assert_eq!(out, "오늘 React를 설치했어.");

        // 2-word split loanword span ("타입 스크립트를" -> "TypeScript를")
        let (out2, n2) = audio_verified_post_rescue("타입 스크립트를 쓰고 있어.", &hits, 0.72);
        assert_eq!(n2, 1);
        assert_eq!(out2, "TypeScript를 쓰고 있어.");

        // 2-word split loanword span ("수파 베이스로" -> "Supabase로")
        let (out3, n3) = audio_verified_post_rescue("수파 베이스로 512MB 배포할게요.", &hits, 0.72);
        assert_eq!(n3, 1, "expected Supabase rescue, got: {out3}");
        assert_eq!(out3, "Supabase로 512MB 배포할게요.");

        // Non-matching Korean sentence must have 0 false positives
        let (clean_out, clean_n) =
            audio_verified_post_rescue("오늘 저녁 약속은 다음 주로 미루자.", &hits, 0.72);
        assert_eq!(clean_n, 0);
        assert_eq!(clean_out, "오늘 저녁 약속은 다음 주로 미루자.");
    }

    #[test]
    fn contrastive_push_respects_guardrails_and_attenuates() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../training/idiolect-asr/checkpoints/qwen_two_tower_v0.3.npz");
        if !p.exists() {
            return;
        }
        let mut h = PersonalHarness::new();
        h.load_two_tower_npz(&p).expect("load npz");

        // Dummy 12x1024 audio features
        let af = vec![0.05f32; 12 * 1024];
        // Guardrail: reject >2 words
        assert!(!h.push_away_misheard_prototype(&af, 12, 1024, "긴 문장 단위 수정", "티모"));
        // Guardrail: reject same term
        assert!(!h.push_away_misheard_prototype(&af, 12, 1024, "티모", "티모"));
        // Valid 2-char Korean correction
        assert!(h.push_away_misheard_prototype(&af, 12, 1024, "팀호", "티모"));
        assert!(h.personal_tt.contains_key("팀호"));
    }

    #[test]
    fn state_save_load_roundtrip_and_rag_map() {
        let mut h = PersonalHarness::new();
        let af = vec![0.12f32; 16 * 1024];
        h.learn(
            &af,
            16,
            1024,
            "Supabase 정책 확인해줘",
            &["Supabase".to_string()],
            true,
            "수파베이스",
            "com.microsoft.VSCode",
            "Korean",
        );
        assert_eq!(h.acoustic_rag.total_vectors(), 1);
        assert!(h.fm.updates >= 1);

        let tmp_path = std::env::temp_dir().join("idiolect_harness_roundtrip_test.bin");
        h.save_state(&tmp_path).expect("save_state");

        let mut h2 = PersonalHarness::new();
        h2.load_state(&tmp_path).expect("load_state");
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(h2.acoustic_rag.total_vectors(), 1);
        assert_eq!(h2.unique_term_count(), 1);
        assert_eq!(h2.fm.updates, h.fm.updates);
        let map_json = h2.rag_map_json();
        assert!(map_json.contains("Supabase"));
        assert!(map_json.contains("\"total_vectors\":1"));

        h2.clear_memory();
        assert_eq!(h2.acoustic_rag.total_vectors(), 0);
        assert_eq!(h2.unique_term_count(), 0);
    }

    #[test]
    fn dream_consolidate_decays_noise_while_preserving_confirmed_terms() {
        let mut h = PersonalHarness::new();
        h.acoustic_rag.add_vector("NoiseTerm", vec![1.0, 0.0, 0.0, 0.0], 0.25);
        h.acoustic_rag.add_vector("Supabase", vec![0.0, 1.0, 0.0, 0.0], 2.0);
        h.confirm.insert("supabase".to_string(), 3);

        let (pruned, remaining) = h.dream_consolidate(0.90, 0.25);
        assert_eq!(pruned, 1);
        assert_eq!(remaining, 1);
        assert!(!h.acoustic_rag.clusters.contains_key("noiseterm"));
        assert!(h.acoustic_rag.clusters.contains_key("supabase"));
    }
}
