//! Pure-Rust Zero-Dependency Audio-Text Two-Tower Retriever (`qwen_two_tower_v0.3.npz`).
//!
//! Directly parses uncompressed `.npz` (ZIP STORED + NumPy `.npy` v1/v2, f16/f32)
//! without any external crate dependency, projects audio windows `[T, D]` and UPA
//! phoneme strings into a shared 128-dim L2-normalized pronunciation space, and
//! runs multiscale retrieval (`wins = [4, 6, 9]`) with Z-score distribution peak guard.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

const UPA_CHARS: &str = " abcdefghijklmnopqrstuvwxyz0123456789'-";

fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x3ff) as u32;

    let f_bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // Subnormal
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            (sign << 31) | ((e as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

#[derive(Debug, Clone)]
struct NpyArray {
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn parse_npy(buf: &[u8]) -> Result<NpyArray, String> {
    if buf.len() < 10 || &buf[0..6] != b"\x93NUMPY" {
        return Err("Invalid NPY magic".to_string());
    }
    let major = buf[6];
    let (hdr_len, hdr_start) = if major == 1 {
        let len = u16::from_le_bytes([buf[8], buf[9]]) as usize;
        (len, 10usize)
    } else {
        if buf.len() < 12 {
            return Err("Truncated NPY v2 header".to_string());
        }
        let len = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
        (len, 12usize)
    };
    let data_start = hdr_start + hdr_len;
    if data_start > buf.len() {
        return Err("NPY header exceeds buffer".to_string());
    }
    let header = std::str::from_utf8(&buf[hdr_start..data_start])
        .map_err(|_| "Invalid UTF-8 in NPY header".to_string())?;

    let is_f16 = header.contains("<f2") || header.contains("|f2");
    let is_f32 = header.contains("<f4") || header.contains("|f4");
    if !is_f16 && !is_f32 {
        return Err(format!("Unsupported NPY dtype in header: {header}"));
    }

    // Parse 'shape': (d0, d1, ...)
    let shape_pos = header
        .find("'shape'")
        .or_else(|| header.find("\"shape\""))
        .ok_or_else(|| "Missing shape in NPY header".to_string())?;
    let paren_open = header[shape_pos..]
        .find('(')
        .ok_or_else(|| "Missing '(' in NPY shape".to_string())?
        + shape_pos;
    let paren_close = header[paren_open..]
        .find(')')
        .ok_or_else(|| "Missing ')' in NPY shape".to_string())?
        + paren_open;
    let shape_str = &header[paren_open + 1..paren_close];
    let mut shape = Vec::new();
    for part in shape_str.split(',') {
        let p = part.trim();
        if !p.is_empty() {
            let v = p
                .parse::<usize>()
                .map_err(|_| format!("Bad shape dim '{p}'"))?;
            shape.push(v);
        }
    }
    let numel: usize = shape.iter().product::<usize>().max(1);
    let raw = &buf[data_start..];
    let mut data = Vec::with_capacity(numel);
    if is_f16 {
        if raw.len() < numel * 2 {
            return Err("Truncated f16 NPY data".to_string());
        }
        for i in 0..numel {
            let bits = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
            data.push(f16_to_f32(bits));
        }
    } else {
        if raw.len() < numel * 4 {
            return Err("Truncated f32 NPY data".to_string());
        }
        for i in 0..numel {
            let v = f32::from_le_bytes([
                raw[i * 4],
                raw[i * 4 + 1],
                raw[i * 4 + 2],
                raw[i * 4 + 3],
            ]);
            data.push(v);
        }
    }
    Ok(NpyArray { shape, data })
}

/// Zero-dependency reader for uncompressed (`STORED`) `.npz` archives via ZIP Central Directory.
fn read_uncompressed_npz(path: &Path) -> Result<HashMap<String, NpyArray>, String> {
    let bytes = fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    // Find End of Central Directory (EOCD, signature 0x06054b50) scanning backwards
    if bytes.len() < 22 {
        return Err("File too small to be NPZ".to_string());
    }
    let search_start = bytes.len().saturating_sub(65557);
    let mut eocd_pos = None;
    for i in (search_start..=bytes.len() - 22).rev() {
        if bytes[i] == 0x50 && bytes[i + 1] == 0x4b && bytes[i + 2] == 0x05 && bytes[i + 3] == 0x06 {
            eocd_pos = Some(i);
            break;
        }
    }
    let eocd = eocd_pos.ok_or_else(|| "Missing ZIP EOCD in NPZ".to_string())?;
    let cd_count = u16::from_le_bytes([bytes[eocd + 10], bytes[eocd + 11]]) as usize;
    let cd_offset = u32::from_le_bytes([
        bytes[eocd + 16],
        bytes[eocd + 17],
        bytes[eocd + 18],
        bytes[eocd + 19],
    ]) as usize;

    let mut out = HashMap::new();
    let mut pos = cd_offset;
    for _ in 0..cd_count {
        if pos + 46 > bytes.len() {
            return Err("Truncated ZIP central directory".to_string());
        }
        let sig = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        if sig != 0x02014b50 {
            return Err("Invalid ZIP central directory signature".to_string());
        }
        let method = u16::from_le_bytes([bytes[pos + 10], bytes[pos + 11]]);
        let comp_size = u32::from_le_bytes([
            bytes[pos + 20],
            bytes[pos + 21],
            bytes[pos + 22],
            bytes[pos + 23],
        ]) as usize;
        let name_len = u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]) as usize;
        let extra_len = u16::from_le_bytes([bytes[pos + 30], bytes[pos + 31]]) as usize;
        let comment_len = u16::from_le_bytes([bytes[pos + 32], bytes[pos + 33]]) as usize;
        let local_off = u32::from_le_bytes([
            bytes[pos + 42],
            bytes[pos + 43],
            bytes[pos + 44],
            bytes[pos + 45],
        ]) as usize;

        if method != 0 {
            return Err(format!("Unsupported compressed NPZ entry (method={method})"));
        }
        let name = std::str::from_utf8(&bytes[pos + 46..pos + 46 + name_len])
            .unwrap_or("")
            .trim_end_matches(".npy")
            .to_string();

        // Read local header to compute exact payload offset
        if local_off + 30 > bytes.len() {
            return Err("Truncated local ZIP header".to_string());
        }
        let l_name_len = u16::from_le_bytes([bytes[local_off + 26], bytes[local_off + 27]]) as usize;
        let l_extra_len = u16::from_le_bytes([bytes[local_off + 28], bytes[local_off + 29]]) as usize;
        let data_start = local_off + 30 + l_name_len + l_extra_len;
        let data_end = data_start + comp_size;
        if data_end > bytes.len() {
            return Err("Corrupt NPZ payload bounds".to_string());
        }
        let arr = parse_npy(&bytes[data_start..data_end])?;
        out.insert(name, arr);

        pos += 46 + name_len + extra_len + comment_len;
    }
    if out.is_empty() {
        return Err("No NPY tensors found in NPZ".to_string());
    }
    Ok(out)
}

#[inline]
fn silu(x: f32) -> f32 {
    let xc = x.clamp(-20.0, 20.0);
    x / (1.0 + (-xc).exp())
}

#[inline]
pub fn l2_normalize_in_place(v: &mut [f32]) {
    let mut sq = 0.0f32;
    for &x in v.iter() {
        sq += x * x;
    }
    let norm = sq.sqrt().max(1e-8);
    let inv = 1.0 / norm;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = 0.0f32;
    for i in 0..n {
        acc += a[i] * b[i];
    }
    acc
}

/// Convert KO/EN/JA/ZH term into compact ASCII UPA phoneme string matching Python `to_phonemes`.
pub fn to_upa_phonemes(term: &str) -> String {
    const CHO: [&str; 19] = [
        "g", "k", "n", "d", "t", "r", "m", "b", "p", "s", "s", "", "j", "ch", "ch", "k", "t", "p",
        "h",
    ];
    const JUNG: [&str; 21] = [
        "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo",
        "we", "wi", "yu", "eu", "ui", "i",
    ];
    const JONG: [&str; 28] = [
        "", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "p", "l", "l", "p", "l", "m", "p",
        "p", "t", "t", "ng", "t", "t", "k", "t", "p", "t",
    ];

    let mut out = String::with_capacity(term.len() * 2);
    for ch in term.trim().chars() {
        let cp = ch as u32;
        if (0xAC00..=0xD7A3).contains(&cp) {
            let idx = (cp - 0xAC00) as usize;
            let c = idx / 588;
            let j = (idx % 588) / 28;
            let f = idx % 28;
            out.push_str(CHO[c]);
            out.push_str(JUNG[j]);
            out.push_str(JONG[f]);
        } else if ch.is_ascii_alphanumeric() || ch == ' ' || ch == '\'' || ch == '-' {
            out.push(ch.to_ascii_lowercase());
        } else if ch.is_whitespace() {
            out.push(' ');
        }
    }
    let trimmed = out.trim();
    if trimmed.is_empty() {
        term.trim().to_ascii_lowercase()
    } else {
        trimmed.to_string()
    }
}

pub fn encode_upa_ids(term: &str, max_len: usize) -> Vec<usize> {
    let ph = to_upa_phonemes(term);
    let unk_id = UPA_CHARS.len() + 1;
    let mut ids = Vec::with_capacity(ph.len().min(max_len));
    for ch in ph.chars().take(max_len) {
        let id = UPA_CHARS
            .find(ch)
            .map(|i| i + 1)
            .unwrap_or(unk_id);
        ids.push(id);
    }
    if ids.is_empty() {
        ids.push(unk_id);
    }
    ids
}

/// Extract L2-normalized mean-pooled sliding windows `[M, D]` from flat `[T, D]` audio features.
pub fn extract_audio_windows(af: &[f32], t: usize, d: usize, win: usize, stride: usize) -> Vec<Vec<f32>> {
    if t == 0 || d == 0 || af.len() < t * d {
        return Vec::new();
    }
    let mut windows = Vec::new();
    if t <= win {
        let mut v = vec![0.0f32; d];
        let inv = 1.0 / (t as f32);
        for ti in 0..t {
            let row = &af[ti * d..(ti + 1) * d];
            for j in 0..d {
                v[j] += row[j] * inv;
            }
        }
        l2_normalize_in_place(&mut v);
        windows.push(v);
        return windows;
    }

    let step = stride.max(1);
    let mut start = 0usize;
    while start + win <= t {
        let mut v = vec![0.0f32; d];
        let inv = 1.0 / (win as f32);
        for ti in start..start + win {
            let row = &af[ti * d..(ti + 1) * d];
            for j in 0..d {
                v[j] += row[j] * inv;
            }
        }
        l2_normalize_in_place(&mut v);
        windows.push(v);
        start += step;
    }
    // Include tail window if not aligned
    if start < t && (t - win) > 0 && (windows.is_empty() || (t - win) != start - step) {
        let mut v = vec![0.0f32; d];
        let inv = 1.0 / (win as f32);
        for ti in (t - win)..t {
            let row = &af[ti * d..(ti + 1) * d];
            for j in 0..d {
                v[j] += row[j] * inv;
            }
        }
        l2_normalize_in_place(&mut v);
        windows.push(v);
    }
    windows
}

/// Syllable-proportional variable audio slicing for a target term within an utterance.
pub fn extract_term_audio_vector(
    af: &[f32],
    t: usize,
    d: usize,
    term: &str,
    full_text: &str,
) -> Option<Vec<f32>> {
    if t == 0 || d == 0 || af.len() < t * d {
        return None;
    }
    let clean_text = full_text.trim();
    let clean_term = term.trim();
    if clean_text.is_empty() || clean_term.is_empty() {
        return None;
    }

    // Estimate character position ratio in utterance
    let text_low = clean_text.to_lowercase();
    let term_low = clean_term.to_lowercase();
    let total_chars = text_low.chars().count().max(1);
    let term_chars = term_low.chars().count().max(1);

    let (start_f, end_f) = if let Some(byte_pos) = text_low.find(&term_low) {
        let char_pos = text_low[..byte_pos].chars().count();
        let s_ratio = (char_pos as f32) / (total_chars as f32);
        let e_ratio = ((char_pos + term_chars) as f32) / (total_chars as f32);
        let s = ((s_ratio * t as f32).floor() as usize).min(t.saturating_sub(1));
        let e = ((e_ratio * t as f32).ceil() as usize).clamp(s + 1, t);
        (s, e)
    } else {
        // Fallback: proportional middle slice
        let span = ((term_chars as f32 / total_chars as f32) * t as f32).round() as usize;
        let span = span.clamp(3, t);
        let s = (t - span) / 2;
        (s, s + span)
    };

    let len = (end_f - start_f).max(1);
    let inv = 1.0 / (len as f32);
    let mut v = vec![0.0f32; d];
    for ti in start_f..end_f {
        let row = &af[ti * d..(ti + 1) * d];
        for j in 0..d {
            v[j] += row[j] * inv;
        }
    }
    l2_normalize_in_place(&mut v);
    Some(v)
}

#[derive(Debug, Clone)]
pub struct AudioTextTwoTower {
    pub audio_dim: usize,
    pub hidden_dim: usize,
    pub embed_dim: usize,
    pub vocab_size: usize,
    pub emb_dim: usize,
    pub conv_out: usize,
    pub conv_k: usize,

    a_w1: Vec<f32>, // [audio_dim, hidden_dim]
    a_b1: Vec<f32>, // [hidden_dim]
    a_w2: Vec<f32>, // [hidden_dim, embed_dim]
    a_b2: Vec<f32>, // [embed_dim]

    t_emb: Vec<f32>,    // [vocab_size, emb_dim]
    t_conv_w: Vec<f32>, // [conv_out, conv_k, emb_dim]
    t_conv_b: Vec<f32>, // [conv_out]
    t_proj_w: Vec<f32>, // [2 * conv_out, embed_dim]
    t_proj_b: Vec<f32>, // [embed_dim]

    term_cache: HashMap<String, Vec<f32>>,
}

impl AudioTextTwoTower {
    pub fn load_npz(path: &Path) -> Result<Self, String> {
        let mut tensors = read_uncompressed_npz(path)?;
        let mut take = |name: &str| -> Result<NpyArray, String> {
            tensors
                .remove(name)
                .ok_or_else(|| format!("Missing tensor '{name}' in Two-Tower NPZ"))
        };

        let a_w1 = take("a_w1")?;
        let a_b1 = take("a_b1")?;
        let a_w2 = take("a_w2")?;
        let a_b2 = take("a_b2")?;
        let t_emb = take("t_emb")?;
        let t_conv_w = take("t_conv_w")?;
        let t_conv_b = take("t_conv_b")?;
        let t_proj_w = take("t_proj_w")?;
        let t_proj_b = take("t_proj_b")?;

        if a_w1.shape.len() != 2 || a_w2.shape.len() != 2 || t_conv_w.shape.len() != 3 {
            return Err("Unexpected tensor ranks in Two-Tower NPZ".to_string());
        }

        Ok(Self {
            audio_dim: a_w1.shape[0],
            hidden_dim: a_w1.shape[1],
            embed_dim: a_w2.shape[1],
            vocab_size: t_emb.shape[0],
            emb_dim: t_emb.shape[1],
            conv_out: t_conv_w.shape[0],
            conv_k: t_conv_w.shape[1],
            a_w1: a_w1.data,
            a_b1: a_b1.data,
            a_w2: a_w2.data,
            a_b2: a_b2.data,
            t_emb: t_emb.data,
            t_conv_w: t_conv_w.data,
            t_conv_b: t_conv_b.data,
            t_proj_w: t_proj_w.data,
            t_proj_b: t_proj_b.data,
            term_cache: HashMap::new(),
        })
    }

    pub fn encode_audio_windows(
        &self,
        af: &[f32],
        t: usize,
        d: usize,
        win: usize,
        stride: usize,
    ) -> Vec<Vec<f32>> {
        if d != self.audio_dim {
            return Vec::new();
        }
        let wins = extract_audio_windows(af, t, d, win, stride);
        let mut out = Vec::with_capacity(wins.len());
        let mut h = vec![0.0f32; self.hidden_dim];
        for w in &wins {
            // h = silu(w @ a_w1 + a_b1)
            h.copy_from_slice(&self.a_b1);
            for i in 0..self.audio_dim {
                let wi = w[i];
                if wi == 0.0 {
                    continue;
                }
                let row = &self.a_w1[i * self.hidden_dim..(i + 1) * self.hidden_dim];
                for j in 0..self.hidden_dim {
                    h[j] += wi * row[j];
                }
            }
            for v in h.iter_mut() {
                *v = silu(*v);
            }
            // y = l2_norm(h @ a_w2 + a_b2)
            let mut y = self.a_b2.clone();
            for i in 0..self.hidden_dim {
                let hi = h[i];
                let row = &self.a_w2[i * self.embed_dim..(i + 1) * self.embed_dim];
                for j in 0..self.embed_dim {
                    y[j] += hi * row[j];
                }
            }
            l2_normalize_in_place(&mut y);
            out.push(y);
        }
        out
    }

    pub fn encode_term(&mut self, term: &str) -> Vec<f32> {
        let key = term.trim().to_lowercase();
        if let Some(cached) = self.term_cache.get(&key) {
            return cached.clone();
        }
        let ids = encode_upa_ids(term, 32);
        let seq_len = ids.len();
        let pad = self.conv_k / 2;

        // Conv1d(k=3, pad=1) + SiLU + Mean/Max pool
        let mut mean_pool = vec![0.0f32; self.conv_out];
        let mut max_pool = vec![f32::NEG_INFINITY; self.conv_out];
        let inv_l = 1.0 / (seq_len as f32);

        for pos in 0..seq_len {
            for c in 0..self.conv_out {
                let mut acc = self.t_conv_b[c];
                let c_off = c * self.conv_k * self.emb_dim;
                for k in 0..self.conv_k {
                    let src_i = pos as isize + k as isize - pad as isize;
                    if src_i < 0 || src_i >= seq_len as isize {
                        continue;
                    }
                    let tok_id = ids[src_i as usize].min(self.vocab_size - 1);
                    let emb_row = &self.t_emb[tok_id * self.emb_dim..(tok_id + 1) * self.emb_dim];
                    let w_row = &self.t_conv_w[c_off + k * self.emb_dim..c_off + (k + 1) * self.emb_dim];
                    for e in 0..self.emb_dim {
                        acc += emb_row[e] * w_row[e];
                    }
                }
                let act = silu(acc);
                mean_pool[c] += act * inv_l;
                if act > max_pool[c] {
                    max_pool[c] = act;
                }
            }
        }

        let mut pooled = Vec::with_capacity(self.conv_out * 2);
        pooled.extend_from_slice(&mean_pool);
        pooled.extend_from_slice(&max_pool);

        let mut out = self.t_proj_b.clone();
        for i in 0..pooled.len() {
            let pi = pooled[i];
            let row = &self.t_proj_w[i * self.embed_dim..(i + 1) * self.embed_dim];
            for j in 0..self.embed_dim {
                out[j] += pi * row[j];
            }
        }
        l2_normalize_in_place(&mut out);

        if self.term_cache.len() < 10_000 {
            self.term_cache.insert(key, out.clone());
        }
        out
    }

    /// Multiscale Two-Tower retrieval (`wins = [4, 6, 9]`) with optional Z-score distribution peak guard.
    pub fn multiscale_hits(
        &mut self,
        af: &[f32],
        t: usize,
        d: usize,
        pool_terms: &[String],
        personal_tt: &HashMap<String, Vec<f32>>,
        wins: &[usize],
        top_k: usize,
        use_zscore_guard: bool,
    ) -> Vec<(String, f32)> {
        if pool_terms.is_empty() || t == 0 || d != self.audio_dim {
            return Vec::new();
        }
        let mut q_all = Vec::new();
        for &w in wins {
            let stride = (w / 2).max(2);
            q_all.extend(self.encode_audio_windows(af, t, d, w, stride));
        }
        if q_all.is_empty() {
            return Vec::new();
        }

        let mut scored: Vec<(String, f32)> = Vec::with_capacity(pool_terms.len());
        for term in pool_terms {
            let key = term.trim().to_lowercase();
            let v = if let Some(pv) = personal_tt.get(&key) {
                pv.clone()
            } else {
                self.encode_term(term)
            };
            let mut best = 0.0f32;
            for q in &q_all {
                let s = dot(q, &v);
                if s > best {
                    best = s;
                }
            }
            scored.push((term.clone(), best));
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        if use_zscore_guard && scored.len() >= 4 {
            let top_s = scored[0].1;
            let mean: f32 = scored.iter().map(|x| x.1).sum::<f32>() / (scored.len() as f32);
            let var: f32 = scored
                .iter()
                .map(|x| {
                    let df = x.1 - mean;
                    df * df
                })
                .sum::<f32>()
                / (scored.len() as f32);
            let std = var.sqrt().max(1e-6);
            let z_top = (top_s - mean) / std;
            if top_s < 0.54 || z_top < 1.50 {
                return Vec::new();
            }
        }

        scored.truncate(top_k);
        scored
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_real_two_tower_v03_npz_and_encodes() {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../training/idiolect-asr/checkpoints/qwen_two_tower_v0.3.npz");
        if !p.exists() {
            return;
        }
        let mut tt = AudioTextTwoTower::load_npz(&p).expect("load v0.3 npz");
        assert_eq!(tt.audio_dim, 1024);
        assert_eq!(tt.embed_dim, 128);
        let v_ko = tt.encode_term("파이토치");
        let v_en = tt.encode_term("PyTorch");
        let v_diff = tt.encode_term("쿠버네티스");
        let sim_match = dot(&v_ko, &v_en);
        let sim_diff = dot(&v_ko, &v_diff);
        assert!(
            sim_match > sim_diff + 0.05,
            "expected PyTorch~파이토치 ({sim_match:.3}) > diff ({sim_diff:.3})"
        );
    }
}
