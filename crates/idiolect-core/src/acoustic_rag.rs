//! Acoustic RAG Memory with Zero Hard-Drop Online K-Means Consolidation (`K = 3`).
//!
//! Stores L2-normalized term-aligned audio vectors and retrieves matching terms via
//! sliding-window cosine similarity. Instead of discarding non-standard user pronunciations
//! with magic outlier cutoffs, `consolidate()` merges only the closest pair within each
//! term once it exceeds `max_clusters_per_term` (preserving multi-accent sub-clusters).

use std::collections::HashMap;

use crate::two_tower::{dot, extract_audio_windows, l2_normalize_in_place};

#[derive(Debug, Clone)]
pub struct AcousticCluster {
    pub term: String,
    pub vec: Vec<f32>,
    pub weight: f32,
}

#[derive(Debug, Default, Clone)]
pub struct AcousticRAG {
    /// Keyed by lowercased term -> up to `max_clusters_per_term` L2-normalized centroids.
    pub clusters: HashMap<String, Vec<AcousticCluster>>,
}

impl AcousticRAG {
    pub fn new() -> Self {
        Self {
            clusters: HashMap::new(),
        }
    }

    pub fn total_vectors(&self) -> usize {
        self.clusters.values().map(|v| v.len()).sum()
    }

    pub fn add_vector(&mut self, term: &str, mut vec: Vec<f32>, weight: f32) {
        let clean = term.trim();
        if clean.is_empty() || vec.is_empty() {
            return;
        }
        l2_normalize_in_place(&mut vec);
        let key = clean.to_lowercase();
        self.clusters.entry(key).or_default().push(AcousticCluster {
            term: clean.to_string(),
            vec,
            weight: weight.max(0.1),
        });
    }

    /// Zero Hard-Drop online K-means greedy closest-pair weighted merge.
    pub fn consolidate(&mut self, max_clusters_per_term: usize) {
        let k_max = max_clusters_per_term.max(1);
        for entries in self.clusters.values_mut() {
            while entries.len() > k_max {
                let mut best_i = 0usize;
                let mut best_j = 1usize;
                let mut best_sim = f32::NEG_INFINITY;
                for i in 0..entries.len() {
                    for j in (i + 1)..entries.len() {
                        let s = dot(&entries[i].vec, &entries[j].vec);
                        if s > best_sim {
                            best_sim = s;
                            best_i = i;
                            best_j = j;
                        }
                    }
                }
                let removed = entries.remove(best_j);
                let target = &mut entries[best_i];
                let w1 = target.weight;
                let w2 = removed.weight;
                let w_sum = w1 + w2;
                let d = target.vec.len().min(removed.vec.len());
                for idx in 0..d {
                    target.vec[idx] = (target.vec[idx] * w1 + removed.vec[idx] * w2) / w_sum;
                }
                l2_normalize_in_place(&mut target.vec);
                target.weight = w_sum;
            }
        }
    }

    /// Query all stored acoustic clusters against sliding audio windows `[T, D]`.
    pub fn query_windows(
        &self,
        af: &[f32],
        t: usize,
        d: usize,
        top_k: usize,
        min_sim: f32,
    ) -> Vec<(String, f32)> {
        if self.clusters.is_empty() || t == 0 || d == 0 {
            return Vec::new();
        }
        let wins = extract_audio_windows(af, t, d, 6, 3);
        if wins.is_empty() {
            return Vec::new();
        }
        let mut results: Vec<(String, f32)> = Vec::new();
        for entries in self.clusters.values() {
            let mut best = 0.0f32;
            let mut display = "";
            for ent in entries {
                if ent.vec.len() != d {
                    continue;
                }
                display = &ent.term;
                for w in &wins {
                    let s = dot(w, &ent.vec);
                    if s > best {
                        best = s;
                    }
                }
            }
            if !display.is_empty() && best >= min_sim {
                results.push((display.to_string(), best));
            }
        }
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(top_k);
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consolidates_without_hard_drop_preserving_distinct_accents() {
        let mut rag = AcousticRAG::new();
        // 3 samples near [1, 0, 0, 0] + 1 distinct accent near [0, 1, 0, 0] + 1 near [0, 0, 1, 0]
        rag.add_vector("PyTorch", vec![1.0, 0.05, 0.0, 0.0], 1.0);
        rag.add_vector("PyTorch", vec![0.98, 0.10, 0.0, 0.0], 1.0);
        rag.add_vector("PyTorch", vec![0.99, 0.02, 0.0, 0.0], 1.0);
        rag.add_vector("PyTorch", vec![0.0, 1.0, 0.0, 0.0], 1.0);
        rag.add_vector("PyTorch", vec![0.0, 0.0, 1.0, 0.0], 1.0);
        assert_eq!(rag.total_vectors(), 5);

        rag.consolidate(3);
        assert_eq!(rag.total_vectors(), 3);
        // The 3 similar vectors should have merged into weight ~3.0 while distinct accents survived
        let entries = rag.clusters.get("pytorch").unwrap();
        let max_w = entries.iter().map(|e| e.weight).fold(0.0f32, f32::max);
        assert!((max_w - 3.0).abs() < 1e-4, "expected merged cluster weight 3.0, got {max_w}");
    }
}
