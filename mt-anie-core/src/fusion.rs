//! Reciprocal Rank Fusion (RRF) interface for combining MT-ANIE
//! ranking with external rankings (for example a RAG retriever).
//!
//! Fusion is a pure deterministic function of the input rankings:
//! score(id) = sum over rankings of 1 / (k + rank), rank starting
//! at 1. Ties break by first appearance, then by id, so the same
//! inputs always produce the same output. No external system is
//! contacted and no evidence body is altered.

/// One fused hit: the id, its RRF score, and which input rankings
/// (by index) contained it.
#[derive(Debug, Clone, PartialEq)]
pub struct FusedHit {
    id: String,
    score: f64,
    sources: Vec<usize>,
}

impl FusedHit {
    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn score(&self) -> f64 {
        self.score
    }
    pub fn sources(&self) -> &[usize] {
        &self.sources
    }
}

/// Standard RRF constant used when callers do not choose one.
pub const RRF_DEFAULT_K: f64 = 60.0;

/// Fuse rankings of ids. Duplicate ids inside one ranking count
/// once, at their best rank. `k` must be positive; non-positive or
/// non-finite `k` falls back to [`RRF_DEFAULT_K`].
pub fn rrf_fuse(rankings: &[&[&str]], k: f64) -> Vec<FusedHit> {
    let k = if k.is_finite() && k > 0.0 {
        k
    } else {
        RRF_DEFAULT_K
    };
    let mut order: Vec<String> = Vec::new();
    let mut scores: std::collections::HashMap<String, (f64, Vec<usize>)> =
        std::collections::HashMap::new();
    for (source, ranking) in rankings.iter().enumerate() {
        let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for (i, id) in ranking.iter().enumerate() {
            if !seen.insert(id) {
                continue;
            }
            let entry = scores.entry((*id).to_string()).or_insert_with(|| {
                order.push((*id).to_string());
                (0.0, Vec::new())
            });
            entry.0 += 1.0 / (k + (i as f64 + 1.0));
            entry.1.push(source);
        }
    }
    let mut hits: Vec<FusedHit> = order
        .into_iter()
        .map(|id| {
            let (score, sources) = scores.remove(&id).unwrap();
            FusedHit { id, score, sources }
        })
        .collect();
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.id.cmp(&b.id))
    });
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_rewards_agreement_and_is_deterministic() {
        let a = ["x", "y", "z"];
        let b = ["y", "x", "w"];
        let hits = rrf_fuse(&[&a, &b], RRF_DEFAULT_K);
        // x and y tie on score; id order breaks the tie.
        assert_eq!(hits[0].id(), "x");
        assert_eq!(hits[1].id(), "y");
        assert_eq!(hits[0].sources(), &[0, 1]);
        assert_eq!(hits, rrf_fuse(&[&a, &b], RRF_DEFAULT_K));
    }

    #[test]
    fn rrf_duplicates_count_once_and_bad_k_falls_back() {
        let a = ["x", "x", "x"];
        let hits = rrf_fuse(&[&a], f64::NAN);
        assert_eq!(hits.len(), 1);
        assert!((hits[0].score() - 1.0 / 61.0).abs() < 1e-12);
    }
}
