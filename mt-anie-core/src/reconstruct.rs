//! Mirrors reference-python/mt_anie/reconstruct.py, including insertion-order semantics
//! of Python dicts (selected records keep admission order).

use crate::attention::{apply_softmax, score_pool, AttentionScore};
use crate::storage::{fts_query, Storage};
use crate::types::{Mode, Query, Record, Result, SearchResult};
use std::collections::{HashMap, HashSet, VecDeque};

pub(crate) const MAX_GRAPH_RECORDS: usize = 128;
/// Bounded candidate pools for attention ranking, per conversation.
const ATTENTION_LEXICAL_POOL: i64 = 128;
const ATTENTION_RECENT_POOL: i64 = 256;

/// Insertion-ordered map seq -> Record (Python dict).
#[derive(Default)]
struct Ordered {
    order: Vec<i64>,
    map: HashMap<i64, Record>,
}

impl Ordered {
    fn contains(&self, seq: i64) -> bool {
        self.map.contains_key(&seq)
    }
    fn insert(&mut self, record: Record) {
        if !self.map.contains_key(&record.seq()) {
            self.order.push(record.seq());
        }
        self.map.insert(record.seq(), record);
    }
    fn values(&self) -> Vec<Record> {
        self.order.iter().map(|s| self.map[s].clone()).collect()
    }
    fn len(&self) -> usize {
        self.order.len()
    }
}

pub(crate) struct Reconstruction<'a> {
    store: &'a Storage,
    chats: Vec<(i64, String)>,
    query: &'a Query,
    memo: HashMap<String, Option<Record>>,
    attention_scores: HashMap<i64, AttentionScore>,
}

impl<'a> Reconstruction<'a> {
    pub(crate) fn new(store: &'a Storage, chats: Vec<(i64, String)>, query: &'a Query) -> Self {
        Self {
            store,
            chats,
            query,
            memo: HashMap::new(),
            attention_scores: HashMap::new(),
        }
    }

    fn resolve(&mut self, key: &str) -> Result<Option<Record>> {
        if !self.memo.contains_key(key) {
            let mut found = Vec::new();
            for (id, name) in &self.chats {
                if let Some(r) = self.store.head((*id, name), key, self.query)? {
                    found.push(r);
                }
            }
            let distinct: HashSet<(String, Vec<String>)> = found
                .iter()
                .map(|r| (r.evidence().body().to_string(), r.evidence().links().to_vec()))
                .collect();
            let resolved = if distinct.len() == 1 {
                found.into_iter().min_by_key(|r| r.seq())
            } else {
                None
            };
            self.memo.insert(key.to_string(), resolved);
        }
        Ok(self.memo[key].clone())
    }

    fn closure(&mut self, seed: &Record) -> Result<Option<Ordered>> {
        let mut pending: VecDeque<(Record, i64)> = VecDeque::new();
        pending.push_back((seed.clone(), 0));
        let mut found = Ordered::default();
        while let Some((item, level)) = pending.pop_front() {
            if found.contains(item.seq()) {
                continue;
            }
            if level > self.query.policy().hops() || found.len() >= MAX_GRAPH_RECORDS {
                return Ok(None);
            }
            let links = item.evidence().links().to_vec();
            found.insert(item);
            for key in &links {
                match self.resolve(key)? {
                    None => return Ok(None),
                    Some(dep) => {
                        if !found.contains(dep.seq()) {
                            pending.push_back((dep, level + 1));
                        }
                    }
                }
            }
        }
        Ok(Some(found))
    }

    fn seeds(&mut self) -> Result<Vec<Record>> {
        let q = self.query;
        if matches!(q.policy().mode(), Mode::Attention | Mode::Spreading) {
            return self.attention_seeds();
        }
        let expression = fts_query(q.text());
        let mut rows: Vec<(f64, Record)> = Vec::new();
        for (id, name) in &self.chats {
            if q.policy().mode() == Mode::Recent {
                rows.extend(self.store.recent((*id, name), q)?);
            } else {
                rows.extend(self.store.lexical((*id, name), q, &expression)?);
            }
        }
        // Python sorted(rows, key=lambda p: (p[0], -p[1].seq)) — stable.
        rows.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.1.seq().cmp(&a.1.seq()))
        });
        Ok(rows
            .into_iter()
            .take(q.policy().seeds() as usize)
            .map(|(_, r)| r)
            .collect())
    }

    fn attention_seeds(&mut self) -> Result<Vec<Record>> {
        let q = self.query;
        let expression = fts_query(q.text());
        let mut pool: Vec<Record> = Vec::new();
        let mut seen: HashSet<i64> = HashSet::new();
        for (id, name) in &self.chats {
            let mut rows = self
                .store
                .lexical_limit((*id, name), q, &expression, ATTENTION_LEXICAL_POOL)?;
            rows.extend(
                self.store
                    .recent_limit((*id, name), q, ATTENTION_RECENT_POOL)?,
            );
            for (_, record) in rows {
                if seen.insert(record.seq()) {
                    pool.push(record);
                }
            }
        }
        let scores = score_pool(q, &pool);
        let mut ranked: Vec<(f64, Record)> = pool
            .into_iter()
            .zip(scores)
            .filter(|(_, s)| !s.matched_terms().is_empty())
            .map(|(r, s)| {
                let total = s.total();
                self.attention_scores.insert(r.seq(), s);
                (total, r)
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.1.seq().cmp(&a.1.seq()))
        });
        if q.policy().mode() == Mode::Spreading {
            ranked = self.spread(ranked)?;
        }
        Ok(ranked
            .into_iter()
            .take(q.policy().seeds() as usize)
            .map(|(_, r)| r)
            .collect())
    }

    /// Deterministic spreading activation: each ranked seed sends
    /// activation along its declared links, decaying by half per
    /// hop, up to the policy hop limit. Linked records join the
    /// ranking even with no lexical match; their score explains
    /// exactly how much came from activation.
    fn spread(
        &mut self,
        ranked: Vec<(f64, Record)>,
    ) -> Result<Vec<(f64, Record)>> {
        let hops = self.query.policy().hops();
        let mut by_seq: HashMap<i64, (f64, Record)> = HashMap::new();
        let mut order: Vec<i64> = Vec::new();
        for (total, record) in &ranked {
            by_seq.insert(record.seq(), (*total, record.clone()));
            order.push(record.seq());
        }
        let sources: Vec<(f64, Record)> = ranked
            .iter()
            .take(self.query.policy().seeds() as usize)
            .cloned()
            .collect();
        let mut frontier: Vec<(f64, Record, i64)> =
            sources.into_iter().map(|(t, r)| (t.max(0.0), r, 0)).collect();
        let mut visited: HashSet<(i64, i64)> = HashSet::new();
        while let Some((energy, record, level)) = frontier.pop() {
            if level >= hops || energy <= 0.0 {
                continue;
            }
            for key in record.evidence().links().to_vec() {
                let Some(linked) = self.resolve(&key)? else {
                    continue;
                };
                let amount = energy * 0.5_f64.powi((level + 1) as i32);
                if !visited.insert((linked.seq(), level + 1)) {
                    continue;
                }
                match by_seq.get_mut(&linked.seq()) {
                    Some((total, _)) => {
                        *total += amount;
                        if let Some(score) =
                            self.attention_scores.get_mut(&linked.seq())
                        {
                            score.add_activation(amount);
                        }
                    }
                    None => {
                        let mut score =
                            score_pool(self.query, std::slice::from_ref(&linked))
                                .into_iter()
                                .next()
                                .unwrap();
                        score.add_activation(amount);
                        by_seq.insert(linked.seq(), (score.total(), linked.clone()));
                        order.push(linked.seq());
                        self.attention_scores.insert(linked.seq(), score);
                    }
                }
                frontier.push((energy, linked, level + 1));
            }
        }
        let mut out: Vec<(f64, Record)> =
            order.into_iter().map(|seq| by_seq.remove(&seq).unwrap()).collect();
        out.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(b.1.seq().cmp(&a.1.seq()))
        });
        Ok(out)
    }

    fn admit(items: &Ordered, selected: &mut Ordered, remaining: i64) -> (i64, bool) {
        let additions: Vec<Record> = items
            .values()
            .into_iter()
            .filter(|r| !selected.contains(r.seq()))
            .collect();
        let cost: i64 = additions.iter().map(|r| r.cost()).sum();
        if cost > remaining {
            return (remaining, false);
        }
        for r in additions {
            selected.insert(r);
        }
        (remaining - cost, true)
    }

    fn block(&mut self, record: &Record) -> Result<Option<Ordered>> {
        if self.query.policy().mode() == Mode::Graph {
            self.closure(record)
        } else {
            let mut single = Ordered::default();
            single.insert(record.clone());
            Ok(Some(single))
        }
    }

    fn required(&mut self, selected: &mut Ordered, mut remaining: i64) -> Result<(i64, bool)> {
        for key in self.query.required().to_vec() {
            let candidate = match self.resolve(&key)? {
                None => return Ok((remaining, false)),
                Some(c) => c,
            };
            let block = match self.block(&candidate)? {
                None => return Ok((remaining, false)),
                Some(b) => b,
            };
            let (r, ok) = Self::admit(&block, selected, remaining);
            remaining = r;
            if !ok {
                return Ok((remaining, false));
            }
        }
        Ok((remaining, true))
    }

    fn candidates(&mut self, selected: &mut Ordered, mut remaining: i64) -> Result<(i64, bool)> {
        let mut failed = false;
        let validate = matches!(
            self.query.policy().mode(),
            Mode::Temporal | Mode::Graph | Mode::Attention | Mode::Spreading
        );
        for seed in self.seeds()? {
            let mut record = seed;
            if validate && !record.evidence().key().is_empty() {
                match self.resolve(record.evidence().key())? {
                    None => {
                        failed = true;
                        continue;
                    }
                    Some(r) => record = r,
                }
            }
            let block = match self.block(&record)? {
                None => {
                    failed = true;
                    continue;
                }
                Some(b) => b,
            };
            let (r, ok) = Self::admit(&block, selected, remaining);
            remaining = r;
            failed |= !ok;
        }
        Ok((remaining, failed))
    }

    pub(crate) fn run(&mut self) -> Result<SearchResult> {
        let budget = self.query.policy().budget();
        let mut selected = Ordered::default();
        let (remaining, ok) = self.required(&mut selected, budget)?;
        if !ok {
            return Ok(SearchResult::new(Vec::new(), "insufficient".into(), 0));
        }
        let (remaining, failed) = self.candidates(&mut selected, remaining)?;
        let state = if failed || selected.len() == 0 {
            "insufficient"
        } else {
            "evidence_available"
        };
        let records = selected.values();
        let mut result = SearchResult::new(records.clone(), state.into(), budget - remaining);
        if matches!(self.query.policy().mode(), Mode::Attention | Mode::Spreading)
            && !records.is_empty()
        {
            let fallback = score_pool(self.query, &records);
            let mut scores: Vec<AttentionScore> = records
                .iter()
                .zip(fallback)
                .map(|(r, f)| {
                    self.attention_scores
                        .get(&r.seq())
                        .cloned()
                        .unwrap_or(f)
                })
                .collect();
            apply_softmax(&mut scores);
            result.set_scores(scores);
        }
        Ok(result)
    }
}
