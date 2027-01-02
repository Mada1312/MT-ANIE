//! Deterministic breadth-first activation. Unlike strict Graph closure,
//! an optional neighbor cannot veto the seed that led to it.
use super::{Ordered, Reconstruction, MAX_GRAPH_RECORDS};
use crate::{Error, LinkReason, Record, Result};
use std::collections::{HashSet, VecDeque};

impl Reconstruction<'_> {
    fn neighbors(&mut self, item: &Record) -> Result<Vec<Record>> {
        let evidence = item.evidence();
        let mut next = Vec::new();
        for key in evidence.links() {
            if let Some(head) = self.resolve(key)? {
                next.push(head);
            }
        }
        let chat = evidence.chat();
        let id = self.chats.iter().find(|(_, name)| name == chat)
            .map(|(id, _)| *id)
            .ok_or_else(|| Error::Permission("conversation not readable".into()))?;
        for link in self.store.derived((id, chat), item.seq(), self.query)? {
            if link.reason != LinkReason::Key {
                continue;
            }
            let key = link.target.evidence().key();
            if key.is_empty() || evidence.links().iter().any(|k| k == key) {
                continue;
            }
            // Skip contradictory readable heads. Even if another chat has
            // identical evidence, a derived edge can only return this chat.
            if self.resolve(key)?.is_some() {
                if let Some(local) = self.store.head((id, chat), key, self.query)? {
                    next.push(local);
                }
            }
        }
        Ok(next)
    }

    pub(super) fn spread(&mut self, seed: Record, selected: &mut Ordered, mut units: i64) -> Result<i64> {
        let mut visited = HashSet::from([seed.seq()]);
        let mut queue = VecDeque::from([(seed, 0)]);
        while let Some((item, depth)) = queue.pop_front() {
            if units == 0 || selected.len() >= MAX_GRAPH_RECORDS {
                break;
            }
            if depth >= self.query.policy().hops() {
                continue;
            }
            for record in self.neighbors(&item)? {
                if selected.len() >= MAX_GRAPH_RECORDS {
                    break;
                }
                if !visited.insert(record.seq()) {
                    continue;
                }
                // Admission is global, traversal depth belongs to this seed.
                if !selected.contains(record.seq()) {
                    let cost = record.cost();
                    if cost > units {
                        continue;
                    }
                    units -= cost;
                    selected.insert(record.clone());
                }
                queue.push_back((record, depth + 1));
            }
        }
        Ok(units)
    }
}
