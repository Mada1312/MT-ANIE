from collections import deque
from .storage import fts_query
from .types import Result

MAX_GRAPH_RECORDS = 128


class Reconstruction:
    def __init__(self, store, chats, query):
        self.store = store
        self.chats = chats
        self.query = query
        self.memo = {}

    def resolve(self, key):
        if key not in self.memo:
            heads = [self.store.head(pair, key, self.query) for pair in self.chats]
            found = [record for record in heads if record is not None]
            distinct = {(r.evidence.body, r.evidence.links) for r in found}
            self.memo[key] = min(found, key=lambda r: r.seq) if len(distinct) == 1 else None
        return self.memo[key]

    def closure(self, seed):
        pending = deque([(seed, 0)])
        found = {}
        while pending:
            item, level = pending.popleft()
            if item.seq in found:
                continue
            if level > self.query.policy.hops or len(found) >= MAX_GRAPH_RECORDS:
                return None
            found[item.seq] = item
            for key in item.evidence.links:
                dep = self.resolve(key)
                if dep is None:
                    return None
                if dep.seq not in found:
                    pending.append((dep, level + 1))
        return found

    def seeds(self):
        q = self.query
        expression = fts_query(q.text)
        rows = []
        for pair in self.chats:
            rows.extend(self.store.recent(pair, q) if q.policy.mode == "recent"
                        else self.store.lexical(pair, q, expression))
        return [r for _, r in sorted(rows, key=lambda p: (p[0], -p[1].seq))[:q.policy.seeds]]

    @staticmethod
    def admit(items, selected, remaining):
        additions = {seq: r for seq, r in items.items() if seq not in selected}
        cost = sum(r.cost for r in additions.values())
        if cost > remaining:
            return remaining, False
        selected.update(additions)
        return remaining - cost, True

    def required(self, selected, remaining):
        for key in self.query.required:
            candidate = self.resolve(key)
            if candidate is None:
                return remaining, False
            block = self.block(candidate)
            if block is None:
                return remaining, False
            remaining, ok = self.admit(block, selected, remaining)
            if not ok:
                return remaining, False
        return remaining, True

    def block(self, record):
        if self.query.policy.mode == "graph":
            return self.closure(record)
        return {record.seq: record}

    def candidates(self, selected, remaining):
        failed = False
        validate = self.query.policy.mode in {"temporal", "graph"}
        for record in self.seeds():
            key = record.evidence.key
            if validate and key:
                record = self.resolve(key)
                if record is None:
                    failed = True
                    continue
            block = self.block(record)
            if block is None:
                failed = True
                continue
            remaining, ok = self.admit(block, selected, remaining)
            failed |= not ok
        return remaining, failed

    def run(self):
        budget = self.query.policy.budget
        selected = {}
        remaining, ok = self.required(selected, budget)
        if not ok:
            return Result((), "insufficient", 0)
        remaining, failed = self.candidates(selected, remaining)
        state = "insufficient" if failed or not selected else "evidence_available"
        return Result(tuple(selected.values()), state, budget - remaining)
