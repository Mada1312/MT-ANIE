"""Experimental FTS physical write grouping without changing canonical order."""
from collections import defaultdict
import json

from .memory import Memory
from .storage import Storage


class GroupedStorage(Storage):
    def put(self, tenant, evidence):
        chat = self.chat(tenant, evidence.chat, create=True)
        e = evidence
        row = self.db.execute(
            "SELECT seq,uid,body,key,effective,links FROM event WHERE chat=? AND uid=?",
            (chat, e.id)).fetchone()
        if row:
            if self.record(e.chat, row).evidence != e:
                raise ValueError("evidence id reused with different data")
            return row[0]
        row = self.db.execute(
            "INSERT INTO event(chat,uid,body,key,effective,links) VALUES (?,?,?,?,?,?)",
            (chat, e.id, e.body, e.key, e.effective, json.dumps(e.links)))
        self.pending[chat].append((row.lastrowid, e.body))
        return row.lastrowid


class GroupedMemory(Memory):
    def __init__(self, path):
        self._store = GroupedStorage(path)

    def put_batch(self, access, entries):
        if type(entries) is not tuple or not 0 < len(entries) <= 2048:
            raise ValueError("invalid bounded batch")
        if any(e.chat not in access.write for e in entries):
            raise PermissionError("conversation not writable")
        pending = self._store.pending = defaultdict(list)
        try:
            with self._store.tx(write=True):
                seqs = tuple(self._store.put(access.tenant, e) for e in entries)
                for chat, rows in pending.items():
                    self._store.db.executemany(f"INSERT INTO f{chat}(rowid,body) VALUES (?,?)", rows)
                return seqs
        finally:
            del self._store.pending
