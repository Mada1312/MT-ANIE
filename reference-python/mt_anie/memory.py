"""MT-ANIE Memory v0.1: one trusted Store object/SQLite connection per thread."""
from .reconstruct import Reconstruction
from .storage import Storage
from .types import Access, Evidence, Query, Record, Result, SearchPolicy

__all__ = ["Access", "Evidence", "Memory", "Query", "Record", "Result", "SearchPolicy"]


class Memory:
    def __init__(self, path):
        self._store = Storage(path)

    def close(self):
        self._store.db.close()

    def put(self, access: Access, evidence: Evidence) -> int:
        return self.put_batch(access, (evidence,))[0]

    def put_batch(self, access: Access, entries: tuple[Evidence, ...]) -> tuple[int, ...]:
        if type(entries) is not tuple or not 0 < len(entries) <= 2048:
            raise ValueError("invalid bounded batch")
        if any(e.chat not in access.write for e in entries):
            raise PermissionError("conversation not writable")
        with self._store.tx(write=True):
            return tuple(self._store.put(access.tenant, e) for e in entries)

    def search(self, access: Access, query: Query) -> Result:
        with self._store.tx():
            chats = tuple((n, name) for name in dict.fromkeys(access.read)
                          if (n := self._store.chat(access.tenant, name)) is not None)
            return Reconstruction(self._store, chats, query).run()

    def forget(self, access: Access, conversation: str):
        if conversation not in access.write:
            raise PermissionError("conversation not writable")
        with self._store.tx(write=True):
            self._store.forget(access.tenant, conversation)
