import json
import re
import sqlite3
from contextlib import contextmanager

from .types import Evidence, Record

SCHEMA = """
CREATE TABLE IF NOT EXISTS chat (
 id INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, name TEXT NOT NULL,
 UNIQUE(tenant,name)
);
CREATE TABLE IF NOT EXISTS event (
 seq INTEGER PRIMARY KEY AUTOINCREMENT, chat INTEGER NOT NULL REFERENCES chat ON DELETE CASCADE,
 uid TEXT NOT NULL, body TEXT NOT NULL, key TEXT NOT NULL, effective INTEGER NOT NULL,
 links TEXT NOT NULL, UNIQUE(chat,uid)
);
CREATE INDEX IF NOT EXISTS event_key ON event(chat,key,effective DESC,seq DESC);
CREATE INDEX IF NOT EXISTS event_time ON event(chat,seq DESC);
"""


class Storage:
    def __init__(self, path):
        self.db = sqlite3.connect(path, isolation_level=None)
        try:
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.execute("PRAGMA secure_delete=ON")
            self.db.execute("PRAGMA trusted_schema=OFF")
            self.db.executescript(SCHEMA)
        except BaseException:
            self.db.close()
            raise

    @contextmanager
    def tx(self, write=False):
        self.db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def chat(self, tenant, name, create=False):
        row = self.db.execute("SELECT id FROM chat WHERE tenant=? AND name=?", (tenant, name)).fetchone()
        if row or not create:
            return row[0] if row else None
        chat_id = self.db.execute("INSERT INTO chat(tenant,name) VALUES (?,?)", (tenant, name)).lastrowid
        self.db.execute(f"CREATE VIRTUAL TABLE f{chat_id} USING fts5(body, tokenize='unicode61')")
        self.db.execute(f"INSERT INTO f{chat_id}(f{chat_id},rank) VALUES('secure-delete',1)")
        return chat_id

    @staticmethod
    def record(name, row):
        seq, uid, body, key, effective, links = row
        return Record(seq, Evidence(uid, name, body, key, effective, tuple(json.loads(links))))

    def put(self, tenant, e):
        chat_id = self.chat(tenant, e.chat, create=True)
        old = self.db.execute("SELECT seq,uid,body,key,effective,links FROM event WHERE chat=? AND uid=?",
                              (chat_id, e.id)).fetchone()
        if old:
            if self.record(e.chat, old).evidence != e:
                raise ValueError("evidence id reused with different data")
            return old[0]
        row = self.db.execute("INSERT INTO event(chat,uid,body,key,effective,links) VALUES (?,?,?,?,?,?)",
                              (chat_id, e.id, e.body, e.key, e.effective, json.dumps(e.links)))
        self.db.execute(f"INSERT INTO f{chat_id}(rowid,body) VALUES (?,?)", (row.lastrowid, e.body))
        return row.lastrowid

    def forget(self, tenant, name):
        chat_id = self.chat(tenant, name)
        if chat_id is not None:
            self.db.execute(f"DROP TABLE f{chat_id}")
            self.db.execute("DELETE FROM chat WHERE id=?", (chat_id,))

    def head(self, pair, key, q):
        chat_id, name = pair
        row = self.db.execute("""SELECT seq,uid,body,key,effective,links FROM event
            WHERE chat=? AND key=? AND effective<=? AND seq<=?
            ORDER BY effective DESC,seq DESC LIMIT 1""", (chat_id, key, q.at, q.known)).fetchone()
        return self.record(name, row) if row else None

    def recent(self, pair, q):
        chat_id, name = pair
        rows = self.db.execute("""SELECT seq,uid,body,key,effective,links FROM event
            WHERE chat=? AND effective<=? AND seq<=? ORDER BY seq DESC LIMIT ?""",
                               (chat_id, q.at, q.known, q.policy.seeds))
        return [(float(-row[0]), self.record(name, row)) for row in rows]

    def lexical(self, pair, q, expression):
        if not expression:
            return []
        chat_id, name = pair
        table = f"f{chat_id}"
        rows = self.db.execute(f"""SELECT rank,seq,uid,event.body,key,effective,links
            FROM {table} CROSS JOIN event ON event.seq={table}.rowid
            WHERE {table} MATCH ? AND event.chat=? AND effective<=? AND seq<=?
            ORDER BY rank, seq LIMIT ?""", (expression, chat_id, q.at, q.known, q.policy.seeds))
        return [(row[0], self.record(name, row[1:])) for row in rows]


def fts_query(text):
    words = tuple(dict.fromkeys(re.findall(r"[^\W_]+", text, re.UNICODE)))[:32]
    return " OR ".join(f'"{word}"' for word in words)
