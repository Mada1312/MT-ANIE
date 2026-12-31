import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from mt_anie.memory import Access, Evidence, Memory, Query, SearchPolicy


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "history.db"
        self.store = Memory(self.path)
        self.addCleanup(self.store.close)
        self.writer = Access("alpha", ("a", "b"), ("a", "b"))
        self.reader = Access("alpha", ("a", "b"))

    def add(self, id, chat, body, key="", effective=1, links=()):
        return self.store.put(self.writer, Evidence(id, chat, body, key, effective, links))

    def test_temporal_correction_and_recorded_snapshots(self):
        first = self.add("v1", "a", "old limit 42", "limit")
        self.add("v2", "a", "new limit 88", "limit", 20)
        self.assertEqual(self.store.search(self.reader, Query("limit", at=10)).ids, ("v1",))
        self.assertEqual(self.store.search(self.reader, Query("limit", at=30)).ids, ("v2",))
        self.assertEqual(self.store.search(self.reader, Query("limit", known=first)).ids, ("v1",))

    def test_authorized_dependency_and_following_second_hop(self):
        self.add("a1", "a", "shipping retention", links=("k1",))
        self.add("b1", "b", "مدة الاحتفاظ", "k1", links=("k2",))
        self.add("b2", "b", "policy source", "k2")
        q = Query("shipping retention", policy=SearchPolicy("graph", 30, 1, 2))
        self.assertEqual(self.store.search(self.reader, q).ids, ("a1", "b1", "b2"))
        restricted = self.store.search(Access("alpha", ("a",)), q)
        self.assertEqual(restricted.ids, ())
        self.assertEqual(restricted.state, "insufficient")

    def test_required_missing_or_over_budget_fails_closed(self):
        self.add("v", "a", "long authoritative body", "k")
        for keys in (("k",), ("not-there",)):
            q = Query("body", required=keys, policy=SearchPolicy("graph", 1))
            result = self.store.search(self.reader, q)
            self.assertEqual((result.ids, result.state), ((), "insufficient"))

    def test_cross_tenant_and_write_isolation(self):
        self.add("same", "a", "sensitive phrase")
        self.store.put(Access("beta", (), ("a",)), Evidence("same", "a", "public information"))
        self.assertEqual(self.store.search(Access("beta", ("a",)), Query("sensitive")).ids, ())
        self.assertEqual(self.store.search(Access("beta", ("a",)), Query("public")).ids, ("same",))
        with self.assertRaises(PermissionError):
            self.store.put(self.reader, Evidence("new", "a", "not allowed"))

    def test_idempotent_and_reopen_and_forget(self):
        n = self.add("same", "a", "سرية الشركة", "x")
        self.assertEqual(n, self.add("same", "a", "سرية الشركة", "x"))
        with self.assertRaises(ValueError):
            self.add("same", "a", "different")
        reopened = Memory(self.path)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.search(self.reader, Query("الشركة")).ids, ("same",))
        reopened.forget(self.writer, "a")
        self.assertEqual(self.store.search(self.reader, Query("الشركة")).ids, ())

    def test_disagreement_not_silently_merged(self):
        self.add("a0", "a", "red mode", "mode")
        self.add("b0", "b", "blue mode", "mode")
        result = self.store.search(self.reader, Query("mode", required=("mode",)))
        self.assertEqual((result.ids, result.state), ((), "insufficient"))

    def test_failed_batch_cannot_leave_orphaned_lexical_data(self):
        self.add("v", "a", "existing")
        with self.assertRaises(ValueError):
            self.store.put_batch(self.writer, (Evidence("b", "b", "onlynew"),
                                                Evidence("v", "a", "different")))
        self.assertEqual(self.store.search(self.reader, Query("onlynew")).ids, ())

    def test_process_exit_before_commit_recovers_original_and_index(self):
        self.add("good", "a", "existing")
        code = """
import os,sys
from mt_anie.memory import Evidence, Memory
m=Memory(sys.argv[1])
m._store.db.execute('BEGIN IMMEDIATE')
m._store.put('alpha', Evidence('bad','a','uncommittedmarker'))
os._exit(23)
"""
        crashed = subprocess.run([sys.executable, "-c", code, str(self.path)], check=False)
        self.assertEqual(crashed.returncode, 23)
        self.assertEqual(self.store.search(self.reader, Query("uncommittedmarker")).ids, ())
        self.assertEqual(self.store.search(self.reader, Query("existing")).ids, ("good",))

    def test_delete_removes_cross_conversation_dependency_evidence(self):
        self.add("v", "a", "shipping event", links=("policy",))
        self.add("p", "b", "shipment policy", "policy")
        self.assertEqual(self.store.search(self.reader, Query("shipping")).ids, ("v", "p"))
        self.store.forget(self.writer, "b")
        out = self.store.search(self.reader, Query("shipping"))
        self.assertEqual((out.ids, out.state), ((), "insufficient"))

    def test_query_literals_not_fts_commands(self):
        self.add("a0", "a", "alpha ships")
        self.assertEqual(self.store.search(self.reader, Query('alpha" NEAR(*)')).ids, ("a0",))


if __name__ == "__main__":
    unittest.main()
