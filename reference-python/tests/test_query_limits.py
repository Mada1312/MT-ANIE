import tempfile
import unittest
from pathlib import Path

from mt_anie.memory import Access, Evidence, Query
from mt_anie.query_limits import LimitedMemory, QueryStopped


class LimitTests(unittest.TestCase):
    def test_cancellation_after_first_sql_check_and_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            db = LimitedMemory(Path(directory) / "db")
            self.addCleanup(db.close)
            acl = Access("tenant", ("a",), ("a",))
            entries = tuple(Evidence(str(i), "a", "orchard tree seed") for i in range(600))
            db.put_batch(acl, entries)
            checks = 0
            def cancelled():
                nonlocal checks
                checks += 1
                return checks >= 2
            with self.assertRaises(QueryStopped) as raised:
                db.search(acl, Query("orchard"), cancelled=cancelled)
            self.assertIsNotNone(raised.exception.__cause__)
            self.assertTrue(db.search(acl, Query("orchard")).records)
