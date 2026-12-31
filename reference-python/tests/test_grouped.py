import tempfile
import unittest
from pathlib import Path

from mt_anie.grouped import GroupedMemory
from mt_anie.memory import Access, Evidence, Query


class GroupedTests(unittest.TestCase):
    def test_duplicate_mismatch_rolls_back_both_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            db = GroupedMemory(Path(directory) / "db")
            self.addCleanup(db.close)
            acl = Access("tenant", ("a", "b"), ("a", "b"))
            first = Evidence("1", "a", "orchard")
            second = Evidence("2", "b", "banana")
            with self.assertRaises(ValueError):
                db.put_batch(acl, (first, second, Evidence("1", "a", "altered")))
            self.assertFalse(db.search(acl, Query("orchard banana")).records)
            seq = db.put_batch(acl, (first, second, first))
            self.assertEqual(seq, (1, 2, 1))
            self.assertEqual({r.evidence for r in db.search(acl, Query("orchard banana")).records},
                             {first, second})
