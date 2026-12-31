import importlib.util
import tempfile
import unittest

if importlib.util.find_spec("numpy"):
    import numpy as np
    from semdisk.scoped import ScopedDiskIndex,SearchIncomplete


@unittest.skipUnless(importlib.util.find_spec("numpy"),"optional NumPy")
class ScopeTest(unittest.TestCase):
    def test_expiry_followed_by_new_snapshot_and_removal(self):
        with tempfile.TemporaryDirectory() as d:
            z=ScopedDiskIndex(d+"/idx")
            x=np.zeros(384); x[0]=1.
            z.add("t","chat",["id"],[x])
            with self.assertRaises(SearchIncomplete):
                z.snapshot_search(("t",("chat",)),x,cancelled=lambda:True)
            self.assertEqual(z.snapshot_search(("t",("chat",)),x,shortlist=64)[0][2],"id")
            other=ScopedDiskIndex(d+"/idx")
            self.assertTrue(other.erase_record("t","chat","id"))
            self.assertEqual(z.snapshot_search(("t",("chat",)),x,shortlist=64),[])
            other.db.close();z.db.close()

    def test_inconsistent_layout_delete_rolls_back(self):
        z=ScopedDiskIndex(":memory:")
        x=np.zeros(384)
        z.add("t","chat",["id"],[x])
        z.db.execute("DELETE FROM compact");z.db.commit()
        with self.assertRaises(ValueError):
            z.erase_record("t","chat","id")
        self.assertEqual(z.db.execute("SELECT count(*) FROM full").fetchone()[0],1)
        z.db.close()
