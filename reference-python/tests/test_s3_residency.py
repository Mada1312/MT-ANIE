import unittest
from semdisk.residency import Residency


class Residency3Tests(unittest.TestCase):
    def test_revocation_model_revision_scope_and_tenant_are_cache_misses(self):
        c=Residency(100,"lru")
        k=c.identity("tenant-a","rev1",("a","b"),("query","model1"))
        c.insert(k,[["a","e"]],4)
        self.assertIsNone(c.read(c.identity("tenant-b","rev1",("a","b"),("query","model1"))))
        self.assertIsNone(c.read(c.identity("tenant-a","rev1",("a",),("query","model1"))))
        self.assertIsNone(c.read(c.identity("tenant-a","rev2",("a","b"),("query","model1"))))
        self.assertIsNone(c.read(c.identity("tenant-a","rev1",("a","b"),("query","model2"))))
        self.assertEqual(c.read(k),[["a","e"]])

    def test_eviction_owns_immutable_payload(self):
        c=Residency(11,"decayed_cost")
        k=["ns","rev",("a",)]
        c.insert(c.identity(*k,"1"), [["a","b"]],4)
        a=c.read(c.identity(*k,"1"))
        a.append("not persisted")
        self.assertEqual(len(c.read(c.identity(*k,"1"))),1)
        c.insert(c.identity(*k,"2"), [["a","b"]],4)
        self.assertLessEqual(c.used,c.limit)
        self.assertIsNone(c.read(c.identity(*k,"1")))
