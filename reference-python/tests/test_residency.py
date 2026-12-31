import unittest
from bench.residency import POLICIES, simulate


class ResidencyTests(unittest.TestCase):
    def test_full_free_space_misses_only_once_per_expert(self):
        for name in POLICIES:
            result = simulate([0, 1, 2, 0, 1, 2], [1, 2, 3], 6, name)
            self.assertEqual((result["hits"], result["demand_size_units"]), (3, 6))

    def test_oversize_demand_never_evicts(self):
        for name in POLICIES:
            result = simulate([0, 1, 0], [1, 10], 1, name)
            self.assertEqual((result["hits"], result["demand_size_units"], result["evictions"]),
                             (1, 11, 0))

    def test_fifo_and_lru_can_differ(self):
        trace = [0, 1, 0, 2, 0]
        self.assertEqual(simulate(trace, [1, 1, 1], 2, "fifo")["hits"], 1)
        self.assertEqual(simulate(trace, [1, 1, 1], 2, "lru")["hits"], 2)
