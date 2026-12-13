import unittest
from collections import Counter

from research.short_horizon.top6_extend import groups


class ExtendedEnsembleTests(unittest.TestCase):
    def test_balanced_reproducible_design(self):
        plan = list(groups(64))
        self.assertEqual(plan, list(groups(64)))
        self.assertEqual(plan[0], tuple(range(32)))
        self.assertEqual(plan[-1], tuple(range(64)))
        self.assertEqual(len(plan), 514)
        for size in (1, 4, 8, 16, 24, 32, 40, 48):
            samples = [ids for ids in plan[1:-1] if len(ids) == size]
            self.assertEqual(len(set(samples)), 64)
            self.assertTrue(all(len(set(ids)) == size for ids in samples))
            counts = Counter(i for ids in samples for i in ids)
            self.assertEqual(counts, {i: size for i in range(64)})

    def test_smoke_is_separate(self):
        self.assertEqual(list(groups(34)), [tuple(range(32)), tuple(range(34))])

    def test_expansion_to_128(self):
        plan = list(groups(128))[1:]
        self.assertEqual(plan, list(groups(128))[1:])
        self.assertEqual(len(plan), 1537)
        self.assertEqual(plan[-1], tuple(range(128)))
        for size in (1, 4, 8, 16, 24, 32, 40, 48, 64, 80, 96, 112):
            samples = [ids for ids in plan if len(ids) == size]
            self.assertEqual(len(set(samples)), 128)
            self.assertTrue(all(len(set(ids)) == size for ids in samples))
            counts = Counter(i for ids in samples for i in ids)
            self.assertEqual(counts, {i: size for i in range(128)})
        self.assertEqual(list(groups(66))[1:], [tuple(range(66))])
