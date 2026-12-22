"""101 phase cut and rank statistics. No simulator steps."""
import unittest

from research.protocols import mug_push_probe as probe

PHASES = (("via", "v", False), ("pregrasp", "p", False), ("descend", "g", False), ("close", None, True), ("lift", "l", True))


class ProbeTests(unittest.TestCase):
    def test_first_segment_ends_before_closing(self):
        table = probe.Insertion(PHASES)
        self.assertEqual([p for p, _, _ in table[:4]], ["via", "pregrasp", "descend"])
        self.assertEqual(list(table), list(PHASES))

    def test_rank_correlation_handles_ties_and_constants(self):
        self.assertAlmostEqual(probe.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1)
        self.assertAlmostEqual(probe.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1)
        self.assertAlmostEqual(probe.spearman([1, 2, 3], [1, 1, 2]), 0.8660254, places=6)
        self.assertIsNone(probe.spearman([1, 2, 3], [5, 5, 5]))


if __name__ == "__main__":
    unittest.main()
