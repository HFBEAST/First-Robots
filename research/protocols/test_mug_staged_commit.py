"""077 phase-table cut and bookkeeping. No simulator steps."""
import unittest

from research.protocols import mug_staged_commit as staged

PHASES = (("via", "v", False), ("pregrasp", "p", False), ("descend", "g", False), ("close", None, True),
          ("lift", "l", True), ("transfer", "t", True), ("lower", "o", True), ("release", None, False),
          ("withdraw", "w", False), ("clear", "c", False), ("retreat", "t", False))


class SplitTests(unittest.TestCase):
    def test_segments_cut_after_lift(self):
        table = staged.Split(PHASES)
        self.assertEqual([p for p, _, _ in table[:4]], ["via", "pregrasp", "descend", "close", "lift"])
        self.assertEqual([p for p, _, _ in table[4:]], ["transfer", "lower", "release", "withdraw", "clear", "retreat"])
        self.assertEqual(list(table), list(PHASES))
        self.assertEqual(table[0][0], "via")

    def test_without_via(self):
        table = staged.Split(PHASES[1:-3] + PHASES[-1:])
        self.assertEqual([p for p, _, _ in table[:4]], ["pregrasp", "descend", "close", "lift"])
        self.assertEqual([p for p, _, _ in table[4:]], ["transfer", "lower", "release", "retreat"])

    def test_first_half_summary(self):
        report = dict(reason="held", phase_checkpoints=[
            dict(phase="close", contacts=dict(fixed_jaw_force_n=1.0, moving_jaw_force_n=2.0)),
            dict(phase="lift", contacts=dict(fixed_jaw_force_n=3.0, moving_jaw_force_n=4.0))])
        row = staged.first_half(report)
        self.assertTrue(row["held"])
        self.assertEqual((row["jaw_forces_n"], row["reached"]), ([3.0, 4.0], ["close", "lift"]))


if __name__ == "__main__":
    unittest.main()
