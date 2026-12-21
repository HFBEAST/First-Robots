import unittest

from research.protocols.mug_range_transfer import check_decision


class TransferTests(unittest.TestCase):
    def test_refusal_needs_exhaustion_and_explanation(self):
        old = dict(groups=[{}, {}], feedback="放回受阻，未启动搬运，请重新观察。")
        row = dict(old, decision="refused", groups=old["groups"] + [dict(radii=1.5)])
        expected = [1.5, 1.375]
        with self.assertRaisesRegex(ValueError, "early"):
            check_decision(row, old, expected)
        check_decision(dict(row, decision="ready", distance_radii=1.5), old, expected)
        row["groups"].append(dict(radii=1.375))
        check_decision(row, old, expected)
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check_decision(dict(row, feedback="未启动"), old, expected)
        with self.assertRaisesRegex(ValueError, "selection"):
            check_decision(dict(row, decision="ready", distance_radii=1.5), old, expected)
