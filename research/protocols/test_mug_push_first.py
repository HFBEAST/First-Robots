"""102 arm comparison with synthetic records. No simulator steps."""
import unittest

from research.protocols import mug_push_first as first


def row(decision, reasons):
    return dict(observation=1, direct=1, decision=decision, checks=[],
                attempts=[dict(path=dict(entry=[i]), reason=r) for i, r in reasons.items()])


class CompareTests(unittest.TestCase):
    def test_refusals_may_differ_only_in_entries_that_never_inserted(self):
        full = row("refused", {0: "x:close", 1: "x:descend", 2: "x:withdraw"})
        first.compare(full, row("refused", {2: "x:withdraw", 0: "x:close"}), True)
        with self.assertRaisesRegex(ValueError, "different entries"):
            first.compare(full, row("refused", {0: "x:close"}), True)
        first.compare(full, row("refused", {0: "x:close"}), False)  # Another candidate set.

    def test_reports_lost_and_gained(self):
        a, b = row("landed", {0: "x:close"}), row("refused", {0: "x:close"})
        self.assertTrue(first.compare(a, b, False)["lost"])
        self.assertTrue(first.compare(b, a, False)["gained"])

    def test_changed_outcome_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "depends on the order"):
            first.compare(row("landed", {0: "x:close"}), row("landed", {0: "x:lift"}), True)


if __name__ == "__main__":
    unittest.main()
