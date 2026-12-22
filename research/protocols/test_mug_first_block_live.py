"""097 branch bookkeeping with synthetic records. No simulator steps."""
from copy import deepcopy
import unittest

from research.protocols import mug_first_block_live as study

RULE = dict(index=2, source=1, offset=2)
CODE = "held_contact_predicted:lower"


def record():
    path = dict(entry=[1, 2, 3], via=[1, 2, 9], destination=[5, 5])
    source = {"path": path, "delivery": [dict(landed=True, reason="ok")] * 8,
              "return": [dict(placed=True, reason="ok")] * 2 + [dict(placed=False, reason=CODE)]}
    target = {"path": dict(path, destination=[5, 6]),
              "delivery": [dict(landed=True, reason="ok"), dict(landed=False, reason=CODE)], "return": []}
    return dict(checks=[source, target],
                early=[dict(index=2, source=1, checked=2, diagnosis=["delivery", 2, CODE])])


class Counterexample(unittest.TestCase):
    def test_keeps_the_delivery_branch(self):
        out = study.counterexample(record(), RULE, True)
        self.assertEqual(out["target"], ["delivery", 2, CODE])
        self.assertEqual(out["direct_exclusion_would_report"], ["return", 2, CODE])

    def test_same_code_from_the_wrong_branch_is_rejected(self):
        row = record()
        row["early"][0]["diagnosis"] = ["return", 2, CODE]
        with self.assertRaisesRegex(ValueError, "Wrong branch"):
            study.counterexample(row, RULE, True)

    def test_a_fabricated_return_or_changed_retreat_is_rejected(self):
        row = record()
        row["checks"][1]["return"] = deepcopy(row["checks"][0]["return"])
        with self.assertRaisesRegex(ValueError, "Counterexample missing"):
            study.counterexample(row, RULE, False)
        row = record()
        row["checks"][1]["path"]["via"] = None
        with self.assertRaisesRegex(ValueError, "Not a shared retreat"):
            study.counterexample(row, RULE, False)


if __name__ == "__main__":
    unittest.main()
