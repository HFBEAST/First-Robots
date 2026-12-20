import unittest

from research.protocols.mug_constraints import audit


class CommandAuditTests(unittest.TestCase):
    def test_rejects_forbidden_preview_even_on_refusal(self):
        case = ["handle", False]
        row = dict(part="handle", center=False, attempts=[dict(part="body")],
                   decision="refused", feedback="未启动")
        with self.assertRaisesRegex(ValueError, "Prohibited part"):
            audit(row, case)

    def test_center_does_not_permit_an_offset_or_silent_tolerance(self):
        case = ["body", True]
        test = dict(part="body", landed=True, path=dict(destination=[.355, -.138]))
        row = dict(part="body", center=True, attempts=[test], execution=test,
                   decision="landed", center_error_mm=.001)
        with self.assertRaisesRegex(ValueError, "Prohibited offset"):
            audit(row, case)
        test["path"].clear()
        with self.assertRaisesRegex(ValueError, "Unverified delivery"):
            audit(row, case)
        row["center_error_mm"] = 0
        audit(row, case)

    def test_no_execution_when_clarifying(self):
        row = dict(part="handle", center=True, attempts=[dict(part="handle")],
                   decision="clarify", feedback="未启动", execution=dict(part="handle"))
        with self.assertRaisesRegex(ValueError, "Unclear stop"):
            audit(row, ["handle", True])
