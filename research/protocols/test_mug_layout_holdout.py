"""050 layout translation and bookkeeping with synthetic rows. No simulator steps."""
import unittest

from research.protocols import mug_layout_holdout as holdout


def execution(landed, reason="pick_place_completed"):
    return dict(landed=landed, reason=reason, stepped_contact=reason.startswith("forbidden_actual"), part="body",
                offset_mm=[0, 2], gate_log=[])


class LayoutTests(unittest.TestCase):
    def test_translation_keeps_relative_geometry(self):
        grid = dict(source_xy_m=[.355, 0.], trays=dict(gold=[.355, .12], opposite=[.355, -.12]), tray_order=["gold", "opposite"])
        moved = holdout.shifted(grid, [.02, -.02])
        self.assertAlmostEqual(moved["source_xy_m"][0], .375)
        self.assertAlmostEqual(moved["trays"]["gold"][1] - moved["source_xy_m"][1], .12)
        self.assertAlmostEqual(moved["trays"]["opposite"][0], .375)
        self.assertEqual(grid["source_xy_m"], [.355, 0.])

    def test_brief_keeps_first_contact_and_gate_summary(self):
        row = dict(part="handle", offset_mm=[0, 2], reason="gate_predicted_contact:close", accepted=False, site_m=[.3, 0, .08],
                   blocking=dict(gate="ensemble", step=3), gate_log=[dict(phase="close", blocked=True, s=.2, members=[1, 2])])
        self.assertEqual(holdout.brief(row)["gate"], [dict(phase="close", blocked=True)])
        row.update(blocking=[["a", "b", -1e-5], ["c", "d", -1e-5]], gate_log=[])
        self.assertEqual(holdout.brief(row)["blocking"], [["a", "b", -1e-5]])

    def test_tally_pairs_prechecks(self):
        rows = {
            0: dict(product=dict(default=dict(body=dict(execution=execution(True))), default_landed=["body"], search=None),
                    ensemble=dict(default=dict(body=dict(execution=execution(True))), default_landed=["body"], search=None)),
            15: dict(product=dict(default={}, default_landed=[], search=dict(y=dict(attempts=[]))),
                     ensemble=dict(default={}, default_landed=[], search=dict(y=dict(attempts=[], execution=execution(True))))),
            30: dict(product=dict(default=dict(body=dict(execution=execution(False, "forbidden_actual_penetration:lift"))),
                                  default_landed=[], search=None),
                     ensemble=dict(default=dict(body=dict(execution=execution(False, "gate_predicted_contact:lift"))),
                                   default_landed=[], search=None)),
            45: dict(perception_failed=True),
        }
        t = holdout.tally(rows, [0, 15, 30, 45])
        self.assertEqual((t["product"]["cells"], t["ensemble"]["cells"], t["gained"], t["lost"]), ([0], [0, 15], [15], []))
        self.assertEqual(t["product"]["stepped_contacts"], ["forbidden_actual_penetration:lift"])
        self.assertEqual(t["ensemble"]["blocked_in_execution"], ["gate_predicted_contact:lift"])
        self.assertEqual(t["perception_failed"], [45])


if __name__ == "__main__":
    unittest.main()
