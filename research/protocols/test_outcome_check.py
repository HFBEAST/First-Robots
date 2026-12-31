import unittest

import numpy as np

from first_robots import mug
from research.protocols import outcome_check as oc

LAYOUT = (355, 45, 0, (0, 0, 0, 0, 0))


class OutcomeCheckTests(unittest.TestCase):
    def test_only_the_held_mug_may_brush_tray_or_camera_box(self):
        stop, brush = oc.split([["handle_grip", "tray_base", -.001], ["body_wall_3", "camera_box2", 0.], ["handle_grip", "floor", 0.],
                                ["moving_jaw_1", "tray_y1", -.001], ["body_wall_3", "thing_1", 0.]])
        self.assertEqual([b[1] for b in brush], ["tray_base", "camera_box2"])
        self.assertEqual([s[1] for s in stop], ["floor", "tray_y1", "thing_1"])

    def test_previews_stay_as_strict_as_before(self):
        self.assertIsNone(oc.BUMPS)
        self.assertIs(mug.contacts, oc.contacts)

    def test_exact_place_ends_well_and_leaves_no_trace(self):
        row = oc.one((oc.SMALL, oc.HIGH_GRASP, LAYOUT))
        self.assertTrue(row["ahead"] and row["good"])
        self.assertLessEqual(row["off_mm"], oc.OFF_MM)
        self.assertIsNone(oc.BUMPS)

    def test_far_off_place_is_not_called_good(self):
        row = oc.one((oc.SMALL, oc.HIGH_GRASP, (*LAYOUT[:3], (0, 40, 0, 0, 0))))
        self.assertFalse(row["ahead"] and row["good"])


if __name__ == "__main__":
    unittest.main()
