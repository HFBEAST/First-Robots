"""The mug taken from outside, level and softly."""
import math
import unittest
from unittest.mock import patch

import numpy as np

from research.protocols import gentle


def at(r, az, handle):
    t = math.radians(az)
    return 38.8 + r * math.cos(t), r * math.sin(t), (az + handle) % 360


class Gentle(unittest.TestCase):
    def test_water_stands_still_and_climbs_when_the_mug_tilts_or_jerks(self):
        up = np.array([0., 0., 1.])
        still = gentle.Water()
        for _ in range(400):
            still.step(np.zeros(3), up, .005)
        self.assertEqual(still.rise, 0)
        slanted = gentle.Water()
        a = math.radians(10)
        slanted.step(np.zeros(3), np.array([math.sin(a), 0, math.cos(a)]), .005)
        slanted.step(np.zeros(3), np.array([math.sin(a), 0, math.cos(a)]), .005)
        self.assertAlmostEqual(slanted.rise, 35 * math.tan(a), places=3)
        jerked = gentle.Water()
        for k in range(200):
            jerked.step(np.array([.2 * (k > 0), 0., 0.]), up, .005)
        self.assertGreater(jerked.rise, 10)                                # stopped or started at 20 cm/s at once

    def test_full_mug_goes_into_the_tray_level_and_softly(self):
        pose = at(340, 18, 170)                                            # the handle points at the arm
        row = gentle.take(gentle.WAYS[2], pose, pose, (1., gentle.FULL))
        self.assertTrue(row["ok"], row)
        self.assertFalse(row["inside"])
        self.assertLess(row["tilt"], 5)
        self.assertLess(row["rise_mm"], gentle.RISE_MM)
        self.assertLess(row["touch_mm_s"], gentle.TOUCH_MM_S)

    def test_a_finger_in_the_mug_is_seen(self):
        from research.protocols import pick_a_way

        pose, seen = (330., 60., 120.), []

        def watch(model, data, name):
            if not seen or seen[0].model is not model:
                seen[:] = [gentle.Meter(model, data, "body")]
            for _ in range(5):
                seen[0](name)
        pick_a_way.run(pick_a_way.WAYS[1], pose, pose, watch)               # the way used before: one finger over the rim
        self.assertTrue(seen[0].inside)

    def test_out_of_reach_is_said_before_anything_moves(self):
        pose = at(470, 18, 0)
        self.assertEqual(gentle.take(gentle.WAYS[0], pose, pose)["why"], "far")

    def test_far_mug_is_drawn_closer_by_its_handle(self):
        pose = at(440, 18, 180)
        row = gentle.drag(gentle.DRAGS[1], pose, pose, (1., gentle.FULL))
        self.assertTrue(row["ok"], row)
        self.assertLess(math.hypot(row["pose"][0] - 38.8, row["pose"][1]), 385)

    def test_jaws_that_closed_on_nothing_leave_the_mug_standing(self):
        """The one mug that tipped in the first check: seen 10.8 mm off, the jaws closed beside it and the arm went on."""
        seen, true = (316.4, 72.2, 67.2), (311.3, 81.7, 63.8)
        self.assertTrue(gentle.take(gentle.WAYS[1], seen, true, (.9, 1.6))["good"])        # with the wide hand of 2 January it is taken
        with patch.object(gentle, "REACHING_LIGHT", False):                                  # as the hand was then
            row = gentle.take(dict(gentle.WAYS[1], gap=8, room=12), seen, true, (.9, 1.6))
        self.assertEqual((row["why"], row["inside"], row["good"]), ("missed", False, False))
        self.assertLess(math.dist(row["pose"][:2], true[:2]), 5)
        self.assertLess(row["end_tilt"], 1)

    def test_a_missed_handle_is_noticed_although_the_jaw_stops_at_its_own_end(self):
        """The one mug pulled over in the second check: its handle was seen 18 degrees off."""
        seen, true = (446.4, 126.3, 233.1), (448.4, 123.7, 215.1)
        for light, why in ((False, "missed"), (True, "blocked")):                           # the light hand stops before it closes
            with patch.object(gentle, "REACHING_LIGHT", light):
                row = gentle.drag(gentle.DRAGS[1], seen, true, (.85, 1.12))
            self.assertEqual((row["why"], row["inside"]), (why, False))
            self.assertLess(row["end_tilt"], 1)

    def test_a_knock_beside_the_place_is_no_reason_to_refuse_but_a_fall_is(self):
        def move(marks):
            def go(way, pose, true, physics, watch=None, trial=""):
                mark = 2 if trial == "strict" else marks[way].pop(0)
                return dict(ok=mark == 2, good=mark > 0, why="", inside=False, rise_mm=1., end_tilt=0. if mark else 60.)
            return go
        pick = lambda enough, **marks: gentle.best(move(marks), list(marks), (300., 0., 0.), map, enough)
        self.assertEqual(pick(5, a=[2, 2, 1, 2, 2, 2], b=[2] * 6), "b")
        self.assertEqual(pick(5, a=[2, 2, 1, 2, 2, 2], b=[2, 0, 2, 2, 2, 2]), "a")
        self.assertIsNone(pick(5, a=[2, 1, 1, 2, 2, 2], b=[2, 0, 2, 2, 2, 2]))
        self.assertEqual(pick(4, a=[2, 1, 1, 2, 2, 2]), "a")


if __name__ == "__main__":
    unittest.main()
