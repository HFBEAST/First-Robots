"""The mug taken from outside, level and softly."""
import math
import unittest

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


if __name__ == "__main__":
    unittest.main()
