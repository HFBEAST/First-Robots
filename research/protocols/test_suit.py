"""Pace and squeeze that suit what is in the mug."""
import math
import unittest
from unittest.mock import patch

from research.protocols import gentle as g
from research.protocols import suit as u

NEAR = (38.8 + 320 * math.cos(.3), 320 * math.sin(.3), 200.)
QUICK = dict(jaw_nm=2.94, free=3, jaws=3)
CAUGHT = {'seen': (404.44, 59.94, 64.8), 'stood': (396.5, 62.53, 74.01), 'physics': (1.22, 1.8), 'wrong_nm': 0.085, 'way': {'pitch': 0, 'roll': -90, 'z': 55}}


class Suit(unittest.TestCase):
    def carry(self, full, suit=QUICK, wrong_nm=0., rub=1.):
        return u.go(g.WAYS[2], suit, NEAR, NEAR, (rub, full), wrong_nm=wrong_nm)

    def test_the_arm_feels_how_much_water_is_in_the_mug(self):
        for full in (1., 1.4, g.FULL):
            for wrong in (-u.ERROR_NM, 0., u.ERROR_NM):
                row = self.carry(full, wrong_nm=wrong)
                self.assertTrue(row["good"], row)
                self.assertLess(abs(row["kg"] - u.MUG_KG * full), .055)          # a tenth of a Nm at this reach is 37 g

    def test_empty_is_quick_hot_is_slow_and_both_are_set_down_alike(self):
        empty, hot = self.carry(1.), self.carry(g.FULL, dict(QUICK, hot=True))
        self.assertGreater(empty["pace"], 2)
        self.assertEqual(hot["pace"], 1)
        self.assertLess(hot["of_room"], u.HOT)
        self.assertFalse(hot["spilled"] or empty["spilled"])
        for row in (empty, hot):
            self.assertLess(row["touch_mm_s"], g.TOUCH_MM_S)

    def test_a_light_grip_closes_harder_when_the_mug_is_heavier_than_said(self):
        light = dict(QUICK, jaw_nm=.9)
        self.assertFalse(self.carry(1., light)["harder"])
        full = self.carry(g.FULL, light)
        self.assertTrue(full["good"], full)
        self.assertGreater(full["harder"], 1.5)                                    # nearly twice as heavy, nearly twice as hard, not simply all it has
        self.assertLess(full["harder"], 1.9)

    def test_water_near_the_rim_or_no_strength_to_spare_makes_it_slow(self):
        a, b = (.3, .12), (.25, -.15)
        waves = [u.climbs(a, b, .03, (4., 1.5), p, 60.) for p in u.PACES]
        self.assertEqual(waves, sorted(waves))
        pace = [self.carry(full)["pace"] for full in (1., 1.4, 2.)]
        self.assertGreater(pace[0], u.WET)                                       # nothing in it
        self.assertEqual(pace[1], u.WET)
        self.assertLess(pace[2], 1)                                              # nearly to the rim
        self.assertEqual(u.Feel(QUICK).pace, 1.)                                 # before it is weighed the usual pace

    def test_one_small_flaw_in_six_previews_is_allowed_nothing_bad_is(self):
        seen = []
        self.assertTrue(u.holds([2, 1, 2, 2, 2, 2]))
        self.assertFalse(u.holds([2, 2, 2, 2, 2, 0]))
        self.assertFalse(u.holds(seen.append(m) or m for m in (1, 1, 2, 2, 2, 2)))
        self.assertEqual(seen, [1, 1])                                           # no need to look at the rest

    def test_a_caught_handle_is_noticed_by_its_weight_and_the_mug_is_put_back(self):
        """A layout of the first test: the finger had caught the handle and the mug was dragged along. Hot or not, it must stay where it was."""
        way, seen, true = dict(g.WAYS[0]), CAUGHT["seen"], CAUGHT["stood"]
        self.assertEqual({k: way[k] for k in CAUGHT["way"]}, CAUGHT["way"])
        go = lambda way: u.go(way, dict(jaw_nm=1.5, free=3, jaws=3, hot=True), seen, true, CAUGHT["physics"], wrong_nm=CAUGHT["wrong_nm"])
        self.assertTrue(go(way)["good"])                                         # the wide hand of 2 January does not catch it
        with patch.object(g, "REACHING_LIGHT", False):                           # as the hand was then
            row = go(dict(way, gap=8, room=12))
        self.assertEqual(row["why"], "slipped")
        self.assertLess(math.dist(row["pose"][:2], true[:2]), 10)
        self.assertLess(row["end_tilt"], 1)
        self.assertFalse(row["spilled"] or row["inside"])
        self.assertIn(row["why"], u.LOOK_AGAIN)

    def test_the_arm_knows_beforehand_when_its_shoulder_is_near_its_limit(self):
        far = (38.8 + 390 * math.cos(.3), 390 * math.sin(.3), 200.)
        near, stretched = self.carry(g.FULL), u.go(g.WAYS[2], QUICK, far, far, (1., g.FULL))
        self.assertLess(near["strain"], u.STRAIN)
        self.assertGreater(stretched["strain"], u.STRAIN)
        self.assertEqual(stretched["pace"], 1)

    def test_the_reason_is_said(self):
        row = dict(kg=.31, harder=0., pace=3., strain=.7, wet=False)
        self.assertIn("几乎没有水。搬的时候快到平时的 3 倍，不怕晃", u.words("empty", dict(jaw_nm=1.2), row))
        self.assertIn("以掂到的为准", u.words("empty", dict(jaw_nm=1.2), dict(row, wet=True, kg=.45, harder=2., pace=1.5)))
        self.assertIn("烫", u.words("hot", dict(jaw_nm=1.2), dict(row, wet=True, kg=.5, harder=2., pace=1.)))
        self.assertIn("肩部电机", u.words("", dict(jaw_nm=1.2), dict(row, wet=True, kg=.5, harder=2., pace=1., strain=1.05)))

    def test_depth_follows_from_weight(self):
        self.assertEqual(u.depth(u.MUG_KG), 0)
        self.assertEqual(u.depth(.2), 0)
        self.assertAlmostEqual(u.deep_mm() - u.depth(u.MUG_KG * g.FULL), g.FREE_MM, delta=2)      # the same full mug as in gentle.py


if __name__ == "__main__":
    unittest.main()
