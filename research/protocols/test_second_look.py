"""After the first bit of a lift or a drag the arm stands still and looks: what is not held well goes back to where it stood."""
import json
import math
import random
import unittest
from unittest.mock import patch

from research.protocols import among
from research.protocols import gentle as g
from research.protocols import second_look
from research.protocols import steel
from research.protocols import suit

SURE = 0., 0., 0., 0.                                       # a camera that sees it exactly
HOOK, QUICK = dict(steel.HOOKS[0], roll=6), dict(jaw_nm=2.2, free=2, jaws=2, hot=False)
ASKEW = (307.26, 175.03, 151.65), (314.69, 167.78, 142.03), (1.27, 1.451), .012             # seen, true, physics, the shoulder's error: a run of the check of 2 January that tipped over at the tray
DRAG = dict(kind="bar", pitch=30, roll=-90, z=30, gap=14, room=20, open=1., up=40)
BEHIND = (485.23, 88.28, 243.26), (477.06, 90.70, 242.79), (1.285, 1.46)                     # one that was pulled over


class SecondLook(unittest.TestCase):
    def tearDown(self):
        g.use({})

    def lift(self, eye, case=ASKEW):
        seen, true, physics, wrong = case
        return suit.go(HOOK, QUICK, seen, true, physics, "", wrong, None, eye)

    def test_a_mug_that_hangs_askew_goes_back_and_stands(self):
        row = self.lift(SURE)
        self.assertEqual(row["why"], "askew")
        self.assertGreater(row["hung"], g.ASKEW_DEG)
        self.assertLess(row["end_tilt"], 1)
        self.assertLess(math.dist(row["pose"][:2], ASKEW[1][:2]), 15)
        self.assertFalse(row["spilled"] or row["inside"])
        self.assertIn(row["why"], suit.LOOK_AGAIN)

    def test_without_the_look_the_same_mug_does_not_end_well(self):
        row = self.lift(None)
        self.assertFalse(row["good"])
        self.assertEqual(row["hung"], 0)

    def test_the_wrist_levels_a_heavy_mug(self):
        seen, true, physics = (314.69, 167.78, 142.03), (314.69, 167.78, 142.03), (1., 2.2)
        lean = []

        def watch(model, data, name):
            if name == "lower":
                lean.append(math.degrees(math.acos(data.xmat[model.body("task_cylinder").id].reshape(3, 3)[2, 2])))
        row = suit.go(HOOK, QUICK, seen, true, physics, "", 0., watch, SURE)
        self.assertTrue(row["good"])
        self.assertGreater(row["hung"], 6)
        self.assertGreater(abs(row["levelled"]), 6)
        self.assertLess(lean[0], 2)
        self.assertLess(row["tilt"], row["hung"] + 1)                                            # it never leans more on the way

    def test_a_mug_that_leans_along_the_finger_is_not_for_the_wrist(self):
        pose = 314.69, 167.78, 142.03
        h = math.atan2(pose[1], pose[0] - 1000 * g.BASE)
        row = self.lift((12 * math.cos(h), 12 * math.sin(h), 0., 0.), (pose, pose, (1., 1.2), 0.))           # the camera says so
        self.assertEqual(row["why"], "askew")
        self.assertLess(row["end_tilt"], 1)

    def test_a_mug_that_hangs_well_goes_on(self):
        pose = 314.69, 167.78, 142.03
        row = self.lift(SURE, (pose, pose, (1., 1.2), 0.))
        self.assertTrue(row["good"])
        self.assertLess(row["hung"], g.ASKEW_DEG)

    def test_the_mug_and_not_the_hand_comes_to_the_middle_of_the_tray(self):
        seen, true = (340.9, 79.6, 246.3), (341.6, 84.6, 250.)
        row, blind = (suit.go(steel.FROM_RIGHT[0], QUICK, seen, true, (1., 1.5), "", 0., None, eye) for eye in (SURE, None))
        self.assertTrue(row["good"])
        self.assertLess(row["off_mm"], 6)
        self.assertGreater(blind["off_mm"], row["off_mm"] + 1)

    def test_the_corrected_way_keeps_clear_of_what_it_saw(self):
        seen = 314.69, 167.78, 142.03
        g.use(HOOK)
        reach = lambda way: g.setup(way, seen, seen, None)[0]
        hangs = [seen[0] / 1000 + .012, seen[1] / 1000]
        self.assertEqual(set(g.beside_plan(reach(HOOK), HOOK, seen, hangs)), {"carry", "lower", "slowly down"})
        near = dict(HOOK, jaw=HOOK["open"], known=[("can", .36, .03, .061, .033, .033, .061, 0.)])
        self.assertEqual(g.beside_plan(reach(near), near, seen, hangs), {})

    def test_a_mug_that_does_not_come_along_is_let_go(self):
        seen, true, physics = BEHIND
        light = g.drag(DRAG, seen, true, physics, eye=SURE)                                         # stops at the handle already
        self.assertEqual(light["why"], "blocked")
        self.assertLess(math.dist(light["pose"][:2], true[:2]), 5)
        with patch.object(g, "REACHING_LIGHT", False):
            row, blind = (g.drag(DRAG, seen, true, physics, eye=eye) for eye in (SURE, None))
        self.assertEqual(row["why"], "left behind")
        self.assertLess(row["end_tilt"], 1)
        self.assertEqual(blind["why"], "tipped:draw")                                               # without the look

    def test_a_mug_that_comes_along_is_drawn_to_the_end(self):
        pose = 451.7, 133.7, 176.
        row = g.drag(dict(DRAG, z=40), pose, pose, eye=SURE)
        self.assertTrue(row["good"])
        self.assertGreater(row["came"], g.FOLLOWS * g.LOOK_MM)

    def test_a_hold_that_failed_twice_is_left_out(self):
        go = lambda why, way=HOOK: dict(why=why, way=way)
        self.assertEqual(among.worn([go("askew"), go("missed"), go("slipped")]), set())
        self.assertEqual(among.worn([go("askew"), go("askew"), go("askew", dict(HOOK, roll=0))]), {among.hold(HOOK)})

    def test_things_that_find_no_room_are_strewn_anew(self):
        with patch.object(among, "TRIES", 3000):                                                 # with no end to the trying this layout held up a check for half an hour
            self.assertEqual(len(among.strew(random.Random(0.91311477147055), "steel", (418.1, 167.0, 257.2), 4)), 4)

    def test_the_hand_does_not_follow_a_mug_that_slid_out(self):
        """The jaws shut above the mouth of the small mug; down again, as it was, they were inside it."""
        case = [c for c in json.loads(second_look.CASES.read_text(encoding="utf-8")) if c["cup"] == "small"][6]
        row = second_look.one(("small6 2", case, "8"))
        for eye in ("look", "blind"):
            self.assertEqual((row[eye]["why"], row[eye]["inside"], row[eye]["peak_n"]), ("slipped", False, 0.))
            self.assertLess(row[eye]["end_tilt"], 1)

    def test_each_mug_and_motion_of_the_check_runs(self):
        cases = json.loads(second_look.CASES.read_text(encoding="utf-8"))                         # the limit by weight was tried on the steel mug only, and broke the check on the small one
        for cup, move in (("steel", "lift"), ("small", "lift"), ("small", "drag")):
            row = second_look.one(("test", next(c for c in cases if (c["cup"], c["move"]) == (cup, move)), "test"))
            self.assertEqual(row["look"]["levelled"] != 0, cup == "steel", (cup, move))                # only the steel mug hangs on a finger

    def test_the_conditions_compare_the_same_lifts(self):
        fine = dict(why="", hung=1., came=0., good=True, badly=False, end_tilt=0., spilled=False, peak_n=0., touch_mm_s=9., inside=False)
        fell = dict(fine, good=False, badly=True, end_tilt=60., why="tipped:carry")
        back = dict(fine, good=False, why="askew")
        rows = [dict(cup=cup, move=move, look=look, blind=blind) for cup, move, look, blind in (("steel", "lift", fine, fine), ("steel", "lift", back, fell), ("steel", "lift", back, fine), ("small", "lift", fine, fine), ("small", "drag", fine, fine))]
        first = second_look.summary(rows)
        self.assertEqual((first["steel lift"]["stopped"], first["steel lift"]["for_nothing"], first["steel lift"]["blind"]["badly"], first["steel lift"]["look"]["badly"]), (2, 1, 1, 0))
        whole = dict(asked=[], done=True, put_back=False, badly=False, peak_n=0., touched=0., pressed=0., inside=False, touch_mm_s=9., goes=[1])
        self.assertTrue(all(ok for name, ok in second_look.met(first, [whole], (.5, .1)).items() if name != "for_nothing"))
        self.assertFalse(second_look.met(first, [whole], (.5, .1))["for_nothing"])                         # one of three
        self.assertFalse(second_look.met(first, [dict(whole, badly=True)], (.5, .1))["runs_badly"])


if __name__ == "__main__":
    unittest.main()
