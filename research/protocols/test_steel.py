"""The big steel mug: brought round, lifted by its handle, put back when it is too heavy."""
import math
import unittest
from unittest import mock

from research.protocols import gentle as g
from research.protocols import mug_moves as mm
from research.protocols import outcome_check as oc
from research.protocols import real_mug_chain as chain
from research.protocols import steel
from research.protocols import suit

QUICK = dict(jaw_nm=2.94, free=3, jaws=3)


def at(r, side, out=17.):
    """A place `r` mm from the arm's axis; the handle `side` degrees from straight away."""
    a = math.radians(out)
    return 38.8 + r * math.cos(a), r * math.sin(a), (out + side) % 360


def sweep(pose, **like):
    way = next(w for w in steel.rolls(pose) if all(w[k] == v for k, v in like.items()))
    return steel.rolled(way, pose, pose, (1., steel.FULL))


class Steel(unittest.TestCase):
    def tearDown(self):
        g.use({})                                                                     # the small mug again, for the other tests

    def test_where_the_handle_points_seen_from_the_arm(self):
        r, out, side = steel.polar(at(310, -95))
        self.assertAlmostEqual(r, 310, delta=.3)
        self.assertAlmostEqual(side, -95, delta=.1)
        self.assertTrue(steel.liftable(at(310, 100)))
        self.assertFalse(steel.liftable(at(310, -100)) or steel.liftable(at(360, 100)))

    def test_the_goes_are_counted_back_from_where_it_can_be_lifted(self):
        self.assertEqual(mm.goes(at(310, 100)), 1)
        self.assertLess(mm.goes(at(310, 50, 25)), mm.goes(at(310, 0, 25)))                # the handle farther round
        self.assertLess(mm.goes(at(310, 50, 25)), mm.goes(at(365, 50, 25)))                # farther away
        self.assertLess(mm.goes(at(365, 150)), 5)                                          # pulled by the handle
        self.assertEqual(mm.goes(at(430, 100)), mm.MOST)                                  # out of reach
        for pose in (at(250, 20), at(300, 0, 10), at(360, 0, 25)):
            after = [mm.pushed(next(p for p in mm.pushes() if p["way"] == w), *steel.polar(pose)) for w in mm.onward(pose)]
            self.assertTrue(after)
            self.assertTrue(all(mm.between(mm.values(), *map(float, a)) < mm.goes(pose) for a in after))

    def test_pushed_low_it_slides_away_from_the_arm_and_away_from_the_tray(self):
        """Empty or full, as slippery or as rough as a table may be; it does not lean, and the hand does not meet the tray."""
        for pose, axis, least in ((at(250, 20, 20), 0, 35), (at(300, 30, 8), 1, 20)):
            way = next(p["way"] for p in mm.pushes() if p["does"][axis] > least + 10 and p["way"]["side"] < 0 < p["way"]["far"] and steel.swept(p["way"], pose))
            for physics in ((.5, 1.), (1.5, steel.FULL)):
                row = steel.rolled(way, pose, pose, physics)
                (r, out, _), (r2, out2, _) = steel.polar(pose), steel.polar(row["pose"])
                self.assertGreater((r2 - r, math.radians(out2 - out) * r)[axis], least, row)
                self.assertLess(row["tilt"], 5)
                self.assertLessEqual(row["peak_n"], oc.HARD_N)

    def test_far_away_it_is_pulled_nearer_by_its_handle(self):
        pose = at(375, 150, 22)
        ways = [w for w in map(steel.routed, steel.turns(pose), [pose] * 99) if w]
        rows = [steel.turned(w, pose, pose, (1., 1.8)) for w in ways[:3]]
        best = min(rows, key=lambda row: steel.polar(row["pose"])[0])
        self.assertTrue(best["good"], best)
        self.assertLess(steel.polar(best["pose"])[0], 350)
        self.assertLess(best["tilt"], 10)

    def test_only_the_big_mug_slides_on_a_table_of_its_own_friction(self):
        for cup, slides in (("steel", g.SLIDE), ("small", 1.)):
            way = dict(cup=cup, kind="bar", pitch=52, side=1, z=60, gap=12, room=16, open=1., roll=0, up=30)
            g.use(way)
            task = g.setting(way, at(305, 103))
            model, _ = g.scene(task, [*task["initial_qpos_rad"][:5], .5], 120.)
            floor, hand = model.geom("floor").id, model.geom("fixed_jaw_box1").id
            self.assertAlmostEqual(model.geom_friction[floor, 0], slides)
            self.assertEqual(model.geom_friction[hand, 0], 1)
            self.assertEqual(model.geom_priority[hand] > model.geom_priority[floor], True)

    def test_swept_along_its_side_the_mug_rolls_and_the_handle_comes_round(self):
        """Towards the arm on one side or away from it on the other: the same sense of turning. Nothing tips, nothing knocks."""
        for side, like, sign in ((40, dict(side=1, begin=5, far=-70, press=65, pitch=38), 1), (-40, dict(side=-1, begin=5, far=-70, press=65, pitch=38), -1), (-80, dict(side=1, begin=-25, far=90, press=25, pitch=38), -1)):
            row = sweep(at(320 if abs(side) < 50 else 300, side, 17 if side != -40 else 28), **like)            # the sweep on the right side needs room beside the tray
            self.assertIn(row["why"], ("", "not turned"))                                   # whether it is worth a go depends on where the handle is then
            self.assertGreater(sign * row["by"], 18)
            self.assertLess(row["tilt"], 5)
            self.assertEqual(row["peak_n"], 0)

    def test_held_by_the_handle_it_is_turned_on_its_foot(self):
        pose = at(320, 141, 26)
        way = next(w for w in steel.turns(pose) if (w["pitch"], w["side"], w["z"], w["flip"]) == (60, -1, 97, False))
        row = steel.turned(way, pose, pose, (1., 1.8))
        self.assertTrue(row["good"], row)
        self.assertLess(mm.goes(row["pose"]), mm.goes(pose))
        self.assertLess(row["tilt"], 10)

    def test_one_finger_through_the_handle_lifts_it_and_no_finger_is_inside(self):
        pose = at(305, 103)
        row = suit.go(steel.HOOKS[0], QUICK, pose, pose, (1., 1.))
        self.assertTrue(row["good"], row)
        self.assertFalse(row["inside"])
        self.assertLess(row["tilt"], 10)

    def test_too_heavy_for_the_way_to_the_tray_it_is_put_back(self):
        pose = at(305, 103)
        row = suit.go(steel.HOOKS[0], QUICK, pose, pose, (1., steel.FULL))
        self.assertEqual(row["why"], "heavy")
        self.assertLess(math.dist(row["pose"][:2], pose[:2]), 30)                      # the arm gives way under the weight; it looks again afterwards
        self.assertLess(row["end_tilt"], oc.TILT_DEG)
        self.assertFalse(row["spilled"])
        self.assertLess(abs(row["kg"] - .3 * steel.FULL), .08)

    def test_out_of_reach_is_said_at_once_and_a_person_is_asked_for_the_least(self):
        self.assertEqual(steel.choose(at(430, 100)), (None, "far", None))
        with mock.patch.object(steel, "choose", lambda *a: ("lift", {}, {})):
            far = steel.ask(at(430, 100), "far")
            self.assertAlmostEqual(steel.polar(far)[0], 320, delta=.5)
            self.assertAlmostEqual(steel.polar(far)[2], 100, delta=.5)                # only nearer
            self.assertAlmostEqual(steel.polar(steel.ask(at(310, 0), "behind"))[2], steel.SIDE, delta=.5)        # near enough: turned
        with mock.patch.object(steel, "choose", lambda *a: (None, "no way", None)):
            self.assertIsNone(steel.ask(at(430, 100), "far"))

    def test_the_tray_is_kept_clear(self):
        x, y = (1000 * v for v in chain.TRAY)
        self.assertAlmostEqual(steel.beside_tray((x, y + 76 + 47.5 + 20, 0)), 20, delta=.1)
        self.assertLess(steel.beside_tray((x, y, 0)), 0)


if __name__ == "__main__":
    unittest.main()
