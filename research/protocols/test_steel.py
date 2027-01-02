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

QUICK, PLAIN = dict(jaw_nm=2.94, free=3, jaws=3), dict(jaw_nm=2.94, free=1, jaws=1)       # from the right and far out the quick one misses: the previews of suit.choose find that


def at(r, side, out=17.):
    """A place `r` mm from the arm's axis; the handle `side` degrees from straight away."""
    a = math.radians(out)
    return 38.8 + r * math.cos(a), r * math.sin(a), (out + side) % 360


class Steel(unittest.TestCase):
    def tearDown(self):
        g.use({})                                                                     # the small mug again, for the other tests

    def test_where_the_handle_points_seen_from_the_arm(self):
        r, out, side = steel.polar(at(310, -95))
        self.assertAlmostEqual(r, 310, delta=.3)
        self.assertAlmostEqual(side, -95, delta=.1)
        self.assertTrue(steel.liftable(at(310, 100)))
        self.assertTrue(steel.liftable(at(330, -125)))                                    # from the right as well, and far out: both were once written off untried
        self.assertTrue(steel.liftable(at(425, 105)) and steel.liftable(at(425, -125)))
        self.assertFalse(steel.liftable(at(310, 0)) or steel.liftable(at(460, 100)))

    def test_the_goes_are_counted_back_from_where_it_can_be_lifted(self):
        self.assertEqual(mm.goes(at(330, 100)), mm.lift(330))
        self.assertGreater(mm.goes(at(420, 100)), mm.goes(at(330, 100)))                  # one more to draw it nearer, should it be heavy
        self.assertEqual(mm.goes(at(460, 0)), mm.MOST)                                    # out of reach
        for pose in (at(250, 20), at(300, 0, 10), at(360, 0, 25), at(330, 180, 25)):
            ends = [mm.after(mm.values(), next(p for p in mm.pushes() if p["way"] == w), *map(float, steel.polar(pose))) for w in mm.onward(pose)]
            self.assertTrue(ends)
            self.assertLess(max(ends), mm.goes(pose))
            self.assertLess(1 + min(ends), 4.5)

    def test_most_places_within_reach_are_at_most_four_goes_from_the_tray(self):
        """The owner's count: the right distance, the right angle, then lift."""
        r, out, side = mm.np.meshgrid(mm.R, mm.OUT, mm.SIDE, indexing="ij")
        there = mm.allowed(r, out, 2) & (r <= steel.REACH)
        self.assertGreater((mm.values()[there] <= 4.5).mean(), .8)

    def test_one_long_push_brings_the_handle_round(self):
        """Empty or full, as slippery or as rough as a table may be: it turns far, does not lean, and hardly minds being nearly against the tray."""
        for pose, side in ((at(330, 0, 25), -1), (at(330, 0, 25), 1), (mm.beside(5, 330, 0), -1)):
            way = next(p["way"] for p in mm.pushes() if p["way"]["side"] == side and p["way"]["press"] == 160 and abs(p["does"][2]) > 60 and steel.swept(p["way"], pose))
            for physics in ((.5, 1.), (1.5, steel.FULL)):
                row = steel.rolled(way, pose, pose, physics)
                self.assertGreater(side * row["by"], 45, row)
                self.assertLess(row["tilt"], 5)
                self.assertLessEqual(row["peak_n"], oc.HARD_N)

    def test_far_away_it_is_drawn_nearer_by_a_finger_through_its_handle(self):
        for side in (105, -125):
            pose = at(420, side, 20)
            row = steel.hauled(dict(steel.hooks(pose)[0], ease=1.5), pose, pose, (1., steel.FULL))
            self.assertTrue(row["good"], row)
            self.assertAlmostEqual(steel.polar(row["pose"])[0], steel.FAR, delta=20)
            self.assertLess(row["tilt"], 5)

    def test_too_heavy_far_away_is_not_yet_too_heavy(self):
        heavy = dict(why="heavy", kg=.5)
        self.assertTrue(steel.nearer_first(heavy, 400))
        self.assertFalse(steel.nearer_first(heavy, 330) or steel.nearer_first(dict(heavy, kg=.85), 400) or steel.nearer_first(dict(heavy, why=""), 400))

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

    def test_one_finger_through_the_handle_lifts_it_and_no_finger_is_inside(self):
        for pose, how in ((at(305, 103), QUICK), (at(330, -125), QUICK), (at(420, -125), PLAIN), (at(430, 110), PLAIN)):
            row = suit.go(steel.hooks(pose)[0], how, pose, pose, (1., 1.))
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
        self.assertEqual(steel.choose(at(470, 100)), (None, "far", None))
        with mock.patch.object(steel, "choose", lambda *a: ("lift", {}, {})):
            far = steel.ask(at(470, 100), "far")
            self.assertAlmostEqual(steel.polar(far)[0], 330, delta=.5)
            self.assertAlmostEqual(steel.polar(far)[2], 100, delta=.5)                # only nearer
            self.assertAlmostEqual(steel.polar(steel.ask(at(310, 10), "no way"))[2], steel.SIDE, delta=.5)        # near enough: turned, the shorter way round
            self.assertAlmostEqual(steel.polar(steel.ask(at(310, -60), "no way"))[2], steel.RIGHT, delta=.5)
        with mock.patch.object(steel, "choose", lambda *a: (None, "no way", None)):
            self.assertIsNone(steel.ask(at(470, 100), "far"))

    def test_the_tray_is_kept_clear(self):
        x, y = (1000 * v for v in chain.TRAY)
        self.assertAlmostEqual(steel.beside_tray((x, y + 76 + 47.5 + 20, 0)), 20, delta=.1)
        self.assertLess(steel.beside_tray((x, y, 0)), 0)


if __name__ == "__main__":
    unittest.main()
