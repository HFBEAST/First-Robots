"""The big steel mug: brought round, lifted by its handle, put back when it is too heavy."""
import math
import unittest
from unittest import mock

from research.protocols import gentle as g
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
        self.assertEqual(steel.rest(at(310, 100), 1), 0)
        self.assertGreater(steel.rest(at(310, 0), 1), steel.rest(at(310, 50), 1))
        self.assertLess(steel.rest(at(310, 0), -1), steel.rest(at(310, 50), -1))

    def test_swept_along_its_side_the_mug_rolls_and_the_handle_comes_round(self):
        """Towards the arm on one side or away from it on the other: the same sense of turning. Nothing tips, nothing knocks."""
        for side, like, sign in ((40, dict(side=1, begin=5, far=-70, press=65, pitch=38), 1), (-40, dict(side=-1, begin=5, far=-70, press=65, pitch=38), -1), (-80, dict(side=1, begin=-25, far=90, press=25, pitch=38), -1)):
            row = sweep(at(320 if abs(side) < 50 else 300, side, 17 if side != -40 else 28), **like)            # the sweep on the right side needs room beside the tray
            self.assertTrue(row["ok"], row)
            self.assertGreater(sign * row["by"], 25)
            self.assertLess(row["tilt"], 5)
            self.assertEqual(row["peak_n"], 0)

    def test_held_by_the_handle_it_is_turned_on_its_foot(self):
        pose = at(320, 141, 26)
        way = next(w for w in steel.turns(pose) if (w["pitch"], w["side"], w["z"], w["flip"]) == (60, -1, 97, False))
        row = steel.turned(way, pose, pose, (1., 1.8))
        self.assertTrue(row["good"], row)
        self.assertLess(steel.rest(row["pose"]), steel.rest(pose))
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
