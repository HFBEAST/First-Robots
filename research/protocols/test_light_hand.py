"""The open hand comes to the small mug with room on both sides and lightly, and never ends up inside it."""
import json
import math
import random
import unittest
from unittest.mock import patch

from research.protocols import among
from research.protocols import gentle as g
from research.protocols import light_hand as l
from research.protocols import real_mug_chain as chain
from research.protocols import second_look
from research.protocols import suit

CASES = json.loads(second_look.CASES.read_text(encoding="utf-8"))
SURE = 0., 0., 0., 0.


def found(k="242 2", seed=2027010206):
    """A go of the check of the second look, played again: that case, where the mug really stood, its weight and friction, the shoulder's error, the eye."""
    case, rng = CASES[int(k.split()[0])], random.Random(f"second look {seed} {k}")
    true = chain.seen(case["seen"], rng)
    return case, true, (rng.uniform(.5, 1.5), rng.uniform(1., g.FULL)), rng.uniform(-suit.ERROR_NM, suit.ERROR_NM)


class LightHand(unittest.TestCase):
    def tearDown(self):
        g.use({})

    def lift(self, light, opening, watch=None, true=None):
        """The one go in which a finger came inside the mug."""
        case, stood, physics, wrong = found()
        with patch.object(g, "REACHING_LIGHT", light):
            return suit.go(dict(case["way"], cup="small", **opening), case["suit"], case["seen"], true or stood, physics, "", wrong, watch, SURE)

    def test_the_finger_sat_on_the_rim_before_the_jaws_shut(self):
        high = []
        row = self.lift(False, l.BEFORE, lambda model, data, name: high.append(data.site_xpos[model.site("gripperframe").id][2]) if name == "meet" else None)
        self.assertEqual((row["why"], row["inside"]), ("missed", True))
        self.assertGreater(1000 * high[-1], found()[0]["way"]["z"] + 20)                          # it should have been at z
        self.assertGreater(row["hand_n"], 10)

    def test_seen_exactly_the_same_go_is_well(self):
        row = self.lift(False, l.BEFORE, true=found()[0]["seen"])
        self.assertEqual((row["good"], row["inside"]), (True, False))

    def test_a_light_hand_stops_on_the_rim_and_goes_back_up(self):
        row = self.lift(True, l.BEFORE)
        self.assertEqual((row["why"], row["inside"], row["peak_n"]), ("blocked", False, 0.))
        self.assertLess(row["hand_n"], 10)
        self.assertLess(row["end_tilt"], 1)
        self.assertLess(math.dist(row["pose"][:2], found()[1][:2]), 2)
        self.assertIn(row["why"], suit.LOOK_AGAIN)

    def test_a_finger_that_lifts_the_mug_by_its_handle_stops_closing(self):
        """Handle seen 17 degrees off, twice as wrong as usual: the finger shut below it, lifted the mug on one side and lifted the hand as well."""
        run = lambda: l.one(("183 0", CASES[183], 920, 2.))["now"]
        row = run()
        with patch.object(g, "CAUGHT_DEG", 90.):
            on = run()
        self.assertEqual((row["why"], on["why"], on["badly"]), ("missed", "missed", True))
        self.assertLess(row["tilt"], .6 * on["tilt"])
        self.assertFalse(row["badly"])

    def test_it_goes_back_round_the_things_as_it_came(self):
        case, round_ = found()[0], [g.HOME + [.3, 0., 0., 0., 0.], g.HOME + [.3, .2, 0., 0., 0.]]
        been = []
        row = self.lift(True, dict(l.BEFORE, come=round_, go=round_), lambda model, data, name: been.append((name, data.qpos[:5].copy())))
        self.assertEqual(row["why"], "blocked")
        for at in (*round_, g.HOME):
            self.assertLess(min(abs(q - at).max() for name, q in been if name == "away"), .05)

    def test_a_hand_opened_wide_has_room_for_the_same_error(self):
        row = self.lift(True, l.AFTER)
        self.assertEqual((row["good"], row["inside"]), (True, False))

    def test_every_hold_from_outside_leaves_more_room_than_it_is_seen_wrong(self):
        """8 mm stood here, although two days before 6 mm had been found too little for another hold: the number was kept, not the reason."""
        for way in g.WAYS:
            self.assertGreater(way["gap"], 3 * chain.ERROR[0] + 1000 * g.CUPS["small"].wall)

    def test_motors_have_their_full_strength_again_afterwards(self):
        limits = []
        self.lift(True, l.AFTER, lambda model, data, name: limits.append(float(model.actuator_forcerange[1, 1])) if name in ("down", "lift") else None)
        self.assertLess(min(limits), 1)
        self.assertAlmostEqual(limits[-1], 2.94, 2)

    def test_the_finger_through_the_handle_of_the_steel_mug_is_as_before(self):
        case = next(c for c in CASES if c["cup"] == "steel")
        rows = []
        for light in (False, True):
            with patch.object(g, "REACHING_LIGHT", light):
                rows.append(suit.go(dict(case["way"], cup="steel"), case["suit"], case["seen"], case["seen"], (1., 1.5), "", 0., None, SURE))
        self.assertEqual(rows[0], rows[1])

    def test_a_mug_that_slides_out_on_the_way_back_down_is_not_followed(self):
        """Twice as wrong as usual: put back because it did not hang as it should, it slid out on the way and a finger sank into its mouth."""
        case, rng = CASES[178], random.Random("second look 910 178 1")
        true = l.worse(case["seen"], chain.seen(case["seen"], rng), 2.)
        physics, wrong, eye = (rng.uniform(.5, 1.5), rng.uniform(1., g.FULL)), rng.uniform(-suit.ERROR_NM, suit.ERROR_NM), among.eye(rng)
        low = []
        go = lambda watch=None: suit.go(dict(case["way"], cup="small", **l.AFTER), case["suit"], case["seen"], true, physics, "", wrong, watch, eye)
        row = go()                                                                                 # the jaws notice already while closing
        self.assertEqual((row["why"], row["inside"]), ("missed", False))
        self.assertLess(row["end_tilt"], 1)
        with patch.object(g, "CAUGHT_DEG", 90.):
            row = go(lambda model, data, name: low.append((name, data.site_xpos[model.site("gripperframe").id][2])))
        self.assertEqual((row["why"], row["inside"]), ("slipped", False))
        self.assertLess(row["end_tilt"], 1)
        names = [name for name, _ in low]
        self.assertLess(names.index("back down"), names.index("away"))
        self.assertLess(names.index("away"), names.index("loosen"))                                # first up, then open

    def test_a_mug_put_back_by_its_handle_is_let_go_before_the_hand_goes_up(self):
        """Found by the first check: the jaws are nearly shut on a handle, that was taken for an empty hand, and the mug was lifted by it, 37 degrees."""
        names = []
        job = "272 16", CASES[272], l.SEED, 1.
        with patch.object(g, "drag", lambda *a, real=g.drag, **k: real(*a, **dict(k, watch=lambda model, data, name: names.append(name) if g.REACHING_LIGHT else None))):
            row = l.one(job)["now"]
        self.assertEqual(row["why"], "left behind")
        self.assertLess(row["tilt"], 3)
        self.assertLess(row["end_tilt"], 1)
        self.assertLess(names.index("loosen"), names.index("away"))

    def test_the_hand_leaves_a_handle_backwards_before_it_goes_up(self):
        """Left leaning 20 degrees on the finger by the first check, and by the program before."""
        job = "271 0", CASES[271], l.SEED, 1.
        self.assertEqual([l.one(job)["now"][k] for k in ("good", "badly")], [True, False])
        with patch.object(g, "OUT_MM", 0.):
            self.assertTrue(l.one(job)["now"]["badly"])

    def test_a_hold_that_met_the_mug_twice_is_left_out(self):
        way = g.WAYS[1]
        self.assertEqual(among.worn([dict(why="blocked", way=way)]), set())
        self.assertEqual(among.worn([dict(why="blocked", way=way)] * 2), {among.hold(way)})

    def test_each_motion_of_the_check_runs(self):
        for move in ("lift", "drag"):
            case = next(c for c in CASES if (c["cup"], c["move"]) == ("small", move))
            row = l.one(("test", case, "test", 1.))
            self.assertEqual(set(row["now"]), set(row["before"]))
        self.assertTrue(g.REACHING_LIGHT)

    def test_the_conditions(self):
        fine = dict(why="", good=True, inside=False, hard=False, badly=False, end_tilt=0., spilled=False, touch_mm_s=9., hand_n=1.)
        stopped = dict(fine, why="blocked", good=False)
        run = dict(badly=False, inside=False, touched=0, pressed=0, peak_n=0., touch_mm_s=9., asked=[], done=True, put_back=False, goes=[dict(hand_n=1.)])
        rows, runs = [dict(move="lift", now=fine, before=fine)] * 97 + [dict(move="lift", now=stopped, before=fine)] * 1 + [dict(move="lift", now=stopped, before=dict(fine, inside=True, good=False))] * 2, [run] * 20
        self.assertTrue(all(l.met(rows, runs).values()))
        broken = lambda *more, runs=runs: {k for k, v in l.met([*rows, *more], runs).items() if not v}
        self.assertEqual(broken(dict(move="lift", now=dict(fine, inside=True), before=fine)), {"inside"})
        self.assertEqual(broken(dict(move="lift", now=dict(fine, badly=True), before=fine)), {"badly"})
        self.assertEqual(broken(dict(move="lift", now=dict(stopped, end_tilt=20.), before=dict(fine, good=False))), {"stands"})
        self.assertEqual(broken(*[dict(move="lift", now=stopped, before=fine)] * 2), {"for_nothing"})
        self.assertEqual(broken(*[dict(move="lift", now=dict(fine, hard=True), before=fine)] * 12), {"hard"})
        self.assertEqual(broken(runs=[dict(run, goes=[dict(hand_n=12.)])] * 3 + runs), {"runs_hard"})


if __name__ == "__main__":
    unittest.main()
