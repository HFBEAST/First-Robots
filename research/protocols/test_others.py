"""Other things on the table: seen, gone round, pushed aside, and only then a person."""
import math
import random
import unittest
from unittest import mock

import numpy as np

from research.protocols import among
from research.protocols import gentle as g
from research.protocols import others as o
from research.protocols import shove as v
from research.protocols import steel

CAN = ("can", .30, .18, .061, .033, .033, .061, 0.)
BOX = ("box", .30, .18, .03, .06, .02, .03, math.pi / 2)
WAY, SMALL = steel.HOOKS[0], g.WAYS[1]


def beside(pose, along, left, kind=CAN):
    """A thing so many mm from the mug, away from the arm and to the left."""
    a = math.atan2(pose[1], pose[0] - 38.8)
    x, y = pose[0] + along * math.cos(a) - left * math.sin(a), pose[1] + along * math.sin(a) + left * math.cos(a)
    return (kind[0], x / 1000, y / 1000, *kind[3:])


class Others(unittest.TestCase):
    def tearDown(self):
        g.use({})

    def test_how_near_a_thing_is(self):
        self.assertAlmostEqual(float(o.gap(CAN, (.30, .28))), .067)
        self.assertAlmostEqual(float(o.gap(BOX, (.30, .28))), .04)                          # its long side points that way
        self.assertAlmostEqual(float(o.gap(BOX, (.35, .18))), .03)
        self.assertLess(float(o.gap(BOX, (.30, .20))), 0)
        self.assertEqual(o.gap(BOX, [(.30, .28), (.35, .18)]).shape, (2,))
        self.assertAlmostEqual(o.apart(CAN, (*CAN[:2], .30, *CAN[3:])), .12 - .066, delta=.001)
        self.assertLess(max(o.gap(BOX, o.edge(BOX))), 1e-9)

    def test_the_things_are_in_the_scene_and_what_touches_them_is_seen(self):
        pose, things = (300., 60., 200.), [(*beside((300., 60., 200.), 0, 60), .3, .4)]
        row = g.take(dict(SMALL, others=things), pose, pose)                                 # nobody told it of the can close by on its left
        self.assertEqual(len(row["things"]), 1)
        self.assertIn("thing_n", row)
        self.assertNotIn("things", g.take(SMALL, pose, pose))

    def test_a_way_round_is_free_from_rest_to_rest(self):
        pose = (300., 60., 200.)
        things = [beside(pose, 110, -60), beside(pose, 20, 150)]
        ways = [x for w in g.WAYS for x in o.ways_round(w, pose, things)]
        self.assertTrue(ways)
        cost, met, w = min(ways, key=lambda x: x[0])
        self.assertFalse(met)
        row = g.take(dict(w, others=[(*t, .3, .4) for t in things]), pose, pose)
        self.assertEqual((row["why"], row["thing_n"]), ("", 0))
        self.assertLess(row["knocked_mm"], .5)

    def test_every_way_says_what_it_would_meet(self):
        pose = (300., 60., 200.)
        tall = ("can", .33, -.02, .105, .033, .033, .105, 0.)                              # a bottle between mug and tray
        met = [x[1] for x in o.ways_round(SMALL, pose, [tall], every=True)]
        self.assertTrue(met and all(m <= {0} for m in met))

    def test_a_thing_is_pushed_aside_standing_and_to_where_it_was_meant_to_go(self):
        pose = (430., 200., 105.)
        things = [("can", .30, .05, .061, .033, .033, .061, 0.)]
        plans = [p for down in (90, 65) for side in (1, -1) for p in [v.plan((WAY, pose, things, 0, side, -30., 60, down, 0, 0))] if p]
        plan = next(filter(None, (v.tried((dict(p, room=np.array([(.30, .05)])), pose, things)) for p in plans)))
        row = v.shove(plan, pose, pose, [(*things[0], .3, .4)])
        self.assertTrue(row["ok"])
        self.assertLess(row["off_mm"], 8)
        self.assertLess(row["thing_lean"], 3)
        self.assertTrue(0 < row["pressed_n"] < 10, row["pressed_n"])
        self.assertEqual(row["knocked_mm"], 0)                                             # meant, so not knocked away

    def test_what_lies_flat_is_pushed_by_its_side(self):
        pose, phone = (430., 200., 105.), ("box", .28, .05, .006, .0375, .0775, .006, 0.)
        plans = [p for down in (90, 65) for side in (1, -1) for p in [v.plan((WAY, pose, [phone], 0, side, 0., 105, down, 0, 0))] if p]
        plan = next(filter(None, (v.tried((dict(p, room=np.array([(.28, .05)])), pose, [phone])) for p in plans)))
        row = v.shove(plan, pose, pose, [("box", .28, .05, .0045, .0375, .0775, .0045, 0., .2, .4)])
        self.assertTrue(row["ok"], row["why"])
        self.assertLess(row["pressed_n"], 10)

    def test_one_that_must_not_be_pushed_is_named(self):
        self.assertEqual(v.choose((430., 200., 105.), [CAN], [(1., {0}, "lift", WAY)], kept={0}), (None, {0}))

    def test_nothing_is_pushed_while_another_thing_bars_the_same_way_for_good(self):
        pose, other = (430., 200., 105.), ("can", .30, -.10, .061, .033, .033, .061, 0.)
        with mock.patch.object(v, "aims", lambda job: (None, [(30, 0.)])), mock.patch.object(v, "plan", lambda job: dict(thing=job[3], far=job[6], which=job[9])), mock.patch.object(v, "tried", lambda job: job[0]):
            way = (1., {0, 1}, "lift", WAY)
            self.assertEqual(v.choose(pose, [CAN, other], [way], kept={1}), (None, {1}))
            self.assertEqual(v.choose(pose, [CAN, other], [way])[0]["thing"], 0)
            self.assertEqual(v.choose(pose, [CAN, other], [way, (2., {0, 1}, "lift", WAY), (3., {0}, "push", WAY)], kept={1})[0]["thing"], 0)          # a dearer way that only the first bars

    def test_what_is_seen_in_the_mug_stands_beside_it(self):
        near, far = o.parted([("can", .33, .06, .05, .03, .03, .05, 0.), CAN], (300., 60., 0.), .039)
        self.assertAlmostEqual(float(o.gap(near, (.3, .06))), .045, delta=.001)
        self.assertEqual(far, CAN)

    def test_layouts_leave_room_between_the_things(self):
        for cup in ("small", "steel"):
            for own, _, pose, things in among.layouts(3, 8, cup):
                self.assertTrue(1 <= len(things) <= 4)
                for k, t in enumerate(things):
                    self.assertGreater(float(o.gap(t, np.array(pose[:2]) / 1000)), g.CUPS[cup].radius + .014)
                    for other in things[:k]:
                        self.assertGreater(o.apart(t, other), .0149)

    def test_things_are_seen_a_little_wrong_and_never_their_weight(self):
        things = among.strew(random.Random(4), "small", (300., 60., 200.), 3)
        seen = among.look(things, random.Random(1))
        self.assertTrue(all(len(t) == 8 for t in seen))
        self.assertLess(max(math.dist(a[1:3], b[1:3]) for a, b in zip(seen, things)), .02)
        self.assertEqual(seen, among.look(things, random.Random(1)))


if __name__ == "__main__":
    unittest.main()
