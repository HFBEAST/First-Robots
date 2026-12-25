"""The parts of the LIBERO comparison that need neither LIBERO nor the policy."""
import unittest

import numpy as np

from research.protocols import libero_clutter as c


class Pretend:
    """A floor where a run fails when a blocker is there (touched), or when something confusing is there and can be seen."""

    def __init__(self, blocking=(), confusing=(), hopeless=False):
        self.blocking, self.confusing, self.hopeless, self.calls = blocking, confusing, hopeless, []

    def run(self, ask, spots, there, draw, fill=None, off=None, stop=False):
        self.calls.append(dict(there=there, fill=fill, spots=np.array(spots), draw=tuple(draw)))
        touched = [k for k in there if k in self.blocking][:1]
        lost = self.hopeless or not fill and any(k in self.confusing for k in there)
        return dict(ok=not touched and not lost, done=not lost, touched=touched, steps=1)


def advice(floor, fill):
    return c.advise(floor, None, np.zeros((3, 3)), np.zeros((7, 3)), (0, 1, 2), [5], fill)


class Advice(unittest.TestCase):
    def test_painted_over_only_what_is_in_the_way_is_named(self):
        floor = Pretend(blocking=(2,), confusing=(0,))
        self.assertEqual(advice(floor, "behind"), ([2], 1 + c.VARIANTS))  # One failed preview names it, then all variants pass.
        self.assertEqual(advice(floor, None)[0], [0, 2])

    def test_without_erasing_the_smallest_choice_wins_and_costs_more_previews(self):
        floor = Pretend(blocking=(0, 1), confusing=(2,))
        take, used = advice(floor, None)
        # Keeping only the confusing thing touches nothing, so it takes SLIPS + 1 misses to rule it out.
        self.assertEqual((take, used), ([0, 1, 2], 7 + c.SLIPS + c.VARIANTS))
        self.assertLess(advice(floor, "behind")[1], used)

    def test_nothing_is_said_when_taking_away_does_not_help(self):
        self.assertIsNone(advice(Pretend(hopeless=True), "behind")[0])
        self.assertIsNone(advice(Pretend(hopeless=True), None)[0])

    def test_one_miss_by_chance_is_forgiven_one_touch_is_not(self):
        class Unlucky(Pretend):
            def run(self, *a, **k):
                got = super().run(*a, **k)
                return dict(got, **self.second) if len(self.calls) == 2 else got
        floor = Unlucky()
        floor.second = dict(ok=False, done=False, touched=[])
        self.assertEqual(advice(floor, "behind"), ([], c.VARIANTS))
        floor = Unlucky()
        floor.second = dict(ok=False, done=True, touched=[1])
        self.assertEqual(advice(floor, "behind"), ([1], 2 + c.VARIANTS))

    def test_a_free_floor_needs_nobody(self):
        self.assertEqual(advice(Pretend(), None), ([], c.VARIANTS))

    def test_the_variants_differ_in_position_and_draw(self):
        floor = Pretend()
        advice(floor, "behind")
        self.assertEqual(len({call["draw"] for call in floor.calls}), c.VARIANTS)
        first, *others = [call["spots"] for call in floor.calls]
        self.assertTrue(np.array_equal(first, np.zeros((3, 3))))
        for other in others:
            self.assertTrue(0 < np.abs(other[:, :2]).max() < .05)


class Places(unittest.TestCase):
    def test_things_keep_their_distance(self):
        own = [(0., 0., .04), (0., .26, .13), (-.15, -.2, .04)]
        for seed in range(20):
            rng = np.random.default_rng(seed)
            kinds = [str(k) for k in rng.choice(list(c.KINDS), 3, replace=False)]
            spots = c.draw_spots(rng, kinds, own)
            every = own + [(x, y, c.KINDS[k][2]) for (x, y, _), k in zip(spots, kinds)]
            for i, a in enumerate(every):
                for b in every[max(i + 1, len(own)):]:
                    self.assertGreater(np.hypot(a[0] - b[0], a[1] - b[1]), a[2] + b[2] + c.GAP)

    def test_layouts_take_the_tasks_in_turn_and_never_repeat(self):
        jobs = c.layouts(120, 7)
        self.assertEqual([j["task"] for j in jobs[:11]], [*range(10), 0])
        self.assertEqual(len({(j["task"], j["init"]) for j in jobs}), 120)

    def test_turning_twice_adds_up(self):
        self.assertTrue(np.allclose(c.times(c.spin(.3), c.spin(.5)), c.spin(.8)))


class Counting(unittest.TestCase):
    def test_touching_counts_as_failed_even_when_libero_says_done(self):
        good, bad = dict(ok=True, done=True, touched=[], steps=9), dict(ok=False, done=True, touched=[1], steps=9)
        advised = lambda end, **more: dict(dict(steps=[], taken=0, previews=3, end=end), **more)
        rows = [dict(direct=bad, wiped=good, empty=good, asked=advised("no advice"), both=advised("ran", run=good, steps=[[1]], taken=1))]
        self.assertEqual([c.outcome(rows[0], way) for way in c.WAYS], ["failed", "done", "refused", "done", "done"])
        got = c.summary(rows)
        self.assertEqual((got["direct"]["libero_success"], got["both"]["hands"], got["empty"]["hands"], got["both"]["at_once"]), (1, 1, 3, 0))

    def test_the_limits_see_a_clear_and_a_missing_effect(self):
        good, bad = dict(ok=True, done=True, touched=[], steps=9), dict(ok=False, done=False, touched=[1], steps=9)
        advised = lambda run, taken: dict(steps=[], taken=taken, previews=3, end="ran", run=run)
        row = lambda direct, wiped, both: dict(direct=direct, wiped=wiped, empty=good, asked=advised(good, 2), both=advised(both, 1))
        clear = c.limits([row(bad, bad, good)] * 6 + [row(bad, good, good)] * 6)
        self.assertEqual([v["met"] for v in clear.values()], [True] * 4)
        none = c.limits([row(good, good, bad)] * 12)
        self.assertEqual([v["met"] for v in none.values()], [False] * 4)


if __name__ == "__main__":
    unittest.main()
