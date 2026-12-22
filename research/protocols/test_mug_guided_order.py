"""100 generator order and pair comparison with synthetic records. No simulator steps."""
from copy import deepcopy
import unittest

from research.protocols import mug_guided_order as guided
from research.protocols import mug_order_replay as replay

STAGES = replay.BEFORE_RELEASE


def tiers(n, axes, blocked=()):
    return [dict(radii=9 - t, count=axes, sites=[[t, a, 0] for a in range(axes)],
                 reachable=[(t, a) not in blocked for a in range(axes)]) for t in range(n)]


def attempt(site, level):
    return dict(path=dict(entry=site), reason="x:" + (STAGES[level] if level < len(STAGES) else "retreat"))


def drive(scans, level):
    """Play the planner's part: search tier 0, then each yielded entry."""
    row = dict(attempts=[attempt(s, level(0, a)) for a, s in enumerate(scans[0]["sites"])], checks=[])
    seen = [(0, a) for a in range(len(scans[0]["sites"]))]
    for scan in guided.one_by_one(row, scans):
        (a,) = [i for i, ok in enumerate(scan["reachable"]) if ok]
        t = scan["sites"][a][0]
        seen.append((t, a))
        row["attempts"].append(attempt(scan["sites"][a], level(t, a)))
    return seen


class OrderTests(unittest.TestCase):
    def test_matches_the_replayed_rule(self):
        for level in (lambda t, a: a % 3, lambda t, a: (a * 5 + t * 7) % 9, lambda t, a: 4):
            want = []
            replay.by_progress(4, 9, lambda t, a: want.append((t, a)) or ((level(t, a), 0, 0), False))
            self.assertEqual(drive(tiers(4, 9), level), want)

    def test_unreachable_entries_are_skipped_not_accepted(self):
        seen = drive(tiers(3, 3, blocked={(1, 2)}), lambda t, a: a)
        self.assertNotIn((1, 2), seen)
        self.assertEqual(len(seen), 8)
        self.assertEqual(seen[3], (2, 2))


class CompareTests(unittest.TestCase):
    def row(self, decision, entries, path=None):
        return dict(observation=1, direct=1, selection=1, decision=decision, feedback="f", timing=dict(wall_s=1.0),
                    attempts=[attempt([0, e, 0], 3) for e in entries], checks=[], calls=dict(n=len(entries)), hits={},
                    **(dict(path=path) if path else {}))

    def test_reports_a_lost_scene_and_keeps_going(self):
        out = guided.compare(self.row("landed", [0, 1], "p"), self.row("refused", [0]))
        self.assertTrue(out["lost"])
        self.assertEqual(out["computed"], [2, 1])

    def test_order_dependent_outcomes_are_rejected(self):
        a, b = self.row("landed", [0, 1], "p"), self.row("landed", [1, 0], "p")
        guided.compare(a, b)
        b = deepcopy(b)
        b["attempts"][0]["reason"] = "x:lift"
        with self.assertRaisesRegex(ValueError, "depends on the order"):
            guided.compare(a, b)

    def test_two_refusals_must_have_tried_the_same_entries(self):
        guided.compare(self.row("refused", [0, 1]), self.row("refused", [1, 0]))
        with self.assertRaisesRegex(ValueError, "Exhausted searches differ"):
            guided.compare(self.row("refused", [0, 1]), self.row("refused", [0]))


if __name__ == "__main__":
    unittest.main()
