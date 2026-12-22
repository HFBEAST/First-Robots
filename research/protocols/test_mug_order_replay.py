"""099 visiting orders and scores with synthetic outcomes. No simulator steps."""
import unittest

from research.protocols import mug_order_replay as order


def walk(tiers, axes, score, accepted=None):
    seen = []

    def visit(t, a):
        seen.append((t, a))
        return score(t, a), (t, a) == accepted

    order.by_progress(tiers, axes, visit)
    return seen


class OrderTests(unittest.TestCase):
    def test_every_entry_is_tried_once_when_nothing_is_accepted(self):
        for score in (lambda t, a: (0, 0, 0), lambda t, a: (a, t, 0), lambda t, a: (-a, 0, t % 2)):
            seen = walk(4, 9, score)
            self.assertEqual(sorted(seen), [(t, a) for t in range(4) for a in range(9)])
            self.assertEqual(seen[:9], [(0, a) for a in range(9)])
            for a in range(9):  # A deeper tier never precedes a shallower one on the same axis.
                self.assertEqual([t for t, b in seen if b == a], [0, 1, 2, 3])

    def test_follows_the_axis_that_got_furthest(self):
        seen = walk(4, 9, lambda t, a: (9, 8, 2) if a == 4 else (9, 1, 0), accepted=(3, 4))
        self.assertEqual(seen[9:], [(1, 4), (2, 4), (3, 4)])

    def test_ties_keep_the_recorded_order(self):
        seen = walk(2, 3, lambda t, a: (1, 0, 0))
        self.assertEqual(seen, [(t, a) for t in range(2) for a in range(3)])

    def test_score_ranks_stage_then_copies(self):
        ok, bad = dict(landed=True), dict(landed=False)
        nominal = [dict(reason="held_contact_predicted:lift")]
        released = [dict(reason="forbidden_actual_penetration:withdraw")]
        one = dict(delivery=[ok, bad], **{"return": []})
        most = dict(delivery=[ok] * 8, **{"return": [dict(placed=True), dict(placed=False)]})
        scores = [order.progress(nominal, []), order.progress(released, []), order.progress(released, [one]),
                  order.progress(released, [one, most])]
        self.assertEqual(scores, sorted(scores))
        self.assertEqual(scores[-1], (order.RELEASED + 1, 8, 1))


if __name__ == "__main__":
    unittest.main()
