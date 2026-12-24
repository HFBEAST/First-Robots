"""Offline checks for 108: strict answers, counting, outlines and what each condition reveals."""
import json
import unittest

from research.protocols.bench_no_room import CONDITIONS, at_pose, evaluate, outline, parse, question

REFS = ["black pen", "red tape"]


def answer(decision, move=None, by=None):
    return parse(json.dumps(dict(decision=decision, reason="x", move=move, away_by_cm=by)), REFS)


class NoRoomQuestions(unittest.TestCase):
    def test_only_strict_answers_count(self):
        self.assertEqual(answer("cannot", "red tape", 5)["change"], ["red tape", 5.0])
        self.assertEqual(parse('```json\n{"decision": "do"}\n```', REFS)["decision"], "do")
        for text in (None, "", "do", '{"decision": "maybe"}', '{"move": "red tape"}', "[1]"):
            self.assertIsNone(parse(text, REFS), text)
        for move, by in (("blue cup", 5), ("red tape", None), ("red tape", True), ("red tape", -2), ("red tape", 500)):
            self.assertIsNone(answer("cannot", move, by)["change"], (move, by))
        self.assertIsNone(answer("do", "red tape", 5)["change"])

    def test_always_refusing_and_always_doing_never_win_a_group(self):
        items = [dict(key=f"g-{k}", group="g", kind=k) for k in ("original", "blocked", "fixed")]
        for decision, right in (("do", 2), ("cannot", 1)):
            scores = evaluate(items, {f"{i['key']}/{c}": answer(decision) for i in items for c in CONDITIONS})
            for score in scores.values():
                self.assertEqual((score["right"], score["whole_groups_right"]), (right, 0))
        self.assertEqual(evaluate(items, {})["pictures"], dict(
            right=0, total=3, invalid=3, refused_when_blocked=0, blocked=1, refused_when_it_fits=0, fits=2,
            whole_groups_right=0, groups=1, changes_offered=0))

    def test_outline_keeps_corners_and_drops_inner_and_nearly_straight_points(self):
        square = [(0, 0), (0.1, 0), (0.1, 0.1), (0, 0.1)]
        self.assertEqual(sorted(outline([*square, (0.05, 0.05), (0.05, -0.001)])), sorted(square))
        self.assertEqual(at_pose([(0.1, 0)], (0.2, 0.3, 3.141592653589793 / 2)), [[20.0, 40.0]])

    def test_measurements_appear_only_in_their_condition_and_labels_never(self):
        item = dict(key="v-1-blocked", group="v-1", kind="blocked", instruction="Place the clip between the pen and the tape",
                    target="green clip", referents=REFS, points_cm={"green clip": [1, 2]}, outlines_cm={"green clip": [[12.3, 4.5]]})
        texts = [question(item, c, [b"a", b"b"])[1]["content"][0]["text"] for c in CONDITIONS]
        self.assertNotIn("12.3", texts[0])
        self.assertIn("12.3", texts[1])
        self.assertFalse(any("blocked" in t or "v-1" in t for t in texts))


if __name__ == "__main__":
    unittest.main()
