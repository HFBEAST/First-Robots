"""The large model's remarks are only used as far as the record bears them out."""
import json
import unittest
from unittest import mock

from research.protocols import gentle as g
from research.protocols import way_critic as c

TABLE = [dict(phase="grip", press_outer_wall_n=40.), dict(phase="release", landing_speed_mm_s=60., seconds=2.)]


def said(*minds):
    return json.dumps(dict(minds=[dict(signal=s, phases=p, at_most=n, mind=m, why="") for s, p, n, m in minds], not_measured=["x"]))


class Remarks(unittest.TestCase):
    def test_only_what_the_record_shows_is_kept(self):
        kept, dropped, more = c.checks("好的 " + said(("landing_speed_mm_s", ["release"], 20, 2), ("tilt_deg", ["carry"], 5, 3), ("landing_speed_mm_s", ["release"], 80, 2), ("smell", ["grip"], 0, 3), ("seconds", ["nap"], 0, 3)), TABLE)
        self.assertEqual([(m["signal"], m["at_most"]) for m in kept], [("landing_speed_mm_s", 20)])
        self.assertEqual((len(dropped), more), (4, ["x"]))
        self.assertIsNone(c.checks("没有", TABLE))

    def test_half_of_the_answers_must_agree_and_the_middle_number_counts(self):
        answers = [[dict(signal="tilt_deg", phases=["lift"], at_most=n, mind=2, why="")] for n in (2, 5, 9)] + [[dict(signal="seconds", phases=["lift"], at_most=1, mind=1, why="")]]
        new = c.merge(answers, [])
        self.assertEqual([(m["signal"], m["at_most"], m["named_by"]) for m in new], [("tilt_deg", 5, "3/4")])
        self.assertEqual(c.merge(answers, new), [])

    def test_a_limit_holds_for_the_whole_way_and_the_unacceptable_rules_a_way_out(self):
        listed = [dict(signal="landing_speed_mm_s", at_most=20, mind=2, why=""), dict(signal="press_outer_wall_n", at_most=30, mind=3, why="")]
        soft = [dict(phase="lower", landing_speed_mm_s=50., press_outer_wall_n=20.)]
        rows = [dict(way=1, table=TABLE), None, dict(way=2, table=soft)]
        self.assertEqual(c.pick(rows, [])["way"], 1)
        self.assertEqual(c.pick(rows, listed)["way"], 2)
        self.assertIsNone(c.pick(rows[:2], listed))
        self.assertEqual(len(c.broken(soft, listed)), 1)                  # landed in another part of the way than the one it was said of

    def test_the_owners_rules_stand_whatever_the_model_says(self):
        ends = dict(good=True, why="", fell=False, peak_n=0.)
        calls, answer = [], lambda way: ends

        def do(way, seen, true, physics=None):
            calls.append(way)
            return answer(way), type("R", (), {"table": lambda self: [dict(phase="lift", tilt_deg=way["tilt"])]})()
        with mock.patch.object(c, "do", do):
            a, b = (dict(kind="body", jaw_nm=nm, tilt=1., name=n) for nm, n in ((.9, "a"), (None, "b")))
            answer = lambda way: dict(ends, peak_n=11.)
            self.assertIsNone(c.preview((a, 0, 0)))                            # a hard knock is not "done well"
            self.assertEqual(c.misses(a, (0, 0, 0), []), 6)
            self.assertAlmostEqual(calls[-1]["jaw_nm"], .9 * c.SPARE)        # tried with a weaker jaw than it will have
            answer = lambda way: dict(ends, good=False, why="not standing in the tray")
            self.assertEqual(c.misses(a, (0, 0, 0), []), 9)
            answer = lambda way: dict(ends, good=False, why="missed") if way["name"] == "a" and len(calls) % 6 == 0 else ends
            calls.clear()
            self.assertEqual(c.choose((0, 0, 0), [dict(signal="tilt_deg", at_most=5, mind=3)], [dict(way=a, table=[]), dict(way=b, table=[])])["name"], "b")
            a["tilt"] = b["tilt"] = 9.
            answer = lambda way: ends
            self.assertIsNone(c.choose((0, 0, 0), [dict(signal="tilt_deg", at_most=5, mind=3)], [dict(way=a, table=[]), dict(way=b, table=[])]))

    def test_old_and_new_motion_are_recorded_alike(self):
        from research.protocols import pick_a_way as pw

        pose = 260., 40., 150.
        old, record = c.do(pw.ordered(pose)[0], pose, pose)
        self.assertTrue(old["good"] and old["inside"])
        self.assertGreater(c.worst(record.table(), "press_inner_wall_n"), 5)
        self.assertGreater(c.worst(record.table(), "gripper_below_top_edge_within_opening_mm"), 10)
        hard, soft = (c.do(dict(g.WAYS[2], jaw_nm=nm), pose, pose) for nm in (None, 1.5))
        for row, record in (hard, soft):
            self.assertTrue(row["good"])
            self.assertEqual(c.worst(record.table(), "press_inner_wall_n"), 0)
            self.assertLess(c.worst(record.table(), "tilt_deg"), 3)
        self.assertLess(c.worst(soft[1].table(), "press_outer_wall_n"), .7 * c.worst(hard[1].table(), "press_outer_wall_n"))


if __name__ == "__main__":
    unittest.main()
