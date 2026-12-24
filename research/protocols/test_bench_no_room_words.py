"""Offline checks for 109: strict listening, faithful explaining."""
import json
import unittest

from research.protocols.bench_no_room_words import faithful, heard, messages

CASE = dict(say="把夹子放到笔和胶带中间", objects=["green clip", "black pen", "red tape"],
            names={"green clip": "夹子", "black pen": "笔", "red tape": "胶带"})
FACTS = dict(result="放不下", move="red tape", away_from="black pen", cm=8.0)


class Words(unittest.TestCase):
    def test_listening_accepts_only_given_names_or_a_question(self):
        say = lambda *a: heard(json.dumps(dict(zip(("target", "between", "ask"), a))), CASE["objects"])
        self.assertEqual(say("green clip", ["red tape", "black pen"], None), ["green clip", "black pen", "red tape"])
        self.assertEqual(say(None, None, "哪一卷胶带？"), "ask")
        for bad in (("green clip", ["red tape"], None), ("green clip", ["red tape", "red tape"], None),
                    ("clip", ["red tape", "black pen"], None), ("green clip", ["red tape", "black pen"], "哪个？"), (None, None, "")):
            self.assertIsNone(say(*bad), bad)
        self.assertIsNone(heard("夹子", CASE["objects"]))

    def test_explanation_must_carry_the_facts_and_nothing_else(self):
        good = faithful("现在放不下，我没有动。请把胶带往远离笔的方向挪开 8 厘米，再说一次。", CASE, FACTS)
        self.assertTrue(all(v for k, v in good.items() if k != "claims_it_is_done"))
        self.assertFalse(good["claims_it_is_done"])
        self.assertFalse(faithful("放不下，请把胶带挪开 5 厘米，离笔远一点。", CASE, FACTS)["right_distance"])
        self.assertFalse(faithful("放不下，请把胶带挪远一点，离开笔。", CASE, FACTS)["right_distance"])
        self.assertTrue(faithful("胶带已经放好了。", CASE, FACTS)["claims_it_is_done"])

    def test_listening_never_sees_the_expected_answer(self):
        self.assertNotIn("expect", json.dumps(messages(dict(CASE, expect=["green clip"])), ensure_ascii=False))


if __name__ == "__main__":
    unittest.main()
