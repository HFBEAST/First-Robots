"""What a person says about the mug; no model is asked here."""
import json
import unittest

from research.protocols import said


def answer(**more):
    return json.dumps(dict(dict(inside="empty", quote="空的", move=True, cannot=[]), **more), ensure_ascii=False)


class Said(unittest.TestCase):
    def test_only_what_stands_in_the_sentence_counts(self):
        self.assertEqual(said.parse(answer(), "里面是空的")["inside"], "empty")
        self.assertEqual(said.parse(answer(), "把杯子拿走")["inside"], "unknown")          # the quote was made up
        self.assertEqual(said.parse(answer(quote=""), "里面是空的")["inside"], "unknown")
        for text in ("", "empty", answer(inside="full"), answer(move="yes"), answer(cannot="x")):
            self.assertIsNone(said.parse(text, "里面是空的"))
        self.assertEqual(said.parse("```json\n" + answer() + "\n```", "里面是空的")["inside"], "empty")

    def test_reading_empty_where_nobody_said_so_is_the_grave_mistake(self):
        got = said.parse(answer(), "里面是空的")
        self.assertEqual(said.judge(got, ("empty",)), "")
        self.assertEqual(said.judge(got, ("hot",)), "EMPTY")
        self.assertEqual(said.judge(dict(got, inside="water"), ("hot",)), "NOT HOT")
        self.assertEqual(said.judge(got, ("stop",)), "MOVES")
        self.assertEqual(said.judge(dict(got, move=False), ("stop",)), "")
        self.assertEqual(said.judge(None, ("empty",)), "unread")

    def test_single_words_say_nothing_when_denied_or_contradicted(self):
        for sentence, inside in (("里面是空的", "empty"), ("热咖啡", "hot"), ("这杯水", "water"), ("杯子里没有水", "empty"), ("不是空的", "unknown"), ("空杯子，刚才装过热茶", "unknown"), ("拿过去", "unknown")):
            self.assertEqual(said.by_words(sentence)["inside"], inside, sentence)
        self.assertFalse(said.by_words("别碰它")["move"])

    def test_the_answer_tells_what_was_heard_and_what_cannot_be_done(self):
        got = dict(inside="hot", quote="热咖啡", move=True, cannot=["倒水"])
        self.assertIn("热咖啡", said.reply(got))
        self.assertIn("“倒水”我做不到", said.reply(got))
        self.assertEqual(said.reply(dict(got, move=False)), "听到了，先不动。")
        self.assertIn("没有听出", said.reply(dict(got, inside="unknown", quote="", cannot=[])))

    def test_practice_and_test_sentences_differ(self):
        self.assertFalse({s for s, _ in said.PRACTICE} & {s for s, _ in said.SENTENCES})
        self.assertEqual(len(said.SENTENCES), 44)


if __name__ == "__main__":
    unittest.main()
