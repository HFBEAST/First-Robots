import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from research.protocols import stage_questions as sq

NOTE = sq.NOTES + "61-a.md"
DECISIONS = [dict(id="PD-1", decision="所有者同意"), dict(id="PD-2", decision=None)]


def entry(**change):
    return {**dict(local_time="2026-12-31T13:00:00+09:00", item="x", status="completed", done="…", worth="放大一倍误差，坏结局变多",
                   bar="PD-1", cause="夹爪里歪了，已排除相机误差：误差为零也在同一处失败", learning=[NOTE]), **change}


class StageQuestionsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / sq.NOTES).mkdir(parents=True)
        (self.root / NOTE).write_text("x", encoding="utf-8")
        (self.root / sq.NOTES / "62-b.md").write_text("x", encoding="utf-8")
        (self.root / sq.NOTES / "README.md").write_text("| 61 | [a](61-a.md) |", encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def stops(self, text, **change):
        with self.assertRaisesRegex(ValueError, text):
            sq.check_entry(entry(**change), DECISIONS, self.root)

    def test_a_full_answer_passes(self):
        sq.check_entry(entry(), DECISIONS, self.root)
        sq.check_entry(entry(bar="暂用 PD-2", cause="未验证：可能是摩擦", learning="无：只改了错别字"), DECISIONS, self.root)

    def test_the_slips_of_december_are_stopped(self):
        self.stops("learning", learning=None)                      # 27-31 December: twelve commits without a note
        self.stops("没有对应的决定", bar="失败不超过 10%")             # 24 December: a pass mark nobody was asked about
        self.stops("还没得到所有者确认", bar="PD-2")
        self.stops("没写排除了什么", cause="主要是相机误差")            # 30 December
        self.stops("worth", worth="")                              # 31 December: refining the camera first

    def test_a_limit_must_say_what_else_was_tried(self):
        late = "2026-12-31T20:00:00+09:00"
        self.stops("limit", local_time=late)
        sq.check_entry(entry(local_time=late, limit="试过十一种从上面夹的抓法，都碰到把手"), DECISIONS, self.root)
        sq.check_entry(entry(local_time=late, limit="无：没有说做不到"), DECISIONS, self.root)

    def test_a_limit_must_name_the_first_value_that_failed(self):
        late = dict(local_time="2027-01-02T13:00:00+09:00", manner="无：没有动作")
        self.stops("试到哪里才失败", **late, limit="39.5 厘米以外够不着，是手臂长度")          # passed on 2 January 2027; nothing farther had been tried
        for limit in ("试到 43.5 厘米还行，45.5 厘米失败", "只用过左边，右边还没试到头", "无：没有说做不到"):
            sq.check_entry(entry(**late, limit=limit), DECISIONS, self.root)

    def test_the_way_there_must_be_looked_at_too(self):
        late = dict(local_time="2026-12-31T23:00:00+09:00", limit="无：没有说做不到")
        self.stops("manner", **late)
        sq.check_entry(entry(**late, manner="手指有没有进杯口、水面升多少、落地多快，每次都量"), DECISIONS, self.root)

    def test_a_note_must_exist_and_be_listed(self):
        self.stops("不存在", learning=[sq.NOTES + "99-c.md"])
        self.stops("没有加进目录", learning=[sq.NOTES + "62-b.md"])
        self.stops("learning|不存在", learning="无")

    def test_a_growing_report_needs_a_new_entry(self):
        def git(*a): subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a], cwd=self.root, check=True, capture_output=True)
        state = dict(stage_questions_since="2026-12-31T12:00", autonomy=dict(log=[entry()], pending_decisions=DECISIONS))
        report = self.root / "research/reports/r.md"
        report.parent.mkdir(parents=True)
        report.write_text("a", encoding="utf-8")
        (self.root / "research/handoff.json").write_text(json.dumps(state), encoding="utf-8")
        git("init", "-q"), git("add", "-A"), git("commit", "-q", "-m", "x")
        sq.check_stages(state, self.root)
        report.write_text("a, and more found", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "没有新的"):
            sq.check_stages(state, self.root)
        state["autonomy"]["log"].append(entry())
        sq.check_stages(state, self.root)


if __name__ == "__main__":
    unittest.main()
