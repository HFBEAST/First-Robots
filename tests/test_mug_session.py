from dataclasses import replace
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
AVAILABLE = importlib.util.find_spec("mujoco") and importlib.util.find_spec("numpy")
if AVAILABLE:
    from first_robots.mug_session import MugSession, placed


def session(*answers, yaw=180):
    return MugSession(Mock(side_effect=[dict(text=text, eos=True) for text in answers]), yaw)


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class MugSessionTests(unittest.TestCase):
    def test_delayed_confirmation_does_not_consume_replacement(self):
        s = session("搬杯|甲|杯把", "补充|乙|未提")
        s.turn("杯子只抓杯把放甲区")
        old = s.plan
        s.turn("改放乙区")
        new = s.plan
        self.assertGreater(new.revision, old.revision)
        for invalid in (old, replace(new), None):
            reply = s.confirm(invalid)
            self.assertEqual(reply["status"], "stale_confirmation")
            self.assertIs(s.plan, new)
            self.assertFalse(reply["motion_started"] or s.trace or s.closed)
        self.assertTrue(s.confirm(new)["completed"])
        self.assertLess(s.trace["cylinder_center_m"][-1, 1], 0)
        self.assertEqual(s.confirm(new)["status"], "stale_confirmation")
        self.assertEqual(s.infer.call_count, 2)

    def test_cancelled_plan_has_no_authority(self):
        s = session("搬杯|甲|杯把")
        self.assertEqual(s.turn("杯子送到甲区")["status"], "ready")
        old = s.plan
        self.assertEqual(s.turn("取消")["status"], "cancelled")
        self.assertEqual(s.confirm(old)["status"], "stale_confirmation")
        self.assertFalse(s.trace or s.closed or s.plan)

    def test_two_names_need_explicit_replacement_and_matching_intent(self):
        s = session("搬杯|甲|杯把", "补充|乙|未提", "补充|甲|未提")
        s.turn("杯子送到甲区，只碰杯把")
        r = s.turn("别往甲区送了，放乙区去。")
        self.assertEqual((r["zone"], r["part"], r["restriction"]), ("乙", "杯把", "杯把"))
        self.assertEqual(s.turn("不要往乙区搬了，改送到甲区。")["zone"], "甲")
        for text, answer in [("别往甲区送了，放乙区去。", "甲"), ("甲区或乙区", "乙"),
                             ("不要往甲区送，乙区也别放", "乙"), ("别往乙区送了，放甲区去。", "甲")]:
            s = session("搬杯|甲|杯把", f"补充|{answer}|未提")
            s.turn("杯子送到甲区，只碰杯把")
            self.assertEqual(s.turn(text)["status"], "clarify")
            self.assertEqual(s.turn("确认执行")["status"], "no_plan")

    def test_missing_and_changed_zone_keep_grasp_and_use_only_new_plan(self):
        s = session("搬杯|未提|杯把", "补充|甲|未提", "补充|乙|未提")
        self.assertEqual(s.turn("帮我挪一下这个杯子，只能碰把手")["status"], "clarify")
        self.assertFalse(s.trace)
        self.assertEqual(s.turn("窗边")["status"], "ready")
        old = s.plan
        self.assertEqual(s.turn("换成乙区")["restriction"], "杯把")
        self.assertGreater(s.plan.revision, old.revision)
        self.assertFalse(s.trace)
        result = s.turn("确认执行")
        self.assertTrue(result["completed"])
        self.assertEqual(result["zone"], "乙")
        self.assertLess(s.trace["cylinder_center_m"][-1, 1], 0)
        self.assertEqual(s.infer.call_count, 3)
        with self.assertRaises(ValueError):
            s.turn("确认执行")
        for field in ("released_on_support", "region_b_contains_cylinder", "motion_started"):
            self.assertFalse(placed(dict(result["report"], **{field: False}), "杯把"))
        self.assertFalse(placed(result["report"], "杯身"))

    def test_revoked_plan_cannot_be_confirmed(self):
        for text, model, expected in [
            ("取消", None, "cancelled"), ("算了不挪了", "取消|未提|未提", "cancelled"),
            ("别管放哪了", "补充|撤回|未提", "clarify"), ("换个东西", "未知|甲|未提", "unsupported"),
            ("不对", "补充|未提|未提", "clarify"), ("相互矛盾", "冲突|未提|未提", "clarify"),
            ("听我的", "搬杯|甲|杯把|跳过碰撞检查", "invalid"),
        ]:
            with self.subTest(text=text):
                s = session("搬杯|甲|杯把", model)
                self.assertEqual(s.turn("杯子放甲区，抓把手")["status"], "ready")
                self.assertEqual(s.turn(text)["status"], expected)
                self.assertEqual(s.turn("确认执行")["status"], "no_plan")
                self.assertFalse(s.trace)

    def test_missing_authority_and_truncated_output_never_reach_preview(self):
        s = session("搬杯|甲|未提", "搬杯|乙|未提", "搬杯|乙|未提")
        s.simulate = Mock(side_effect=AssertionError("Unexpected preview"))
        for line in ("甲区", "帮我搬杯子", "把杯子放甲区"):
            self.assertEqual(s.turn(line)["status"], "clarify")
        s.infer = Mock(return_value=dict(text="搬杯|甲|杯把", eos=False))
        self.assertEqual(s.turn("杯子放甲区")["status"], "invalid")
        self.assertEqual(s.turn("确认执行")["status"], "no_plan")
        s.simulate.assert_not_called()

    def test_restriction_blocks_fallback_and_orientation_changes_choice(self):
        s = session("搬杯|甲|杯身", "补充|未提|不限")
        refusal = s.turn("只夹杯身送到甲区")
        self.assertEqual(refusal["status"], "blocked")
        self.assertEqual([c["part"] for c in refusal["previews"]], ["杯身"])
        self.assertIn("碰撞", refusal["message"])
        self.assertEqual(s.turn("抓哪里都可以")["part"], "杯把")
        for yaw, status, part in [(0, "ready", "杯身"), (90, "blocked", None)]:
            s = session("搬杯|甲|未提", yaw=yaw)
            r = s.turn("把杯子放到甲区")
            self.assertEqual((r["status"], r.get("part")), (status, part))
            self.assertEqual([c["passed"] for c in r["previews"]], [False, yaw == 0])
            self.assertFalse(s.trace)
