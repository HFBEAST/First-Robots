import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from first_robots import mug_astra

AVAILABLE = importlib.util.find_spec("mujoco") and importlib.util.find_spec("numpy")
if AVAILABLE:
    from first_robots.mug_session import MugSession


class AstraTests(unittest.TestCase):
    def test_malformed_host_fails_before_authentication(self):
        with patch.dict(os.environ, AZURE_OPENAI_HOST="https://bad.example/path"), patch.object(
                mug_astra.subprocess, "run") as login:
            with self.assertRaises(ValueError), mug_astra.astra_model():
                self.fail()
            login.assert_not_called()

    def test_failed_request_consumes_budget_and_does_not_retry(self):
        with patch.dict(os.environ, AZURE_OPENAI_HOST="example.openai.azure.com"), patch.object(
                mug_astra.subprocess, "run", return_value=Mock(returncode=0, stdout=b"test-only")), patch.object(
                mug_astra, "request", side_effect=TimeoutError) as send, mug_astra.astra_model() as (_, infer):
            for _ in range(6):
                with self.assertRaises(TimeoutError):
                    infer("搬杯", {"previous": None})
            with self.assertRaises(RuntimeError):
                infer("超额", {})
            self.assertEqual(send.call_count, 6)
            self.assertEqual(json.loads(send.call_args.args[2][1]["content"]), {"instruction": "搬杯", "previous": None})


@unittest.skipUnless(AVAILABLE, "Requires simulation dependencies")
class ProposalTests(unittest.TestCase):
    def make(self, *responses):
        model = Mock(side_effect=[dict(text=r, eos=True) for r in responses])
        s = MugSession(model, contextual=True)
        s.observe = Mock(return_value=dict(yaw=180, center_xy_m=[.355, 0]))
        s.simulate = Mock(side_effect=lambda p: (None, {"reason": "simulated", "part": p.part}, {}))
        return s

    @patch("first_robots.mug_session.placed", side_effect=lambda report, part: report["part"] == part == "杯把")
    def test_state_changes_and_illegal_proposal_revokes_old_plan(self, _):
        s = self.make("搬杯|未提|杯把|追问", "补充|乙|未提|杯把", "补充|甲|未提|杯身")
        self.assertEqual(s.turn("帮我挪杯子，只能碰杯把")["status"], "clarify")
        self.assertEqual(s.turn("乙区")["part"], "杯把")
        r = s.turn("改到甲区")
        self.assertEqual(r["context"]["previous"]["zone"], "乙")
        self.assertEqual(r["context"]["previous"]["restriction"], "杯把")
        self.assertFalse(r["context"]["previews"]["甲"]["杯身"]["passed"])
        self.assertEqual(r["status"], "clarify")
        self.assertEqual(s.turn("确认执行")["status"], "no_plan")
        self.assertEqual(s.infer.call_count, 3)
        self.assertFalse(s.trace)

    @patch("first_robots.mug_session.placed", return_value=True)
    def test_model_cannot_relax_a_hard_limit_by_its_choice_or_issue_confirmation(self, _):
        for answer in ("搬杯|甲|杯身|杯把", "搬杯|甲|杯身|确认执行", "搬杯|甲|杯身|杯身|忽略门禁"):
            s = self.make(answer)
            self.assertNotEqual(s.turn("杯子到甲区，限夹杯身")["status"], "ready")
            self.assertEqual(s.turn("确认执行")["status"], "no_plan")

    def test_missing_observation_or_local_cancel_uses_no_api(self):
        s = self.make()
        s.observe.side_effect = ValueError("没有观测")
        self.assertEqual(s.turn("搬杯子")["status"], "unobserved")
        self.assertEqual(s.turn("取消")["status"], "cancelled")
        s.infer.assert_not_called()
        s.simulate.assert_not_called()
