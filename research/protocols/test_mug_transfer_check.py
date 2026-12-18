import unittest
from unittest.mock import patch

from research.protocols import mug_transfer_check as check


class TransferTests(unittest.TestCase):
    def test_unknown_or_conflicting_stays_idle(self):
        for text in ("夹住杯身，禁止抓杯身，放进托盘", "放到边上"):
            with patch.object(check, "candidates") as calls:
                row = {}
                check.decide(None, None, None, None, text, row)
                calls.assert_not_called()
                self.assertEqual(row["decision"], "clarify")

    def test_forbidden_body_prevents_body_search(self):
        with patch.object(check, "trial", return_value=dict(part="handle", landed=False,
                          reason="forbidden_sampled_penetration:descend")) as trial:
            row = {}
            check.decide(None, None, None, None, "禁止抓杯身，必须放在盘心", row)
            trial.assert_called_once_with(None, None, None, "handle")
            self.assertEqual(row["decision"], "refused")
            self.assertIn("只考虑盘心", row["feedback"])

    def test_center_does_not_accept_in_tray_as_exact(self):
        with patch.object(check, "trial", return_value=dict(part="body", landed=True, error_mm=0.6)):
            row = {}
            check.decide(None, None, None, None, "夹住杯身，必须放在盘心", row)
            self.assertEqual(row["decision"], "clarify")
            self.assertIn("0.60", row["feedback"])

    def test_leaked_offset_is_blocked(self):
        with patch.object(check, "candidates", return_value=[dict(part="body", path=dict(destination=[1, 2]))]):
            with self.assertRaisesRegex(ValueError, "Disallowed"):
                check.decide(None, None, None, None, "夹住杯身，必须放在盘心", {})
