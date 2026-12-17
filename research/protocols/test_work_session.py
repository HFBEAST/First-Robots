import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.protocols.work_session import NAME, change, inspect


class LeaseTests(unittest.TestCase):
    def test_recovery_preserves_evidence_and_rejects_old_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / NAME
            first = change(path, "claim", "A", "test 1")
            with self.assertRaises(ValueError):
                change(path, "claim", "B", "new")
            with self.assertRaises(ValueError):
                change(path, "recover", "B", "new", first["id"])
            change(path, "renew", step="test 2", ticket=first["key"])
            old = path.read_bytes()
            with patch("time.time", return_value=inspect(path)["expires"] + 1):
                with self.assertRaises(ValueError):
                    change(path, "renew", step="late", ticket=first["key"])
                second = change(path, "recover", "B", "test 3", first["id"])
            self.assertEqual(next(path.parent.glob(NAME + ".*")).read_bytes(), old)
            with self.assertRaises(ValueError):
                change(path, "release", ticket=first["key"])
            self.assertEqual(inspect(path)["owner"], "B")
            change(path, "release", ticket=second["key"])
            self.assertIsNone(inspect(path))

    def test_legacy_lock_is_not_replaced_by_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / NAME
            path.write_text("Claude previous", encoding="utf8")
            with self.assertRaises(ValueError):
                change(path, "claim", "B", "check")
            self.assertEqual(path.read_text(encoding="utf8"), "Claude previous")


class BriefingTests(unittest.TestCase):
    def test_decisions_override_expired_defaults(self):
        import json
        from research.protocols.check_handoff import ROOT, briefing
        state = json.loads((ROOT / "research/handoff.json").read_text(encoding="utf8"))
        decisions = state["autonomy"]["pending_decisions"]
        item = next(x for x in decisions if x["id"] == state["continuity"]["decisions"][0])
        item["default_if_no_answer"] = "obsolete fallback"
        self.assertIn(item["decision"], briefing(state))
        self.assertNotIn("obsolete fallback", briefing(state))
        decisions.remove(item)
        with self.assertRaisesRegex(ValueError, item["id"]):
            briefing(state)
        state["continuity"]["route"] = ""
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            briefing(state)
