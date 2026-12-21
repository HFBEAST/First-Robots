import unittest
from unittest.mock import patch

from research.protocols import mug_entry_range as study


class RangeTests(unittest.TestCase):
    def test_lazy_successor_and_hard_stop(self):
        params = dict(frozen=dict(planner=dict(tangent_radii=[1.75])), experiment=dict(tiers=14))
        scans = [{"radii": 1.75}, {"radii": 1.625}, {"radii": 1.5}, {"radii": 1.375}]
        events = []

        def successor(settings, selection, est):
            previous = selection["selected"]
            self.assertEqual(selection["scans"], [previous])
            events.append(previous["radii"])
            yield scans[scans.index(previous) + 1]

        with patch.object(study, "groups", successor):
            tiers = study.extend(params, dict(selected=scans[0], scans=scans[:1]), {}, 2, events.append)
            self.assertEqual(next(tiers), scans[1])
            self.assertEqual(events, [1.75])
            self.assertEqual(next(tiers), scans[2])
            self.assertEqual(events, [1.75, 0, 1.625])
            self.assertEqual(list(tiers), scans[3:])
            self.assertEqual(events, [1.75, 0, 1.625, 1, 1.5])

    def test_drift_cannot_be_hidden_by_same_refusal(self):
        row = dict(checks=[{"delivery": [{"landed": True}] * 8, "return": [{"placed": False}]}])
        old = dict(row, decision="refused")
        study.verify_prefix(row, old)
        with self.assertRaisesRegex(ValueError, "prefix"):
            study.verify_prefix(dict(row, checks=[]), old)
        study.validate_execution(dict(old, feedback="未启动"))
        with self.assertRaisesRegex(ValueError, "Invalid refusal"):
            study.validate_execution(dict(old, feedback="未启动", actual={}))
        passed = {"delivery": [{"landed": True}] * 8, "return": [{"placed": True}] * 9}
        with self.assertRaisesRegex(ValueError, "Invalid refusal"):
            study.validate_execution(dict(old, feedback="未启动", checks=[passed]))
