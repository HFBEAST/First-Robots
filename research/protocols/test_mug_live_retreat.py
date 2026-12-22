import unittest
from unittest.mock import patch

from research.protocols import mug_live_retreat as live


class LiveRetreat(unittest.TestCase):
    def test_earlier_delivery_failure_wins_and_limit_is_not_fixed(self):
        offsets = [dict(delta_m=[i, 0]) for i in range(8)]
        for n, stop in ((0, None), (3, None), (4, 2), (8, None)):
            calls = []

            def probe(*args):
                calls.append(args[-1][0])
                return dict(landed=len(calls) != stop, reason="delivery", blocking=[], checkpoints=[])

            prior = dict(offset=n, reason="return", pose=[[n-1, 0]])
            est = dict(center_xy_m=[0, 0], heading_deg=98, tray=dict(center_xy_m=[0, -1]))
            log = []
            with patch.object(live.pixel, "offsets", return_value=offsets):
                result = live.check_prefix(probe, dict(cylinder=dict(half_height_m=1)), {}, est, {}, [], log, prior)
            branch = "delivery" if stop else "return"
            self.assertEqual(result, [branch, stop or n, branch])
            self.assertEqual(len(calls), stop or n)
            self.assertEqual(len(log), len(calls))

    def test_no_transfer_across_sessions_or_different_inputs(self):
        path = dict(entry=[1, 2, 3], via=None)
        previous = dict(path=path, delivery=[dict(landed=True)] * 8, **{"return": [dict(placed=False, reason="x")]})
        row = dict(checks=[previous, dict(path=path)])
        guard = live.RetreatScreen({}, row)
        with patch.object(live, "witness_inputs", side_effect=["original", "changed"]):
            self.assertIsNone(guard.match({}, path))
        other = live.RetreatScreen({}, dict(checks=[dict(path=path)]))
        self.assertIsNone(other.match({}, path))
        self.assertFalse(other.failed)
