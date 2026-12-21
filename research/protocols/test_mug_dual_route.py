import unittest

from research.protocols.mug_dual_route import qualified, refusal


class DualRoute(unittest.TestCase):
    def test_missing_or_failed_copy_blocks_selection(self):
        delivery = [{"landed": True} for _ in range(8)]
        back = [{"placed": True} for _ in range(9)]
        check = {"delivery": delivery, "return": back}
        self.assertTrue(qualified(check))
        for key in check:
            self.assertFalse(qualified({**check, key: check[key][:-1]}))
        for test in delivery + back:
            flag, = test
            test[flag] = False
            self.assertFalse(qualified(check))
            test[flag] = True

    def test_feedback_tracks_checks(self):
        self.assertIn("未改落点", refusal([], True))
        self.assertNotIn("杯心位置", refusal([], True))
        self.assertIn("杯心位置", refusal([{"return": []}], False))
        message = refusal([{"return": [{"placed": False}]}], False)
        self.assertIn("放回桌面", message)
        self.assertIn("未启动", message)
        self.assertNotIn("盘心", message)
