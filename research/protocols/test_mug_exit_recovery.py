import unittest

from research.protocols.mug_exit_recovery import needs_exit


class ExitTests(unittest.TestCase):
    def test_requires_released_body_and_blocking_withdrawal(self):
        stop = dict(reason="forbidden_actual_penetration:withdraw", reached=["release"],
                    blocking=[["handle_grip", "tray_y1", -.001]])
        row = dict(part="body", attempts=[stop])
        before = dict(decision="refused", strategy="choose_distance", adaptive=row)
        self.assertTrue(needs_exit(before))
        for change in (dict(part="handle"), dict(execution={}), dict(attempts=[dict(stop, reached=[])]),
                       dict(attempts=[dict(stop, reason="forbidden_actual_penetration:transfer")])):
            self.assertFalse(needs_exit(dict(before, adaptive=dict(row, **change))))
        self.assertFalse(needs_exit(dict(before, decision="clarify")))
        self.assertFalse(needs_exit(dict(before, strategy="none")))
