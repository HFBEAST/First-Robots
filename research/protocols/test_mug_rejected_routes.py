import unittest

from research.protocols.mug_rejected_routes import authorize


class AlternativeTests(unittest.TestCase):
    def test_only_a_new_screened_path_can_run_once(self):
        original = dict(path={"entry": [1]})
        path = {"entry": [2]}
        veto = dict(path=original["path"], count=3, passed=False)
        passed = dict(path=path, count=8, passed=True)
        authorize(original, [veto, passed], path, [])
        for log, candidate, history in (([passed], path, []), ([veto, passed], path, [path]),
                                        ([veto, passed], original["path"], []),
                                        ([veto, dict(passed, count=7)], path, []),
                                        ([veto, dict(passed, passed=False)], path, []),
                                        ([veto, passed], {"entry": [3]}, [])):
            with self.assertRaises(ValueError):
                authorize(original, log, candidate, history)
