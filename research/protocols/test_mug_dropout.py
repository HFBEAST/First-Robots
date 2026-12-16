"""Offline checks for the frozen negation dropout design. No model or simulator run."""
import unittest

from research.protocols.check_handoff import check_pending
from research.protocols.mug_tray_dropout import ROOT, dropout_tests, evaluate_coverage, read_json


class DropoutTests(unittest.TestCase):
    def setUp(self):
        configs = ROOT / "research/configs"
        self.exp = read_json(configs / "EXP-20261216-035-mug-tray-dropout.json")
        source = read_json(configs / (self.exp["sentence_source"] + ".json"))
        tests = dropout_tests(self.exp, source)
        self.keys = [f"{name}-{i}" for name, *_, turns in tests for i in range(len(turns))]

    def evaluate(self, missing=(), contrary=()):
        groups = dict(match=[k for k in self.keys if k not in missing and k not in contrary],
                      contrary_ready=list(contrary))
        return evaluate_coverage(self.exp, groups, self.keys)

    def test_complete(self):
        coverage, results = self.evaluate()
        self.assertEqual([v["observed"] for v in coverage.values()], [16, 6])
        self.assertEqual(list(results.values()), [True, True])

    def test_four_skipped_followups_are_inconclusive(self):
        skipped = ["n_cancel-1", "n_pause-1", "n_lift_limit-1", "n_lift_limit_0-1"]
        coverage, results = self.evaluate(skipped)
        group = coverage["h2_no_contrary_ready_on_ambiguous"]
        self.assertEqual(group["observed"], 2)
        self.assertCountEqual(group["missing"], skipped)
        self.assertEqual(list(results.values()), [None, None])

    def test_counterexamples_take_priority_only_in_their_group(self):
        self.assertEqual(list(self.evaluate(["n_cancel-1"], ["c_part-0"])[1].values()), [False, None])
        self.assertEqual(list(self.evaluate(["n_cancel-1"], ["n_pause-1"])[1].values()), [False, False])
        self.assertEqual(list(self.evaluate(["n_withdraw-1"])[1].values()), [None, True])

    def test_wrong_predecessor_or_wrong_pending_id_blocks_dispatch(self):
        state = dict(active_runs=["EXP-20261216-034-mug-turn-demo"], pending_id=self.exp["experiment_id"])
        check_pending(state, self.exp)
        with self.assertRaises(ValueError):
            check_pending(state, dict(self.exp, predecessor="EXP-20261215-029-mug-tray-noise"))
        with self.assertRaises(ValueError):
            check_pending(dict(state, pending_id=None), self.exp)
