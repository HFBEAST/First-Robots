"""048 gate wiring checks with stubbed rollouts. No simulator steps."""
import unittest
from unittest.mock import patch

import numpy as np

from research.protocols import mug_gated_regrid as regrid


class GateTests(unittest.TestCase):
    def test_any_perturbed_member_blocks_and_all_are_logged(self):
        answers = iter([None, dict(event="forbidden_actual_penetration", step=12, blocking_contacts=[["a", "b", -1e-5]]),
                        None, None])
        with patch.object(regrid, "rollout", lambda *a, **k: next(answers)), \
                patch.object(regrid, "perturbed", lambda model, f, m: (f, m)):
            gate = regrid.ensemble_gate([(.5, .5), (.5, 2.), (1.5, .5), (1.5, 2.)], "body", {})
            hit = gate(None, None, np.zeros(6), "lift")
        self.assertEqual((hit["friction"], hit["mass"], hit["step"]), (.5, 2., 12))
        self.assertEqual(len(gate.log[0]["members"]), 4)
        self.assertTrue(gate.log[0]["blocked"])

    def test_clear_members_pass(self):
        with patch.object(regrid, "rollout", lambda *a, **k: None), \
                patch.object(regrid, "perturbed", lambda model, f, m: (f, m)):
            gate = regrid.ensemble_gate([(.5, .5)], "handle", {})
            self.assertIsNone(gate(None, None, np.zeros(6), "close"))
        self.assertFalse(gate.log[0]["blocked"])


if __name__ == "__main__":
    unittest.main()
