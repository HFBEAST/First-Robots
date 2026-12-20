import unittest

from research.protocols.mug_route_recovery import diagnose, explain


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.nodes = [dict(reachable=False) for _ in range(9)]
        self.row = dict(part="body", decision="refused", center=False, attempts=[{}],
                        screen=dict(entries=self.nodes), feedback="原反馈")

    def test_requires_complete_zero(self):
        self.assertEqual(diagnose(self.row, 9), "no_joint_solution")
        self.nodes.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            diagnose(self.row, 9)

    def test_collision_is_not_a_joint_failure(self):
        self.nodes[3].update(reachable=True, to_grasp=dict(pair=["handle_grip", 36, -0.001]))
        cause = diagnose(self.row, 9)
        self.assertEqual(cause, "ingress_blocked")
        self.assertIn("碰杯把", explain(self.row, cause))
        self.nodes[3]["to_grasp"]["pair"][0] = "body_wall_3"
        self.assertEqual(explain(self.row, cause), "原反馈")

    def test_reachable_but_did_not_grip(self):
        self.nodes[0].update(reachable=True, to_grasp=None)
        self.row["attempts"].append(dict(reason="no_opposed_jaw_contact:close"))
        self.assertEqual(diagnose(self.row, 9), "no_opposed_contact")

    def test_prohibition_or_terminal_decision_blocks_recovery(self):
        self.assertEqual(diagnose(dict(self.row, part="handle"), 9), "handle_only")
        for change in (dict(decision="clarify"), dict(decision="landed"), dict(execution={})):
            self.assertEqual(diagnose(dict(self.row, **change), 9), "terminal")
