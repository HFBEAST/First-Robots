import unittest

from research.protocols.mug_staged_controls import action, returned


class StagedControls(unittest.TestCase):
    def test_no_retreat_even_when_every_forward_check_passes(self):
        self.assertEqual(action(False, True, [True]*8), "holding")
        self.assertEqual(action(True, True, [True]*8), "place")
        self.assertEqual(action(True, False, [True]*8), "return")
        self.assertEqual(action(True, True, [True]*7 + [False]), "return")
        with self.assertRaises(ValueError):
            action(True, True, [True]*7)

    def test_completion_alone_does_not_establish_return(self):
        grip = dict(fixed_jaw_force_n=1, moving_jaw_force_n=1, floor_support_force_n=0, mug_contact=["body_wall_1"])
        steps = [dict(phase="transfer", contacts=grip, cylinder_bottom_z_m=.1)]
        steps += [dict(phase=k) for k in ("release", "withdraw", "clear", "retreat", "final_settle")]
        report = dict(reason="pick_place_completed", motion_started=True, completed=True,
                      released_on_support=True, region_b_contains_cylinder=True, phase_checkpoints=steps)
        forces = dict(floor_support_force_n=.49, tray_support_force_n=0, fixed_jaw_force_n=0, moving_jaw_force_n=0)
        self.assertTrue(returned(report, forces))
        for key in forces:
            self.assertFalse(returned(report, dict(forces, **{key: 0 if forces[key] else 1})))
        self.assertFalse(returned(dict(report, phase_checkpoints=steps[:-1]), forces))
