"""Entry generation and negative feedback are independent of the physical fixture."""
import unittest
from unittest.mock import patch

from research.protocols import mug_approach as study


class ApproachTests(unittest.TestCase):
    def test_observation_rotates_and_translates_entries(self):
        settings = dict(dz_mm=[0], axis_radii=[0], tangent_radii=[1])
        task = dict(grasp_site_world_m=[0.35, 0, 0.075], cylinder=dict(radius_m=0.035))
        a = next(study.entries(task, 90, settings))
        b = next(study.entries(task, 0, settings))
        self.assertAlmostEqual(a[0], 0.315)
        self.assertAlmostEqual(b[1], 0.035)
        task["grasp_site_world_m"][0] += 0.02
        self.assertAlmostEqual(next(study.entries(task, 90, settings))[0], 0.335)

    def test_prediction_is_not_reported_as_execution(self):
        prediction = dict(friction=0.5, mass=2, blocking_contacts=[["handle_grip", "tray_y1", -0.003]])
        blocked = dict(reason="held_contact_predicted:transfer", reached=["close", "lift"],
                       blocking=[], checkpoints=[dict(held_prediction=prediction)])
        earlier = dict(reason="forbidden_sampled_penetration:pregrasp", reached=[], blocking=[])
        msg = study.feedback(dict(attempts=[blocked, earlier]))
        for word in ("预演已夹住杯身并抬起", "预测转运", "杯把", "托盘边缘", "未启动"):
            self.assertIn(word, msg)

    def test_exit_rotates_with_placement(self):
        task = dict(grasp_site_world_m=[0.35, 0, 0.075], cylinder=dict(radius_m=0.035),
                    place_site_world_m=[0.35, -0.12, 0.079], transfer_site_world_m=[0.35, -0.12, 0.16],
                    heading_compensation=dict(applied=True, place_heading_deg=90, grasp_heading_deg=0))
        route = next(study.exits(task, 90, dict(dz_mm=[0], axis_radii=[0], tangent_radii=[1])))
        self.assertAlmostEqual(route["withdraw"][0], 0.35)
        self.assertAlmostEqual(route["withdraw"][1], -0.155)
        self.assertEqual(route["withdraw"][2], 0.079)
        self.assertEqual(route["clear"], [*route["withdraw"][:2], 0.16])

    def test_no_substitution_or_unseen_landing(self):
        import numpy as np
        est = dict(tray=dict(center_xy_m=[0.35, -0.12], tile=None), bed_views=[np.zeros((0, 3))])
        cfg = dict(intent="anywhere_in_empty_tray", away_from_y1=[0.5])
        checks = []
        self.assertEqual(list(study.destinations(est, cfg, checks)), [])
        self.assertFalse(checks[0]["visible"])
        with patch.object(study.tray, "_landings") as disk:
            self.assertEqual(list(study.destinations(est, dict(cfg, intent="center"), [])), [])
            est["tray"]["tile"] = [0.35, 0.008]
            self.assertEqual(list(study.destinations(est, cfg, [])), [])
            disk.assert_not_called()

    def test_two_exit_contacts(self):
        a = dict(reason="forbidden_sampled_penetration:retreat", blocking=[["handle_link_1", 36, -0.001]])
        b = dict(reason="forbidden_actual_penetration:withdraw", blocking=[["handle_grip", "tray_y1", -0.001]])
        for order in ([a, b], [b, a]):
            msg = study.feedback(dict(attempts=order))
            self.assertIn("直接抬爪会碰杯把", msg)
            self.assertIn("侧向退出时杯把会碰盘壁", msg)

    def test_feedback_follows_evidence(self):
        row = dict(attempts=[], screen=dict(entries=[dict(reachable=False)]))
        self.assertIn("可达范围", study.feedback(row))
        row["screen"]["entries"].append(dict(reachable=True, to_grasp={"index": 6}))
        self.assertIn("进入抓点", study.feedback(row))
        row["screen"]["entries"].append(dict(reachable=True, to_grasp=None))
        self.assertIn("到入口", study.feedback(row))
        row["attempts"].append(dict(reason="forbidden_sampled_penetration:retreat",
                                    blocking=[["handle_link_1", 36, -0.001]]))
        message = study.feedback(row)
        for word in ("未启动搬运", "撤回夹爪", "杯把干涉"):
            self.assertIn(word, message)
        row["execution"] = dict(landed=False)
        self.assertNotIn("未启动", study.feedback(row))

    @patch.object(study, "fixture_for", return_value={})
    @patch.object(study, "scene", return_value=({}, None, None))
    @patch.object(study, "paths")
    @patch.object(study, "rollout")
    def test_no_second_attempt_after_execution(self, rollout, paths, *_):
        route = dict(entry=[1, 2, 3], via=None)
        paths.return_value = [route, route]
        first = dict(sites=dict(pregrasp_site_world_m=route["entry"]), accepted=True, landed=True)
        rollout.side_effect = [first, dict(first, landed=False)]
        row = dict(default=dict(body=dict(sites={})))
        status = study.search({}, dict(planner=dict(budget=2)), {}, dict(tray=dict(center_xy_m=[]), heading_deg=1),
                              "execution_fixture", row)
        self.assertEqual(status, "execution_failed")
        self.assertEqual(rollout.call_count, 2)
        self.assertEqual(rollout.call_args.args[-1], "execution_fixture")
        self.assertIn("未通过验收", row["feedback"])
