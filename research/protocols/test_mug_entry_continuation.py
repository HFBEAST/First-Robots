"""076 feedback grounding and audit with synthetic records. No simulator steps."""
import unittest

from research.protocols import mug_entry_continuation as cont


def attempt(reason, entry=(0.29, 0.01, 0.075), destination=None, blocking=(), predicted=None):
    path = dict(entry=list(entry))
    if destination:
        path["destination"] = destination
    checkpoints = [dict(held_prediction=dict(blocking_contacts=[predicted]))] if predicted else [{}]
    return dict(reason=reason, path=path, blocking=[list(b) for b in blocking], checkpoints=checkpoints)


class FeedbackTests(unittest.TestCase):
    def test_parts_and_stage_wording(self):
        self.assertEqual(cont.piece("handle_link_1"), "杯把")
        self.assertEqual(cont.piece("body_wall_3"), "杯壁")
        self.assertEqual(cont.piece("tray_y-1"), "盘壁")
        self.assertEqual(cont.piece(47), "夹爪")
        stop = cont.first_stop(attempt("held_contact_predicted:transfer", predicted=["body_wall_2", "tray_base", -1e-4]))
        self.assertEqual(stop, ("transfer", ("杯壁", "盘底"), True))
        self.assertEqual(cont.describe(*stop), "持物预测显示转运时杯壁与盘底可能相碰")

    def test_grounded_lists_only_recorded_actions(self):
        row = dict(observation=dict(tray=dict(center_xy_m=[.355, -.12])),
                   attempts=[dict(reason="forbidden_sampled_penetration:descend"),
                             attempt("forbidden_actual_penetration:withdraw", blocking=[["handle_grip", "tray_y1", -1e-5]]),
                             attempt("position_probe_rejected", destination=[.355, -.138])])
        sample = dict(reason="held_contact_predicted:transfer", blocking=[],
                      checkpoints=[dict(held_prediction=dict(blocking_contacts=[["body_wall_1", "tray_base", -1e-4]]))])
        probe_path = row["attempts"][2]["path"]
        slot = dict(index=1, row=row, checks=[dict(path=probe_path, passed=False)],
                    probes=[dict(nominal=dict(path=probe_path), samples=[sample])])
        text = cont.grounded([slot], [], 1.75, 1.75)
        self.assertTrue(text.startswith("保持原入口距离，试了第 2 个入口，并把盘内落点改为离盘心 -18 mm"))
        self.assertIn("杯心稍有偏差的副本中，转运时杯壁与盘底可能相碰（1 次）", text)
        self.assertIn("侧向退出时杯把与盘壁相碰（1 次）", text)
        self.assertIn("未启动搬运", text)
        self.assertEqual(cont.audit_feedback(text, 1.75, 1.75, False), [])

    def test_audit_catches_unsupported_claims(self):
        frozen = "已缩短入口距离。预演中能放下杯子，但杯心位置稍有变化时未通过全程检查。未启动搬运，请重新观察。"
        self.assertEqual(cont.audit_feedback(frozen, 1.75, 1.75, False), ["claims_shortened_distance"])
        self.assertEqual(cont.audit_feedback(frozen, 1.5, 1.75, False), [])
        self.assertEqual(cont.audit_feedback("已按它执行。", 1.75, 1.75, False), ["start_claim_mismatch"])


if __name__ == "__main__":
    unittest.main()
