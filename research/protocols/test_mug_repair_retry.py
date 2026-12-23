"""107 scene draw, strict margin, unknown handling, verdict and the faster contact reader."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import unittest

from research.protocols import mug_repair_retry as retry

ROOT = Path(__file__).resolve().parents[2]
RULE = dict(levels=2, turn_deg=5, shift_mm=10, margin_mm=3, margin_deg=3, top_entries=1, tries=4, limit_s=600, min_refused=5)
SEEN = [[0.355, 0.0], 100.0, [0.355, -0.12]]


def fake(answers):
    """answers maps (dx, dy, turn) to a decision; everything else is refused."""
    def job(tries, name, params, scene, *_):
        (x, y), yaw, _ = scene
        key = (round(1000 * x - 355), round(1000 * y), round(yaw - 100))
        return dict(decision=answers.get(key, "refused"), s=0.0, crashes=[])
    return job


def advise(answers):
    with ThreadPoolExecutor(4) as pool:
        return retry.advise(pool, {}, SEEN, "", [], RULE, fake(answers))


def ready(change):
    return {c: "ready" for c in [change, *retry.base.around(change, RULE)]}


class RetryTests(unittest.TestCase):
    def test_draw_is_repeatable_and_skips_used_scenes(self):
        spec = dict(seed=1, count=12, x_mm=[354, 356], y_mm=[-1, 1], yaw_deg=[98, 99], tray_xy_m=[0.355, -0.12], used=[[355, 0, 98]])
        scenes = retry.draw(spec)
        self.assertEqual(scenes, retry.draw(spec))
        self.assertEqual(len(scenes), 12)
        self.assertNotIn("x355_y0_h98", scenes)

    def test_six_confirmed_neighbours_give_the_smallest_change(self):
        out = advise({**ready((0, 0, -5)), **ready((0, 10, 0))})
        self.assertEqual((out["advice"], out["margin"]), ([0, 0, -5], 6))

    def test_one_failed_or_unknown_neighbour_blocks_the_advice(self):
        for state in ("refused", "unknown", "invalid"):
            out = advise({**ready((0, 0, -5)), (0, 0, -2): state, **ready((0, 10, 0))})
            self.assertEqual(out["advice"], [0, 10, 0], state)
        self.assertIsNone(advise({**ready((0, 0, -5)), (0, 0, -2): "unknown"})["advice"])

    def test_verdict_needs_the_bar_and_a_win_over_the_fixed_rule(self):
        def row(ours, fixed, s=100):
            end = lambda ok: dict(decision="landed" if ok else "refused")
            return dict(advice=[0, 0, -5], s=s, after=dict(main=end(ours), opposite=end(ours)), fixed_after=dict(main=end(fixed), opposite=end(fixed)))
        self.assertEqual(retry.verdict([row(1, 0)] * 5 + [row(0, 0)] * 2, RULE)["go"], "continue")
        self.assertEqual(retry.verdict([row(1, 1)] * 5 + [row(0, 0)] * 2, RULE)["go"], "demo_only")
        self.assertEqual(retry.verdict([row(1, 0)] * 4 + [row(0, 0)] * 3, RULE)["go"], "change_topic")
        self.assertEqual(retry.verdict([row(1, 0, 601)] * 7, RULE)["go"], "change_topic")

    def test_faster_contacts_match_the_product_while_the_mug_falls_and_settles(self):
        import mujoco
        from first_robots import mug
        from research.protocols import mug_contacts_batch as batch
        base = json.loads((ROOT / "config/sim_pick_place.json").read_text(encoding="utf8"))
        styles = json.loads((ROOT / "config/sim_mug.json").read_text(encoding="utf8"))["fixture"]
        task = dict(base, tray_xy_m=[0.355, 0.12], tile=None)
        fixture = dict(body=styles["body"], handle=styles["handle"], source_xy_m=[0.355, 0], destination_xy_m=[0.355, 0.12], heading_compensation=True)
        path = ROOT / base["model"]
        task = mug.configure(task, 285, "body", fixture, model=mujoco.MjModel.from_xml_path(str(path)))
        model, data = mug.scene(path, task, 285)
        seen = 0
        for x in (0.0, 0.03):  # On the table, then dropped partly onto the gripper side.
            data.qpos[6] += x
            for _ in range(150):
                mujoco.mj_step(model, data)
                for part in ("body", "handle"):
                    a = mug.contacts(model, data, part)
                    self.assertEqual(a, batch.contacts(model, data, part))
                    seen += a["floor_support_force_n"] > 0
        self.assertGreater(seen, 100)


if __name__ == "__main__":
    unittest.main()
