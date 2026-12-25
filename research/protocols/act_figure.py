"""One table on which a thing nobody touches makes the policy fail: the table, where the policy's own run ends, and the run after
that thing is taken away. Without a seed, lists the layouts of a result file that show this.

    python -m research.protocols.act_figure research/reports/20261225-act-eyes3.json [SEED TARGET.jpg]     # act-py312 environment
"""
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image

from research.protocols import act_check as ac, act_eyes, act_model as am


def fits(row):
    """Failed without help, and finished after the only change was to take away things that no run would have touched."""
    log = row.get("ways", {}).get("policy", {})
    return bool(len(log.get("steps", ())) == 1 and log["only_confusing"] == log["taken"] > 0 and not log["turned"] and log["end"] == "ran"
                and log["run"]["ok"] and not row["direct"]["ok"] and row["direct"]["part"] == log["run"]["part"]
                and not any(n.startswith("thing_") for n in row["direct"]["contact"]))


def picture(pose, things, colours, tray, q):
    model, data, _ = act_eyes.table((pose[0] / 1000, pose[1] / 1000), pose[2] % 360, things, tray, colours)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.lookat, camera.distance, camera.azimuth, camera.elevation = [.30, -.02, .06], .78, 145, -38
    with mujoco.Renderer(model, 480, 560) as renderer:
        renderer.update_scene(data, camera)
        return renderer.render().copy()


if __name__ == "__main__":
    kept = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if len(sys.argv) < 4:
        for r in filter(fits, kept["rows"]):
            print(r["seed"], r["count"], r["direct"]["part"], r["direct"]["contact"], r["ways"]["policy"]["steps"][0], "| touched:", r["ways"]["touched"]["end"])
        raise SystemExit
    from research.protocols import clutter_check as cc, depth_noise as dn

    row = next(r for r in kept["rows"] if r["seed"] == int(sys.argv[2]))
    things, log = [tuple(t) for t in row["things"]], row["ways"]["policy"]
    calibration, paint = dn.draw_calibration(np.random.default_rng([row["seed"], 0]), .002, .2), np.random.default_rng([row["seed"], 99])
    colours, shift = {t: paint.uniform(.05, .95, 3).tolist() for t in things}, [(-o, -t) for o, t in calibration]
    seen = ac.view(row, row["pose"], things, calibration, 0)
    _, left, _ = cc.follow(row["pose"], things, seen, log["advice"], row["off"])
    world, told, act = ((row["pose"][0] / 1000, row["pose"][1] / 1000), row["pose"][2]), (tuple(seen["center_xy_m"]), seen["yaw"]), am.policy(kept["policy"])
    runs = [am.rollout(act, told, log["run"]["part"], world, t, colours=[colours[x] for x in t], shift=shift) for t in (tuple(things), tuple(left))]
    print(log["steps"][0], [(r["ok"], r["reason"], r["contact"]) for r in runs])
    shots = [(things, runs[0]["trace"]["qpos"][0]), (things, runs[0]["trace"]["qpos"][-1]), (left, runs[1]["trace"]["qpos"][-1])]
    panels = [picture(row["pose"], t, [colours[x] for x in t], am.TRAY, q) for t, q in shots]
    gap = np.full((480, 8, 3), 255, np.uint8)
    Image.fromarray(np.hstack([panels[0], gap, panels[1], gap, panels[2]])).save(sys.argv[3], quality=88)
