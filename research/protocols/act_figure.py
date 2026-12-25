"""One table on which a thing nobody touches makes the policy fail: the table, where the policy's own run ends, and the run after
that thing is taken away. Without a seed, lists the layouts of a result file that show this.

    python -m research.protocols.act_figure research/reports/20261225-act-eyes3.json [SEED TARGET.jpg]     # act-py312 environment

The same for erasing, from a result of act_erase: how the plain run ends, one camera's picture before and after erasing, and how the
run with erasing ends while every thing is still on the table.

    python -m research.protocols.act_figure research/reports/20261225-act-erase-eyes3.json [SEED TARGET.jpg]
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


def fits_erase(row):
    """Failed as it is without touching a thing, and finished with every thing still on the table once they were erased."""
    log = row.get("ways", {}).get("erased_every", {})
    return bool(row["count"] and log.get("end") == "ran" and not log["steps"] and log["run"]["ok"] and not row["direct"]["ok"]
                and row["direct"]["part"] == log["run"]["part"] and not any(n.startswith("thing_") for n in row["direct"]["contact"]))


def picture(pose, things, colours, tray, q):
    model, data, _ = act_eyes.table((pose[0] / 1000, pose[1] / 1000), pose[2] % 360, things, tray, colours)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.lookat, camera.distance, camera.azimuth, camera.elevation = [.30, -.02, .06], .78, 145, -38
    with mujoco.Renderer(model, 480, 560) as renderer:
        renderer.update_scene(data, camera)
        return renderer.render().copy()


def setting(row):
    """(things, colour per thing, camera error, calibration) of one row, as act_check.run draws them."""
    from research.protocols import depth_noise as dn

    things = [tuple(t) for t in row["things"]]
    calibration, paint = dn.draw_calibration(np.random.default_rng([row["seed"], 0]), .002, .2), np.random.default_rng([row["seed"], 99])
    return things, {t: paint.uniform(.05, .95, 3).tolist() for t in things}, [(-o, -t) for o, t in calibration], calibration


def advice_panels(row, name):
    from research.protocols import clutter_check as cc

    (things, colours, shift, calibration), log = setting(row), row["ways"]["policy"]
    seen = ac.view(row, row["pose"], things, calibration, 0)
    _, left, _ = cc.follow(row["pose"], things, seen, log["advice"], row["off"])
    world, told, act = ((row["pose"][0] / 1000, row["pose"][1] / 1000), row["pose"][2]), (tuple(seen["center_xy_m"]), seen["yaw"]), am.policy(name)
    runs = [am.rollout(act, told, log["run"]["part"], world, t, colours=[colours[x] for x in t], shift=shift) for t in (tuple(things), tuple(left))]
    print(log["steps"][0], [(r["ok"], r["reason"], r["contact"]) for r in runs])
    shots = [(things, runs[0]["trace"]["qpos"][0]), (things, runs[0]["trace"]["qpos"][-1]), (left, runs[1]["trace"]["qpos"][-1])]
    return [picture(row["pose"], t, [colours[x] for x in t], am.TRAY, q) for t, q in shots]


def erase_panels(row, name):
    from first_robots import mug_things
    from research.protocols import act_erase

    things, colours, shift, calibration = setting(row)
    seen, act, part, kept = ac.view(row, row["pose"], things, calibration, 0), am.policy(name), row["direct"]["part"], []
    told, solids, world = (tuple(seen["center_xy_m"]), seen["yaw"]), mug_things.columns(seen["things"])[0], ((row["pose"][0] / 1000, row["pose"][1] / 1000), row["pose"][2])

    class Kept(act_erase.Wipe):
        def __call__(self, pictures, qpos, step):
            out = super().__call__(pictures, qpos, step)
            kept.append((pictures, out))
            return out
    go = lambda wipe: am.rollout(act, told, part, world, tuple(things), colours=[colours[x] for x in things], shift=shift, wipe=wipe)
    path = am.rollout(act, told, part, told, solids, seen["tray_xy_m"], wipe=act_erase.Wipe(told, solids, seen["tray_xy_m"]))["trace"]["qpos"]
    runs = go(None), go(Kept(told, solids, seen["tray_xy_m"], path))
    print([(r["ok"], r["reason"], r["contact"]) for r in runs])
    eyes = [np.array(Image.fromarray(p[0].transpose(1, 2, 0)).resize((320, 236), Image.NEAREST)) for p in kept[0]]
    ends = [picture(row["pose"], things, [colours[x] for x in things], am.TRAY, r["trace"]["qpos"][-1]) for r in runs]
    return [ends[0], np.vstack([eyes[0], np.full((8, 320, 3), 255, np.uint8), eyes[1]]), ends[1]]


if __name__ == "__main__":
    kept = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    erase = "fill" in kept
    if len(sys.argv) < 4:
        for r in filter(fits_erase if erase else fits, kept["rows"]):
            print(r["seed"], r["count"], r["direct"]["part"], r["direct"]["contact"],
                  r["direct"]["tick"] if erase else (r["ways"]["policy"]["steps"][0], "| touched:", r["ways"]["touched"]["end"]))
        raise SystemExit
    row = next(r for r in kept["rows"] if r["seed"] == int(sys.argv[2]))
    gap = np.full((480, 8, 3), 255, np.uint8)
    panels = (erase_panels if erase else advice_panels)(row, kept["policy"])
    Image.fromarray(np.hstack([panels[0], gap, panels[1], gap, panels[2]])).save(sys.argv[3], quality=88)
