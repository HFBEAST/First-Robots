"""Three panels of one refused layout: the table, what the cameras leave as unknown things, and the finished run after the advice."""
import json
from pathlib import Path
import random
import sys

import mujoco
import numpy as np
from PIL import Image

from research.protocols import clutter as c, clutter_check as k, depth_noise as dn


def picture(pose, boxes, colours, q=None):
    task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
    task["tray_xy_m"] = c.TRAY
    task["cylinder"]["initial_center_world_m"][:2] = [pose[0] / 1000, pose[1] / 1000]
    model, data = c.with_boxes(boxes)(task["model"], task, pose[2] % 360)
    for i, rgba in enumerate(colours):
        model.geom(f"thing_{i}").rgba = rgba
    if q is not None:
        data.qpos[:] = q
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.lookat, camera.distance, camera.azimuth, camera.elevation = [.30, -.02, .06], .78, 145, -38
    with mujoco.Renderer(model, 480, 560) as renderer:
        renderer.update_scene(data, camera)
        return renderer.render().copy()


if __name__ == "__main__":
    rows, seed, target = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["rows"], int(sys.argv[2]), sys.argv[3]
    row = next(r for r in rows if r["seed"] == seed)
    things = c.draw_things(random.Random(seed), row["count"], row["pose"])
    calibration = dn.draw_calibration(np.random.default_rng([seed, 0]), .002, .2)
    seen = c.look(c.capture(row["pose"], things, calibration, np.random.default_rng([seed, 1])))
    advice = c.advise(seen, seen["things"])
    print(c.say(seen, seen["things"], advice))
    pose, left, _ = k.follow(row["pose"], things, seen, advice, row["off"])
    now = c.look(c.capture(pose, left, calibration, np.random.default_rng([seed, 2])))
    best, _ = c.preview(now, now["things"])
    boxes, owner = c.owned(seen["things"])
    red, sand = [.85, .2, .15, 1], [.86, .67, .22, 1]
    panels = [picture(row["pose"], things, [sand] * len(things)),
              picture(row["pose"], boxes, [red if o in advice["take"] else sand for o in owner]),
              picture(pose, left, [sand] * len(left), best["trace"]["qpos"][-1])]
    gap = np.full((480, 8, 3), 255, np.uint8)
    Image.fromarray(np.hstack([panels[0], gap, panels[1], gap, panels[2]])).save(target, quality=88)
