"""What the camera policy sees: colour pictures from the console's two fixed cameras.

    python -m research.protocols.act_eyes demos-20261700            # renders the demonstrations for training
    python -m research.protocols.act_eyes demos-20261700 --things   # the same with coloured things that the arm never touches
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys
import time

import mujoco
import numpy as np

from research.protocols.act_demos import OUT, TRAY

SIZE = (120, 160)  # Height, width. The fixed cameras are 4:3.
EVERY = 10  # Ticks between rendered pictures of a demonstration.
CAMERA_M, CAMERA_DEG = .002, .2  # Cameras are never exactly where they should be; same size as in every noisy check.


def draw_shift(rng):
    """One fixed error per camera: (offset in m, small turn in rad)."""
    return [(rng.normal(0, CAMERA_M, 3), np.radians(rng.normal(0, CAMERA_DEG, 3))) for _ in range(2)]


def table(center_m=(.355, 0.), yaw=0., things=(), tray=TRAY, colours=None, shift=None):
    """(model, data) of the simulated table with both cameras in it. `colours`: rgb per thing, else the preview's plain sand."""
    from first_robots import depth, mug

    task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
    task.update(tray_xy_m=tuple(tray), things=tuple(things))
    task["cylinder"]["initial_center_world_m"][:2] = center_m
    spec = mujoco.MjSpec.from_file(task["model"])
    depth.add_fixed_cameras(spec, json.loads(Path("config/sim_depth_observation.json").read_text(encoding="utf-8")))
    model, data = mug.scene(task["model"], task, yaw, scene_spec=spec)
    for k, rgb in enumerate(colours or ()):
        model.geom(f"thing_{k}").rgba[:3] = rgb
    if shift is not None:
        move(model, shift)
    return model, data, task


def cameras():
    return list(json.loads(Path("config/sim_depth_observation.json").read_text(encoding="utf-8"))["cameras"])


def move(model, shift, home=None):
    for name, (offset, turn) in zip(cameras(), shift):
        k = model.camera(name).id
        pos, quat = (model.cam_pos[k], model.cam_quat[k]) if home is None else (home[0][k], home[1][k])
        spin, new = np.zeros(4), np.zeros(4)
        angle = float(np.linalg.norm(turn))
        mujoco.mju_axisAngle2Quat(spin, turn / angle if angle else np.array([0, 0, 1.]), angle)
        mujoco.mju_mulQuat(new, spin, quat)
        model.cam_pos[k], model.cam_quat[k] = pos + offset, new


class Eyes:
    """Renders both cameras of one model as uint8 (2, 3, height, width)."""

    def __init__(self, model):
        self.names, self.renderer = cameras(), mujoco.Renderer(model, *SIZE)

    def __call__(self, data):
        out = []
        for name in self.names:
            self.renderer.update_scene(data, camera=name)
            out.append(self.renderer.render().transpose(2, 0, 1))
        return np.stack(out)

    def close(self):
        self.renderer.close()


def harmless(rng, pose, path):
    """Up to four things as in the clutter checks, without those that this demonstration would touch."""
    from research.protocols import clutter

    things = clutter.draw_things(rng, rng.randint(0, 4), list(pose))
    if not things:
        return []
    model, data, _ = table((pose[0] / 1000, pose[1] / 1000), pose[2], things)
    name, hit = {model.geom(f"thing_{k}").id: k for k in range(len(things))}, set()
    for q in path:
        data.qpos[:] = q
        mujoco.mj_forward(model, data)
        hit |= {name[g] for c in data.contact if c.dist < 0 for g in (int(c.geom1), int(c.geom2)) if g in name}
    return [t for k, t in enumerate(things) if k not in hit]


def pictures(job):
    """Pictures of some demonstrations, each with its own small camera error and, if asked for, its own things."""
    data_name, episodes, seed, clutter = job
    d = np.load(OUT / f"{data_name}.npz")
    model, data, _ = table()
    home, eyes, out = (model.cam_pos.copy(), model.cam_quat.copy()), Eyes(model), []
    for e in episodes:
        first, paint = d["ends"][e - 1] if e else 0, np.random.default_rng([seed, e, 1])
        if clutter:
            things = harmless(random.Random(f"{seed}-{e}"), d["pose"][e], d["qpos"][first:d["ends"][e]])
            eyes.close()
            model, data, _ = table(things=things, colours=[paint.uniform(.05, .95, 3) for _ in things])
            eyes = Eyes(model)
        move(model, draw_shift(np.random.default_rng([seed, e])), home)
        for q in d["qpos"][first:d["ends"][e]:EVERY]:
            data.qpos[:] = q
            mujoco.mj_forward(model, data)
            out.append(eyes(data))
    eyes.close()
    return np.stack(out)


if __name__ == "__main__":
    name, clutter, begin = sys.argv[1], "--things" in sys.argv, time.time()
    d = np.load(OUT / f"{name}.npz")
    count = len(d["ends"])
    first = np.r_[0, d["ends"][:-1]]
    with ProcessPoolExecutor(10) as pool:
        got = list(pool.map(pictures, [(name, list(map(int, part)), 1, clutter) for part in np.array_split(np.arange(count), 40)]))
    at = np.concatenate([np.arange(a, b, EVERY) for a, b in zip(first, d["ends"])])
    seen = np.concatenate(got)
    assert len(at) == len(seen)
    np.save(OUT / f"{name}-seen{'-things' if clutter else ''}.npy", seen)
    np.save(OUT / f"{name}-at.npy", at)
    print(seen.shape, round(seen.nbytes / 1e9, 2), "GB", round(time.time() - begin), "s")
