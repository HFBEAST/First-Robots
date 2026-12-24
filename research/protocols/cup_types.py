"""Mugs of other sizes for the unchanged simulated task. Research only: replaces values inside first_robots at run time.

A cup is a cylinder shell of 24 flat walls on a round base with one straight handle, like the product's mug. `use` switches
the whole process to that cup, for physics, contacts, grasp geometry and the noise-aware pose fit. The product's own
recognition (mug_vision) is not adapted, so only the fit in depth_noise.py may be used with other cups.
"""
from dataclasses import asdict, dataclass
import math
import random

import mujoco
import numpy as np

from first_robots import mug, tray
from research.protocols import depth_noise as dn


@dataclass(frozen=True)
class Cup:
    radius: float = .035          # outer, m
    height: float = .110
    wall: float = .004            # thickness
    reach: float = .067           # cup axis to the middle of the handle bar
    bar: tuple = (.009, .014)     # half depth (radial) and half width of the handle bar
    bar_half_height: float = .046
    mass: float = .050

    def row(self):
        return asdict(self)


REFERENCE = Cup()


def draw(rng: random.Random) -> Cup:
    """A random small mug. Ranges are fixed from what the simulated gripper can close on, not from a catalogue."""
    r, h = rng.uniform(.026, .038), rng.uniform(.080, .120)
    depth, width = rng.uniform(.005, .009), rng.uniform(.006, .014)
    gap = rng.uniform(.018, .026)  # Free space between cup wall and handle bar.
    return Cup(round(r, 4), round(h, 3), round(rng.uniform(.003, .005), 4), round(r + gap + depth, 4),
               (round(depth, 4), round(width, 4)), round(rng.uniform(.30, .42) * h, 4), round(rng.uniform(.040, .120), 3))


def scene_for(cup: Cup):
    def scene(path, task, yaw, *, scene_spec=None):
        spec = scene_spec if scene_spec is not None else mujoco.MjSpec.from_file(str(path))
        if task.get("tray_xy_m") is not None:
            tray.add_tray(spec, task["tray_xy_m"], task.get("tile"))
        obj = spec.worldbody.add_body()
        obj.name, obj.pos = "task_cylinder", task["cylinder"]["initial_center_world_m"]
        turn = lambda a: [math.cos(a / 2), 0, 0, math.sin(a / 2)]
        obj.quat = turn(math.radians(yaw))
        obj.add_freejoint().name = "cylinder_free"

        def add(name, pos, size, share, theta=0.):
            g = obj.add_geom()
            g.name, g.pos, g.quat = name, pos, turn(theta)
            g.type = mujoco.mjtGeom.mjGEOM_BOX if len(size) == 3 else mujoco.mjtGeom.mjGEOM_CYLINDER
            g.size, g.mass = list(size) + [0.] * (3 - len(size)), share * cup.mass
            g.friction, g.condim = [1, .005, .0001], 6
            g.rgba = [.14, .60, .78, 1] if name.startswith("body") else [.98, .39, .12, 1]

        half = cup.height / 2
        add("body_base", [0, 0, .003 - half], [cup.radius, .003], .24)
        for i in range(24):
            t = math.pi * i / 12
            add(f"body_wall_{i}", [(cup.radius - cup.wall / 2) * math.cos(t), (cup.radius - cup.wall / 2) * math.sin(t), .003],
                [cup.wall / 2, cup.radius * math.tan(math.pi / 24), half - .003], .60 / 24, t)
        add("handle_grip", [cup.reach, 0, 0], [*cup.bar, cup.bar_half_height], .12)
        inner, outer = cup.radius - .002, cup.reach
        for sign in (1, -1):
            add(f"handle_link_{sign}", [(inner + outer) / 2, 0, (cup.bar_half_height - .005) * sign], [(outer - inner) / 2, min(.007, cup.bar[1]), .005], .02)
        model = spec.compile()
        data = mujoco.MjData(model)
        data.qpos[:6] = task["initial_qpos_rad"]
        data.ctrl[:] = data.qpos[:6]
        mujoco.mj_forward(model, data)
        return model, data
    return scene


def use(cup: Cup) -> None:
    """Switch this process to `cup`. Called at the start of every job, since worker processes are reused."""
    mug.scene = scene_for(cup)
    mug.HANDLE_OFFSET, mug.HANDLE_HALF_SIZE = cup.reach, (*cup.bar, cup.bar_half_height)
    mug.WALL_RADIUS, mug.BASE_RADIUS, mug.WALL_HALF_WIDTH = cup.radius - cup.wall / 2, cup.radius, cup.wall / 2
    half = cup.height / 2
    walls = [((cup.radius - cup.wall / 2) * np.cos(t), (cup.radius - cup.wall / 2) * np.sin(t), .003, cup.wall / 2, cup.radius * np.tan(np.pi / 24), half - .003, t)
             for t in np.pi * np.arange(24) / 12]
    middle, length = (cup.radius - .002 + cup.reach) / 2, (cup.reach - cup.radius + .002) / 2
    links = [(middle, 0, (cup.bar_half_height - .005) * s, length, min(.007, cup.bar[1]), .005, 0) for s in (1, -1)]
    dn.MUG_BOXES = np.array(walls + [(cup.reach, 0, 0, *cup.bar, cup.bar_half_height, 0)] + links)
    dn.CENTER_Z = half


def fit_task(task: dict, cup: Cup) -> dict:
    """Task settings for this cup, changed in place. The mug starts 5 mm above the table as in the product."""
    task["cylinder"].update(radius_m=cup.radius, half_height_m=cup.height / 2, mass_kg=cup.mass)
    task["cylinder"]["initial_center_world_m"][2] = cup.height / 2 + .005
    task["placement_region"]["center_world_m"][2] = cup.height / 2
    return task


def session_for(cup: Cup, yaw, grasp=None):
    """A console session with this cup. `grasp` maps body/handle to dict(xy_offset_m, z_m, close_rad); None keeps the present."""
    from first_robots.mug_session import MugSession, TrayScene
    from research.protocols.turn_advice_check import TRAY

    use(cup)
    session = MugSession(None, float(yaw) % 360, tray=TrayScene(TRAY), continuous_heading=True, staged=True)
    fit_task(session.task, cup)
    for part, style in (grasp or {}).items():
        session.config["fixture"][part] = dict(style)
    return session


def gap_mm(cup: Cup, x, y, yaw):
    """Smallest distance between this standing cup and the tray, negative when they overlap."""
    import json
    from pathlib import Path
    from research.protocols.turn_advice_check import TRAY

    task = fit_task(json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8")), cup)
    task["tray_xy_m"] = TRAY
    task["cylinder"]["initial_center_world_m"] = [x / 1000, y / 1000, cup.height / 2]
    model, data = scene_for(cup)(task["model"], task, yaw)
    body = [g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body("task_cylinder").id]
    rim = [g for g in range(model.ngeom) if model.geom(g).name.startswith("tray_")]
    return 1000 * min(mujoco.mj_geomDistance(model, data, a, b, .2, np.zeros(6)) for a in body for b in rim)
