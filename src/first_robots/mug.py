"""Known-pose empty mug and part-specific contacts for the simulated SO-101."""
from __future__ import annotations

import copy
import math

import mujoco
import numpy as np

from . import grasping, tray

JAW = {"gripper": "fixed_jaw_force_n", "moving_jaw_so101_v1": "moving_jaw_force_n"}
HANDLE_OFFSET = .067
HANDLE_HALF_SIZE = (.009, .014, .046)
WALL_RADIUS = .033
BASE_RADIUS = .035
WALL_HALF_WIDTH = .002


def scene(path, task, yaw, *, scene_spec=None):
    """A free rigid mug. All dimensions in m. The controller tracks the outer body envelope."""
    spec = scene_spec if scene_spec is not None else mujoco.MjSpec.from_file(str(path))
    if task.get("tray_xy_m") is not None:
        tray.add_tray(spec, task["tray_xy_m"], task.get("tile"))
    for k, (kind, x, y, z, a, b, c, turn) in enumerate(task.get("things", ())):  # Fixed solids on the table, half sizes in m.
        g = spec.worldbody.add_geom()
        g.name, g.pos, g.quat = f"thing_{k}", [x, y, z], [math.cos(turn / 2), 0, 0, math.sin(turn / 2)]
        g.type = mujoco.mjtGeom.mjGEOM_BOX if kind == "box" else mujoco.mjtGeom.mjGEOM_CYLINDER
        g.size, g.rgba = ([a, b, c] if kind == "box" else [a, c, 0]), [.86, .67, .22, 1]
    obj = spec.worldbody.add_body()
    obj.name = "task_cylinder"
    obj.pos = task["cylinder"]["initial_center_world_m"]
    angle = math.radians(yaw)
    obj.quat = [math.cos(angle / 2), 0, 0, math.sin(angle / 2)]
    obj.add_freejoint().name = "cylinder_free"

    def add(name, pos, size, mass, theta=0):
        g = obj.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX if len(size) == 3 else mujoco.mjtGeom.mjGEOM_CYLINDER
        g.size = list(size) + [0.] * (3 - len(size))
        g.pos = pos
        g.quat = [math.cos(theta / 2), 0, 0, math.sin(theta / 2)]
        g.mass = mass
        g.friction = [1, .005, .0001]
        g.condim = 6
        g.rgba = [.14, .60, .78, 1] if name.startswith("body") else [.98, .39, .12, 1]

    add("body_base", [0, 0, -.052], [BASE_RADIUS, .003], .012)
    for i in range(24):
        t = math.pi * i / 12
        add(f"body_wall_{i}", [WALL_RADIUS * math.cos(t), WALL_RADIUS * math.sin(t), .003],
            [WALL_HALF_WIDTH, .035 * math.tan(math.pi / 24), .052], .030 / 24, t)
    add("handle_grip", [HANDLE_OFFSET, 0, 0], HANDLE_HALF_SIZE, .006)
    for sign in (1, -1):
        add(f"handle_link_{sign}", [.050, 0, .041 * sign], [.017, .007, .005], .001)
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:6] = task["initial_qpos_rad"]
    data.ctrl[:] = data.qpos[:6]
    mujoco.mj_forward(model, data)
    return model, data


def contacts(model, data, part):
    """Original negative penetration gate, with contact restricted to the selected part."""
    floor = model.geom("floor").id
    mug = model.body("task_cylinder").id
    jaws = {model.body(b).id: k for b, k in JAW.items()}
    forces = {k: 0. for k in JAW.values()}
    forces["floor_support_force_n"] = 0.
    forces["tray_support_force_n"] = 0.
    blocked, parts = [], set()
    for i, ct in enumerate(data.contact):
        g, h = int(ct.geom1), int(ct.geom2)
        a, b = model.geom_bodyid[[g, h]]
        if model.body_weldid[a] == model.body_weldid[b] == 0:
            continue
        if b == mug:
            g, h, a, b = h, g, b, a
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, force)
        if a == mug:
            name = model.geom(g).name
            if model.geom(h).name == "tray_base" and name == "body_base":
                forces["tray_support_force_n"] += float(force[0])
                continue
            if h == floor and name == "body_base":
                forces["floor_support_force_n"] += float(force[0])
                continue
            if b in jaws and (model.geom(h).name.startswith(("fixed_jaw_", "moving_jaw_")) or model.geom_group[h] == 4):
                if name.startswith(part + "_"):
                    forces[jaws[b]] += float(force[0])
                    if force[0] > 0:
                        parts.add(name)
                    continue
        if ct.dist < 0 or force[0] > 0:
            blocked.append([model.geom(g).name or int(g), model.geom(h).name or int(h), float(ct.dist)])
    return {**forces, "forbidden_penetrations": blocked, "mug_contact": sorted(parts)}


def _approach_heading(model, site, seed, settings):
    pose = grasping.solve_side_pose(model, site, seed, settings)
    if not pose["converged"]:
        return None, seed
    axis = pose["approach_world_axis"]
    return math.atan2(axis[1], axis[0]), pose["qpos_rad"]


def compensate_heading(model, task, offset, dest):
    """Rotate the gripper-to-mug offset by the approach heading change between grasp and place.

    A side grasp keeps the approach axis horizontal, so the held mug turns with the arm. Without this,
    a fixed world offset moves the mug centre by about 2|offset|sin(dpsi/2). Leaves targets unchanged
    if either side pose does not converge. Release settling and sag are not modelled.
    """
    settings = task["side_pose_ik"]
    grasp, seed = _approach_heading(model, task["grasp_site_world_m"], task["initial_qpos_rad"], settings)
    if grasp is None:
        return dict(applied=False, reason="grasp_ik")
    xy, place, steps, moved = dest + offset, None, 0, math.inf
    for steps in range(1, 13):  # Fixed point contracts about fourfold per step in the tested workspace.
        place, _ = _approach_heading(model, [*xy.tolist(), task["place_site_world_m"][2]], seed, settings)
        if place is None:
            return dict(applied=False, reason="place_ik")
        turn = place - grasp
        rotated = dest + np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]]) @ offset
        moved = float(np.linalg.norm(rotated - xy))
        xy = rotated
        if moved < 1e-5:
            break
    else:
        return dict(applied=False, reason="not_converged", residual_m=moved)
    for phase in ("transfer", "place"):
        task[phase + "_site_world_m"][:2] = xy.tolist()
    return dict(applied=True, grasp_heading_deg=math.degrees(grasp), place_heading_deg=math.degrees(place),
                iterations=steps, residual_m=moved, place_xy_m=xy.tolist(), shift_m=float(np.linalg.norm(xy - dest - offset)))


def configure(base, yaw, part, fixture, *, model=None):
    task = copy.deepcopy(base)
    origin = np.array(fixture["source_xy_m"])
    dest = np.array(fixture["destination_xy_m"])
    task["cylinder"]["initial_center_world_m"][:2] = origin.tolist()
    task["placement_region"]["center_world_m"][:2] = dest.tolist()
    style = fixture[part]
    task["closed_gripper_command_rad"] = style["close_rad"]
    theta = math.radians(yaw)
    offset = np.array(style["xy_offset_m"], dtype=float)
    if part == "handle":
        offset += HANDLE_OFFSET * np.array([math.cos(theta), math.sin(theta)])
    for phase in ("pregrasp", "grasp", "lift", "transfer", "place"):
        xy = (dest if phase in ("transfer", "place") else origin) + offset
        z = style["z_m"] if phase in ("grasp", "place") else .160
        task[phase + "_site_world_m"] = [*xy.tolist(), z]
    if "tray_xy_m" in task:
        task["place_site_world_m"][2] += tray.BED
        task["placement_region"]["center_world_m"][2] += tray.BED
    if fixture.get("heading_compensation"):
        if model is None:
            raise ValueError("Heading compensation needs the robot model")
        task["heading_compensation"] = compensate_heading(model, task, offset, dest)
    return task


def trial(path, base, yaw, part, fixture, *, physical_pose=None, continuous_heading=False, on_step=None, lift_only=False):
    if part not in ("handle", "body"):
        raise ValueError("Unregistered candidate")
    if continuous_heading:
        if (base.get("tray_xy_m") is None and not lift_only) or not 0 <= yaw < 360:
            raise ValueError("Continuous heading needs a tray and a finite angle in [0, 360)")
    elif yaw not in (0, 90, 180):
        raise ValueError("Unknown mug pose")
    robot = mujoco.MjModel.from_xml_path(str(path)) if fixture.get("heading_compensation") else None
    task = configure(base, yaw, part, fixture, model=robot)
    # Control targets stay bound to the estimate. Only the physical scene uses the actual pose.
    scene_yaw = yaw
    if physical_pose is not None:
        source_xy, scene_yaw = physical_pose
        task["cylinder"]["initial_center_world_m"][:2] = source_xy
    model, data = scene(path, task, scene_yaw)
    obj = model.body("task_cylinder")
    if (model.nq != 13 or not np.isclose(obj.mass[0], task["cylinder"]["mass_kg"])
            or not np.allclose(data.geom("handle_grip").xpos[:2] - data.body("task_cylinder").xpos[:2],
                               HANDLE_OFFSET * np.array([math.cos(math.radians(scene_yaw)), math.sin(math.radians(scene_yaw))]))):
        raise ValueError("Incorrect free mug fixture")
    facts = {"mass_kg": float(obj.mass[0]), "com_local_m": obj.ipos.tolist(),
             "handle_world_m": data.geom("handle_grip").xpos.tolist(), "task": task}
    result, trace = grasping._simulate_scene(model, data, task, lambda m, d: contacts(m, d, part), on_step=on_step,
                                             segment="lift" if lift_only else "full")
    if lift_only and result["completed"]:
        facts["state"] = data
    result["scope"] = ("Single empty simulated mug, known pose, selected region, no camera"
                       if physical_pose is None else "Paired-depth targets with separate simulated mug pose")
    return facts, result, trace


def save_replay(path, task, yaw, trace):
    """Render the completed execution only. A green disk marks the selected region."""
    from PIL import Image

    model, data = scene(task["model"], task, yaw)
    frames = [Image.fromarray(frame) for frame in grasping._render_replay(model, data, task, trace, 50)]
    with path.open("xb") as stream:
        frames[0].save(stream, format="GIF", save_all=True, append_images=frames[1:], loop=0,
                       duration=[70] * (len(frames) - 1) + [1500])
