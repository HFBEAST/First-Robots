"""Optional precheck for the gripping phases: step perturbed copies of the current state.

Opt-in only. A task enables it with ``"held_check": true``; the default precheck is unchanged otherwise.
The default precheck interpolates the arm with the object left at the phase start, so it cannot see the
held object being pushed, swinging or sweeping into the tray. This check instead steps the phase from a
copy of the current state with the same commands, in four models whose sliding friction is scaled by
0.5 or 1.5 and whose object mass and inertia are scaled by 0.5 or 2. Any stopping event in any copy blocks
the phase before motion. The nominal model is left out on purpose: in a deterministic simulator it would
reproduce the execution exactly, which would hide model error. Simulation evidence only (research runs
047-050); it is not a hardware safety guarantee, and the per-step contact check still runs during motion.
"""
from __future__ import annotations

from copy import copy

import mujoco
import numpy as np

from .grasping import robot_limits

FRICTION_SCALE = (0.5, 1.5)
MASS_SCALE = (0.5, 2.0)
MEMBERS = tuple((f, m) for f in FRICTION_SCALE for m in MASS_SCALE)


def perturbed(model: mujoco.MjModel, friction: float, mass: float) -> mujoco.MjModel:
    """Independent copy with every sliding friction and the object mass/inertia scaled."""
    other = copy(model)
    other.geom_friction[:, 0] *= friction
    body = other.body("task_cylinder").id
    other.body_mass[body] *= mass
    other.body_inertia[body] *= mass
    return other


def rollout(physics, start, goal, duration, hold, contact_check):
    """Step one phase from the state of ``start`` in ``physics``, in the controller's order of checks."""
    data = mujoco.MjData(physics)
    for name in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart"):
        getattr(data, name)[:] = getattr(start, name)
    data.time = start.time
    limits = robot_limits(physics)
    dt = physics.opt.timestep
    steps = int(np.ceil((duration + hold) / dt))
    origin = start.qpos[:6].copy()
    for step in range(steps + 1):
        if step:
            mujoco.mj_forward(physics, data)
            if not (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all() and np.isfinite(data.ctrl).all()):
                return dict(event="nonfinite_simulation_state", step=step, blocking_contacts=[])
            if any(w.number > 0 for w in data.warning):
                return dict(event="simulator_warning", step=step, blocking_contacts=[])
            if np.any(data.qpos[:6] < limits[:, 0]) or np.any(data.qpos[:6] > limits[:, 1]):
                return dict(event="actual_joint_limit_violation", step=step, blocking_contacts=[])
            hits = contact_check(physics, data)["forbidden_penetrations"]
            if hits:
                return dict(event="forbidden_actual_penetration", step=step, blocking_contacts=hits)
        if step == steps:
            break
        fraction = min(1.0, step * dt / duration)
        data.ctrl[:] = origin + fraction ** 2 * (3 - 2 * fraction) * (goal - origin)
        mujoco.mj_step(physics, data)
    return None


def predict(model, data, goal, duration, hold, contact_check):
    """First perturbed copy that stops, or None. Never changes ``model`` or ``data``."""
    for friction, mass in MEMBERS:
        first = rollout(perturbed(model, friction, mass), data, np.asarray(goal), duration, hold, contact_check)
        if first:
            return dict(friction=friction, mass=mass, event=first["event"], step=first["step"],
                        seconds=first["step"] * model.opt.timestep,
                        blocking_contacts=[list(c) for c in first["blocking_contacts"][:3]])
    return None
