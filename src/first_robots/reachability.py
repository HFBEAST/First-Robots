"""SO-101 horizontal endpoint geometry, not a collision/path/grasp safety certificate."""
from __future__ import annotations

import math

import mujoco
import numpy as np

from .grasping import PICK_PLACE_PHASES, robot_limits
from .simulation import ALL_JOINTS

# Floating-point identity/boundary screening only; never a physical tolerance or widened joint limit.
ROUND_OFF = 64 * np.finfo(np.float64).eps


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def analyze_horizontal_side_pose(model: mujoco.MjModel, target_world_m: list[float], settings: dict, gripper_command_rad: float) -> dict:
    """Enumerate exact horizontal branches from model geometry and verify them with FK.

    No seed, iteration, mj_step, actuator command or research input. An unreachable result concerns
    the exact endpoint only, NOT every pose in the numerical tolerance neighbourhood or a safe task.
    Unsupported geometry and ambiguous negative boundaries remain unresolved.
    """
    target = np.asarray(target_world_m, dtype=float)
    roll, weight, tolerance = (float(settings[key]) for key in ("wrist_roll_rad", "orientation_weight_m", "numerical_tolerance"))
    if target.shape != (3,) or not np.isfinite(target).all() or not np.isfinite([roll, weight, tolerance, gripper_command_rad]).all() or weight <= 0 or tolerance <= 0:
        raise ValueError("Finite target/roll/jaw and positive existing numerical settings are required")
    report = {"algorithm": "so101_horizontal_geometry_v1", "target_world_m": target.tolist(), "status": "unresolved", "reason": "unsupported_model_geometry", "geometry_supported": False, "branches": [], "candidates": [], "scope": "Exact horizontal endpoint for the supported model/roll/limits only; no collision, path, contact, payload or hardware certificate"}
    try:
        joints = [model.joint(name).id for name in ALL_JOINTS]
        actuators = [model.actuator(name).id for name in ALL_JOINTS]
        site_id = model.site("gripperframe").id
        bodies = model.jnt_bodyid[joints]
        limits = robot_limits(model)
    except (KeyError, ValueError) as error:
        report["detail"] = str(error)
        return report
    if not (model.nq >= 6 and model.nv >= 6 and model.nu >= 6 and np.array_equal(model.jnt_qposadr[joints], np.arange(6)) and np.array_equal(model.jnt_dofadr[joints], np.arange(6)) and np.all(model.jnt_type[joints] == mujoco.mjtJoint.mjJNT_HINGE) and np.all(model.jnt_limited[joints]) and np.all(model.actuator_ctrllimited[actuators]) and np.array_equal(model.actuator_trnid[actuators, 0], joints) and np.all(model.qpos0[:6] == 0) and np.isfinite(limits).all() and np.all(limits[:, 0] < limits[:, 1])):
        return report
    if not (np.all(model.body_parentid[bodies[1:]] == bodies[:-1]) and np.all(model.body_jntnum[bodies] == 1) and model.body_weldid[model.body_parentid[bodies[0]]] == 0 and model.site_bodyid[site_id] == bodies[4] and np.all(limits[:4, 0] > -math.pi) and np.all(limits[:4, 1] < math.pi) and limits[1:4, 0].sum() > -2 * math.pi and limits[1:4, 1].sum() < 2 * math.pi):
        return report
    if not limits[4, 0] <= roll <= limits[4, 1] or not limits[5, 0] <= gripper_command_rad <= limits[5, 1]:
        raise ValueError("Fixed roll or jaw command violates model/actuator limits")
    data = mujoco.MjData(model)
    data.qpos[:6] = [0, 0, 0, 0, roll, gripper_command_rad]
    mujoco.mj_forward(model, data)
    axes = data.xaxis[joints[:5]]
    expected_axes = np.array([[0, 0, -1], [0, 1, 0], [0, 1, 0], [0, 1, 0], [-1, 0, 0]])
    if not np.allclose(axes, expected_axes, rtol=0, atol=ROUND_OFF) or not np.allclose(data.site_xmat[site_id].reshape(3, 3)[:, 0], [1, 0, 0], rtol=0, atol=ROUND_OFF):
        return report
    pivot, shoulder, elbow, wrist = [data.xanchor[index].copy() for index in joints[:4]]
    d, a, b, c = shoulder - pivot, elbow - shoulder, wrist - elbow, data.site_xpos[site_id] - wrist
    if abs(a[1]) > ROUND_OFF or abs(b[1]) > ROUND_OFF:
        return report
    length_a, length_b = float(np.linalg.norm(a[[0, 2]])), float(np.linalg.norm(b[[0, 2]]))
    if min(length_a, length_b) <= ROUND_OFF:
        return report
    report["geometry_supported"] = True
    report["geometry"] = {"pan_pivot_world_m": pivot.tolist(), "shoulder_offset_m": d.tolist(), "first_link_m": a.tolist(), "second_link_m": b.tolist(), "wrist_to_site_m": c.tolist(), "link_lengths_m": [length_a, length_b], "joint_actuator_limits_rad": limits.tolist(), "fixed_roll_rad": roll, "jaw_command_rad": float(gripper_command_rad)}
    relative = target - pivot
    lateral = float(d[1] + c[1])
    radial_squared = float(relative[0] ** 2 + relative[1] ** 2 - lateral ** 2)
    radial_budget = ROUND_OFF * max(1, float(np.dot(relative[:2], relative[:2])), lateral ** 2)
    if radial_squared < -radial_budget:
        report.update(status="endpoint_unreachable", reason="target_inside_fixed_lateral_offset", radial_squared_m2=radial_squared)
        return report
    if radial_squared <= radial_budget:
        report.update(reason="radial_boundary_or_singular", radial_squared_m2=radial_squared)
        return report
    alpha, beta = math.atan2(a[2], a[0]), math.atan2(b[2], b[0])
    ambiguous = False
    for pitch_sum in (-math.pi, 0.0, math.pi):
        # Rotation about +Y acts as a negative rotation in the XZ plane.
        cosine, sine = math.cos(pitch_sum), math.sin(pitch_sum)
        rotated_c = np.array([cosine * c[0] + sine * c[2], -sine * c[0] + cosine * c[2]])
        for radial_sign in (1, -1):
            radius = radial_sign * math.sqrt(radial_squared)
            pan = _wrap(-(math.atan2(relative[1], relative[0]) - math.atan2(lateral, radius)))
            endpoint = np.array([radius - d[0], relative[2] - d[2]]) - rotated_c
            elbow_cosine = float((np.dot(endpoint, endpoint) - length_a ** 2 - length_b ** 2) / (2 * length_a * length_b))
            branch = {"pitch_sum_rad": pitch_sum, "radial_sign": radial_sign, "elbow_cosine": elbow_cosine}
            if abs(elbow_cosine) > 1 + ROUND_OFF:
                report["branches"].append({**branch, "outcome": "outside_two_link_annulus"})
                continue
            if abs(abs(elbow_cosine) - 1) <= ROUND_OFF:
                report["branches"].append({**branch, "outcome": "unresolved_two_link_boundary"})
                ambiguous = True
                continue
            for elbow_sign in (1, -1):
                delta = elbow_sign * math.acos(elbow_cosine)
                first_angle = math.atan2(endpoint[1], endpoint[0]) - math.atan2(length_b * math.sin(delta), length_a + length_b * math.cos(delta))
                shoulder_q = _wrap(alpha - first_angle)
                elbow_q = _wrap(beta - alpha - delta)
                wrist_q = pitch_sum - shoulder_q - elbow_q
                qpos = np.array([pan, shoulder_q, elbow_q, wrist_q, roll, gripper_command_rad])
                excluded = []
                for index, name in enumerate(ALL_JOINTS):
                    deficit = max(float(limits[index, 0] - qpos[index]), float(qpos[index] - limits[index, 1]), 0.0)
                    if deficit > 0:
                        excluded.append({"joint": name, "value_rad": float(qpos[index]), "lower_rad": float(limits[index, 0]), "upper_rad": float(limits[index, 1]), "deficit_rad": deficit})
                        if deficit <= ROUND_OFF * max(1, abs(float(qpos[index]))):
                            ambiguous = True
                # Candidate FK is a private mathematical reconstruction, even for excluded angles.
                # It is never stepped or applied to the task/controller state.
                data.qpos[:6] = qpos
                mujoco.mj_forward(model, data)
                approach = data.site_xmat[site_id].reshape(3, 3)[:, 0]
                position_error = data.site_xpos[site_id] - target
                residual = float(np.linalg.norm(np.r_[position_error, weight * approach[2]]))
                verified = bool(np.isfinite(residual) and residual <= tolerance)
                outcome = {**branch, "elbow_sign": elbow_sign, "qpos_rad": qpos.tolist(), "excluded_joints": excluded, "fk_verified": verified, "position_residual_m": float(np.linalg.norm(position_error)), "weighted_pose_residual_m": residual, "approach_world_axis": approach.tolist(), "site_world_m": data.site_xpos[site_id].tolist(), "outcome": "joint_limit_excluded" if excluded else "valid_endpoint_witness"}
                report["branches"].append(outcome)
                if not verified:
                    report.update(reason="analytic_fk_disagreement")
                    return report
                if not excluded:
                    report["candidates"].append(outcome)
    if report["candidates"]:
        report.update(status="endpoint_reachable", reason="verified_endpoint_witness")
    elif ambiguous:
        report.update(reason="negative_conclusion_numerically_ambiguous")
    else:
        report.update(status="endpoint_unreachable", reason="all_exact_horizontal_branches_excluded")
    return report


def preflight_pick_place_endpoints(model: mujoco.MjModel, configuration: dict, *, sequence=PICK_PLACE_PHASES) -> dict:
    """Conservative exact-horizontal prerequisites only; never a whole-task safety approval."""
    phases = [(phase, target, gripping) for phase, target, gripping in sequence if target is not None]
    queries = []
    for index, (phase, target, gripping) in enumerate(phases):
        jaw = configuration["closed_gripper_command_rad"] if gripping else configuration["initial_qpos_rad"][5]
        query = analyze_horizontal_side_pose(model, configuration[target], configuration["side_pose_ik"], jaw)
        queries.append({"phase": phase, "target_key": target, "gripping": gripping, "query": query})
        if query["status"] != "endpoint_reachable":
            return {"status": "blocked" if query["status"] == "endpoint_unreachable" else "unresolved", "blocking_phase": phase, "reason": query["reason"], "queries": queries, "not_checked_phases": [item[0] for item in phases[index + 1:]], "scope": "Exact horizontal endpoints only; no collision/path/contact prediction or automatic alternate pose"}
    return {"status": "ready", "blocking_phase": None, "reason": "all_positional_endpoints_have_witnesses", "queries": queries, "not_checked_phases": [], "scope": "Exact horizontal endpoints only; original iterative IK and all physical gates still required"}
