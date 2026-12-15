"""Frozen dual-depth estimate to gated contact motion; no live feedback or truth correction."""
from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from .depth import CameraCalibration, DepthFrame, MujocoDepthFrameSource, add_fixed_cameras, calibration_from_model
from .grasping import build_cylinder_scene, cylinder_contacts, simulate_pick_place
from .language import resolve_instruction
from .perception import estimate_upright_cylinder

DepthPairs = list[tuple[DepthFrame, DepthFrame, CameraCalibration]]


class ObservationError(ValueError):
    """A scene or observation failed before the task controller was invoked."""


def capture_scene_depth(model_path: Path, configuration: dict, observation: dict) -> DepthPairs:
    """Render same-pose empty/current depth once in a separate virtual scene."""
    duration = configuration["fixture_settle_s"]
    spec = mujoco.MjSpec.from_file(str(model_path))
    add_fixed_cameras(spec, observation)
    empty_model = spec.compile()
    empty_data = mujoco.MjData(empty_model)
    model, data = build_cylinder_scene(model_path, configuration, scene_spec=spec)
    return capture_settled_pairs(empty_model, empty_data, model, data, duration, observation, cylinder_contacts)


def capture_settled_pairs(empty_model, empty_data, model, data, duration, observation, contact_check):
    """Capture a paired background at the same settled arm pose for each depth camera."""
    if not 0 < duration <= 60 or len(observation["cameras"]) != 2:
        raise ValueError("Invalid paired-depth capture settings")
    for _ in range(int(np.ceil(duration / model.opt.timestep))):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    contacts = contact_check(model, data)
    if (not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or any(w.number for w in data.warning)
            or contacts["forbidden_penetrations"] or not contacts["floor_support_force_n"] > 0):
        raise ValueError("Invalid settled observation scene")
    empty_data.qpos[:] = data.qpos[:empty_model.nq]
    empty_data.qvel[:] = data.qvel[:empty_model.nv]
    mujoco.mj_forward(empty_model, empty_data)
    empty = MujocoDepthFrameSource(empty_model, empty_data, observation)
    current = MujocoDepthFrameSource(model, data, observation)
    return [(empty.capture(name), current.capture(name), calibration_from_model(model, data, name, observation))
            for name in observation["cameras"]]


def configuration_from_estimated_center(configuration: dict, center_world_m: list[float], source_site_offsets_m: dict) -> dict:
    """Replace only the three source targets; do not read the physical object position."""
    names = ("pregrasp_site_world_m", "grasp_site_world_m", "lift_site_world_m")
    center = np.asarray(center_world_m, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all() or set(source_site_offsets_m) != set(names):
        raise ValueError("A finite estimated XYZ and exactly three source-site offsets are required")
    candidate = copy.deepcopy(configuration)
    for name in names:
        offset = np.asarray(source_site_offsets_m[name], dtype=float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("Source-site offset must be finite XYZ")
        target = center + offset
        if not np.isfinite(target).all():
            raise ValueError("Estimated source target is nonfinite")
        candidate[name] = target.tolist()
    return candidate


def _bind_depth(configuration: dict, observations: DepthPairs, binding: dict) -> tuple[dict, dict]:
    required = binding["required_depth_cameras"]
    if len(required) != 2 or len(set(required)) != 2 or len(observations) != 2 or {current.frame_id for _, current, _ in observations} != set(required):
        raise ValueError("Required two depth cameras are incomplete or incorrect")
    if any(current.scene_version != binding["scene_version"] for _, current, _ in observations):
        raise ValueError("Depth scene version differs from the grasp binding")
    estimate = estimate_upright_cylinder(observations, configuration["cylinder"]["half_height_m"], binding["support_plane_z_m"])
    candidate = configuration_from_estimated_center(configuration, estimate["fit"]["center_world_m"], binding["source_site_offsets_m"])
    return candidate, estimate


def simulate_depth_pick_place(model_path: Path, configuration: dict, observations: DepthPairs, binding: dict) -> tuple[dict, dict[str, np.ndarray]]:
    """Reject perception before motion; scene truth is used only by the physical task/gates."""
    try:
        candidate, estimate = _bind_depth(configuration, observations, binding)
    except (ValueError, np.linalg.LinAlgError) as error:
        raise ObservationError(str(error)) from error
    required = binding["required_depth_cameras"]
    report, trace = simulate_pick_place(model_path, candidate)
    report["perception"] = estimate
    report["target_binding"] = {"position_input": "frozen_dual_depth_estimate", "scene_version": binding["scene_version"], "camera_ids": required.copy(), "source_center_world_m": estimate["fit"]["center_world_m"], "source_sites_world_m": {name: candidate[name] for name in binding["source_site_offsets_m"]}}
    report["scope"] = "Fixed frozen-depth feed-forward synthetic cylinder task; prior-derived Z, no live visual feedback or natural language"
    return report, trace


def simulate_instruction_pick_place(text: str, context: dict, model_path: Path, configuration: dict, observations: DepthPairs | Callable[[], DepthPairs], binding: dict) -> tuple[dict, dict[str, np.ndarray]]:
    """Defer optional snapshot acquisition until the registered skill is selected."""
    if context["scene_version"] != binding["scene_version"]:
        raise ObservationError("Instruction catalog differs from the depth/grasp scene version")
    resolution = resolve_instruction(text, context)
    if resolution.status != "ready":
        return {"instruction": asdict(resolution), "controller_invoked": False, "completed": False, "reason": resolution.reason}, {}
    if resolution.intent.object_id != "task_cylinder" or resolution.intent.destination_id != "region_b":
        return {"instruction": asdict(resolution), "controller_invoked": False, "completed": False, "reason": "unsupported_skill_binding"}, {}
    if callable(observations):
        observations = observations()
    report, trace = simulate_depth_pick_place(model_path, configuration, observations, binding)
    report["instruction"] = asdict(resolution)
    report["controller_invoked"] = True
    report["scope"] = "Offline bounded Chinese instruction drives a fixed frozen-depth feed-forward task; no LLM, live vision or hardware claim"
    return report, trace


def simulate_scene_instruction(text: str, context: dict, model_path: Path, configuration: dict, observation: dict, binding: dict) -> tuple[dict, dict[str, np.ndarray]]:
    """Run one simulated instruction. Observation setup is separate from task motion."""
    def capture() -> DepthPairs:
        if (observation["scene_version"] != binding["scene_version"]
                or set(observation["cameras"]) != set(binding["required_depth_cameras"])):
            raise ObservationError("Observation cameras or scene version differ from the binding")
        try:
            return capture_scene_depth(model_path, configuration, observation)
        except (ValueError, RuntimeError, mujoco.FatalError) as error:
            raise ObservationError(str(error)) from error

    try:
        return simulate_instruction_pick_place(text, context, model_path, configuration, capture, binding)
    except ObservationError as error:
        return {"controller_invoked": False, "motion_started": False, "completed": False,
                "reason": "observation_failed", "detail": str(error)}, {}
