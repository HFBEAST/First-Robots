"""Frozen dual-depth estimate to gated contact motion; no live feedback or truth correction."""
from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .depth import CameraCalibration, DepthFrame
from .grasping import simulate_pick_place
from .language import resolve_instruction
from .perception import estimate_upright_cylinder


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


def simulate_depth_pick_place(model_path: Path, configuration: dict, observations: list[tuple[DepthFrame, DepthFrame, CameraCalibration]], binding: dict) -> tuple[dict, dict[str, np.ndarray]]:
    """Reject perception before motion; scene truth is used only by the physical task/gates."""
    required = binding["required_depth_cameras"]
    if len(required) != 2 or len(set(required)) != 2 or len(observations) != 2 or {current.frame_id for _, current, _ in observations} != set(required):
        raise ValueError("Required two depth cameras are incomplete or incorrect")
    if any(current.scene_version != binding["scene_version"] for _, current, _ in observations):
        raise ValueError("Depth scene version differs from the grasp binding")
    estimate = estimate_upright_cylinder(observations, configuration["cylinder"]["half_height_m"], binding["support_plane_z_m"])
    candidate = configuration_from_estimated_center(configuration, estimate["fit"]["center_world_m"], binding["source_site_offsets_m"])
    report, trace = simulate_pick_place(model_path, candidate)
    report["perception"] = estimate
    report["target_binding"] = {"position_input": "frozen_dual_depth_estimate", "scene_version": binding["scene_version"], "camera_ids": required.copy(), "source_center_world_m": estimate["fit"]["center_world_m"], "source_sites_world_m": {name: candidate[name] for name in binding["source_site_offsets_m"]}}
    report["scope"] = "Fixed frozen-depth feed-forward synthetic cylinder task; prior-derived Z, no live visual feedback or natural language"
    return report, trace


def simulate_instruction_pick_place(text: str, context: dict, model_path: Path, configuration: dict, observations: list[tuple[DepthFrame, DepthFrame, CameraCalibration]], binding: dict) -> tuple[dict, dict[str, np.ndarray]]:
    """Symbolic language binding only; positions still come exclusively from depth/prior."""
    if context["scene_version"] != binding["scene_version"]:
        raise ValueError("Instruction catalog differs from the depth/grasp scene version")
    resolution = resolve_instruction(text, context)
    if resolution.status != "ready":
        return {"instruction": asdict(resolution), "controller_invoked": False, "completed": False, "reason": resolution.reason}, {}
    if resolution.intent.object_id != "task_cylinder" or resolution.intent.destination_id != "region_b":
        return {"instruction": asdict(resolution), "controller_invoked": False, "completed": False, "reason": "unsupported_skill_binding"}, {}
    report, trace = simulate_depth_pick_place(model_path, configuration, observations, binding)
    report["instruction"] = asdict(resolution)
    report["controller_invoked"] = True
    report["scope"] = "Offline bounded Chinese instruction drives a fixed frozen-depth feed-forward task; no LLM, live vision or hardware claim"
    return report, trace
