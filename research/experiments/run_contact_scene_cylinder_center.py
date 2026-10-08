"""Evaluate a known-cylinder center from frozen contact-scene depth; never execute it."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from dataclasses import asdict, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import mujoco
import numpy as np
from PIL import Image
from experiment_management.run import RunRecorder, sha256_bytes, strict_json_bytes, write_json_pair
from first_robots.depth import CameraCalibration, DepthFrame, MujocoDepthFrameSource, add_fixed_cameras, calibration_from_model
from first_robots.grasping import build_cylinder_scene
from first_robots.perception import depth_foreground, estimate_upright_cylinder


def input_file(path: Path) -> dict:
    return {"kind": "frozen_input", "path": path.relative_to(ROOT).as_posix(), "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    experiment_path = ROOT / parser.parse_args().config
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    observation_path = ROOT / experiment["observation_configuration"]
    observation = json.loads(observation_path.read_text(encoding="utf-8"))
    task_path = ROOT / observation["task_configuration"]
    task = json.loads(task_path.read_text(encoding="utf-8"))
    predecessor_path = ROOT / experiment["predecessor"]
    predecessor = json.loads(predecessor_path.read_text(encoding="utf-8"))
    prior = predecessor["observations"]
    if predecessor["status"] != "passed_pending_human_review" or not prior["fixture_valid"] or not prior["settled_physics_identical_to_base"] or prior["offsamples"] != 0 or not all(item["plane_check_passed"] for item in prior["cameras"].values()):
        raise RuntimeError("Coordinate prerequisites have not passed")
    frozen = ROOT / experiment["frozen_artifacts"]
    rid = experiment["experiment_id"]
    output = ROOT / "research/artifacts" / rid
    result_path = ROOT / "research/reports" / f"{rid}.result.json"
    record_path = ROOT / "research/experiments" / f"{rid}.execution.record.json"
    if any(path.exists() for path in (output, result_path, record_path, ROOT / "research/runs" / f"{rid}.json")):
        raise FileExistsError("Refusing to overwrite center-estimation evidence")
    model_path = ROOT / task["model"]
    inputs = [input_file(path) for path in (experiment_path, observation_path, task_path, ROOT / experiment["plan"], predecessor_path, frozen / "settled-state.npz", Path(__file__), ROOT / "src/first_robots/depth.py", ROOT / "src/first_robots/perception.py", ROOT / "src/first_robots/grasping.py", ROOT / "src/first_robots/simulation.py", ROOT / "tests/test_depth.py", ROOT / "tests/test_perception.py", ROOT / "requirements-simulation.txt")]
    inputs.extend(input_file(frozen / f"{name}-{suffix}") for name in observation["cameras"] for suffix in ("depth.npy", "calibration.json"))
    inputs.extend(input_file(path) for path in sorted(model_path.parent.rglob("*")) if path.is_file())
    with RunRecorder(run_id=rid, objective="Estimate the known upright-cylinder center from frozen dual-depth observations, before camera-driven action.", script=Path(__file__), repo_root=ROOT, output_root=ROOT / "research/runs", parameters={"experiment": experiment, "task": task, "observation": observation}, random_seed=None, inputs=inputs, baseline={"kind": "coordinate_prerequisite", "reference": predecessor["run_id"]}, level="formal") as recorder:
        recorder.manifest["runtime"]["packages"] = {name: importlib.metadata.version(name) for name in ("mujoco", "numpy", "Pillow", "experiment-management")}
        output.mkdir(parents=True)
        spec = mujoco.MjSpec.from_file(str(model_path))
        add_fixed_cameras(spec, observation)
        empty_model = spec.compile()
        empty_data = mujoco.MjData(empty_model)
        model, data = build_cylinder_scene(model_path, task, scene_spec=spec)
        with np.load(frozen / "settled-state.npz") as state:
            data.qpos[:] = state["qpos"]
            data.qvel[:] = state["qvel"]
            empty_data.qpos[:] = state["qpos"][:empty_model.nq]
            empty_data.qvel[:] = state["qvel"][:empty_model.nv]
        # Fixture reconstruction only. There is no mj_step or control command in this experiment.
        mujoco.mj_forward(model, data)
        mujoco.mj_forward(empty_model, empty_data)
        geometry_matches = {}
        for index in range(empty_model.ngeom):
            name = mujoco.mj_id2name(empty_model, mujoco.mjtObj.mjOBJ_GEOM, index)
            other = model.geom(name).id if name else index
            geometry_matches[str(index) + ":" + str(name)] = bool(np.array_equal(empty_data.geom_xpos[index], data.geom_xpos[other]) and np.array_equal(empty_data.geom_xmat[index], data.geom_xmat[other]) and np.array_equal(empty_model.geom_size[index], model.geom_size[other]) and empty_model.geom_type[index] == model.geom_type[other])
        reference_valid = bool(model.ngeom == empty_model.ngeom + 1 and all(geometry_matches.values()) and np.array_equal(empty_data.qpos, data.qpos[:empty_model.nq]))
        source = MujocoDepthFrameSource(model, data, observation)
        empty_source = MujocoDepthFrameSource(empty_model, empty_data, observation)
        cameras, pairs, empty_pairs = {}, [], []
        for name in observation["cameras"]:
            serialized = json.loads((frozen / f"{name}-calibration.json").read_text(encoding="utf-8"))
            calibration_values = {field.name: serialized[field.name] for field in fields(CameraCalibration)}
            for key in ("position_world_m", "world_from_optical"):
                calibration_values[key] = np.asarray(calibration_values[key])
            calibration = CameraCalibration(**calibration_values)
            compiled = calibration_from_model(model, data, name, observation)
            empty_calibration = calibration_from_model(empty_model, empty_data, name, observation)
            calibration_matches = all(np.array_equal(value, asdict(compiled)[key]) and np.array_equal(value, asdict(empty_calibration)[key]) for key, value in asdict(calibration).items())
            current = DepthFrame(name, observation["scene_version"], "mujoco_depth_render", np.load(frozen / f"{name}-depth.npy"))
            reference = empty_source.capture(name)
            replay_identical = bool(np.array_equal(source.capture(name).depth_m, current.depth_m))
            mask, components = depth_foreground(reference, current, calibration)
            empty_mask, empty_components = depth_foreground(reference, reference, calibration)
            np.save(output / f"{name}-reference-depth.npy", reference.depth_m)
            Image.fromarray(mask.astype(np.uint8) * 255).save(output / f"{name}-foreground-mask.png")
            cameras[name] = {"current_depth_path": (frozen / f"{name}-depth.npy").relative_to(ROOT).as_posix(), "calibration_path": (frozen / f"{name}-calibration.json").relative_to(ROOT).as_posix(), "frozen_depth_replay_identical": replay_identical, "calibrations_match": bool(calibration_matches), "components": components, "empty_control_pixel_count": int(empty_mask.sum()), "empty_control_component_count": len(empty_components)}
            pairs.append((reference, current, calibration))
            empty_pairs.append((reference, reference, calibration))
        prerequisite_valid = reference_valid and len(cameras) == 2 and all(item["frozen_depth_replay_identical"] and item["calibrations_match"] for item in cameras.values())
        half_height, support_z = task["cylinder"]["half_height_m"], experiment["support_plane_z_m"]
        estimate, failure, repeat_identical = None, None, False
        if prerequisite_valid:
            try:
                estimate = estimate_upright_cylinder(pairs, half_height, support_z)
                repeat_identical = estimate == estimate_upright_cylinder(pairs, half_height, support_z)
            except ValueError as error:
                failure = str(error)
        else:
            failure = "Frozen replay or reference geometry/calibration prerequisite failed; fit not attempted"
        empty_reject_reason = None
        try:
            estimate_upright_cylinder(empty_pairs, half_height, support_z)
        except ValueError as error:
            empty_reject_reason = str(error)
        negative_valid = bool(empty_reject_reason and "got 0" in empty_reject_reason and all(item["empty_control_pixel_count"] == 0 and item["empty_control_component_count"] == 0 for item in cameras.values()))
        evaluation = None
        if estimate is not None:
            # Truth is consulted only here, after fitting has completed.
            truth = np.asarray(prior["cylinder_center_world_m_evaluation_only"])
            delta = np.asarray(estimate["fit"]["center_world_m"]) - truth
            evaluation = {"truth_from_predecessor_m": truth.tolist(), "delta_world_m": delta.tolist(), "xy_error_m": float(np.linalg.norm(delta[:2])), "xyz_error_m": float(np.linalg.norm(delta)), "z_prior_minus_settled_truth_m": float(delta[2]), "known_radius_m_evaluation_only": task["cylinder"]["radius_m"], "fitted_radius_minus_nominal_m": estimate["fit"]["fitted_radius_m"] - task["cylinder"]["radius_m"], "accuracy_acceptance": "not_adopted"}
        passed = bool(prerequisite_valid and estimate is not None and repeat_identical and negative_valid)
        observations = {"scene_version": observation["scene_version"], "reference_geometry_matches": geometry_matches, "reference_prerequisite_valid": reference_valid, "cameras": cameras, "estimate": estimate, "repeat_computation_identical": repeat_identical, "empty_control_rejected": negative_valid, "empty_control_reject_reason": empty_reject_reason, "failure": failure, "evaluation_only": evaluation, "vision_driven_execution": "not_evaluated", "wrist_rgb": "not_evaluated"}
        result = {"schema_version": "first-robots/research-result/v1", "run_id": rid, "status": "passed_pending_human_review" if passed else "blocked_pending_human_review", "observations": observations, "limits": experiment["non_claims"], "review": {"status": "pending_human_review", "adopted": False}}
        record = {"schema_version": "first-robots/experiment-record/v1", "run_id": rid, "kind": "formal_contact_scene_cylinder_center", "result": {"path": result_path.relative_to(ROOT).as_posix(), "sha256": sha256_bytes(strict_json_bytes(result))}, "review": {"status": "pending_human_review", "adopted": False}}
        write_json_pair(first_path=record_path, first_content=record, second_path=result_path, second_content=result)
        for path in sorted(output.iterdir()):
            recorder.add_artifact(path)
        recorder.add_artifact(record_path)
        recorder.add_artifact(result_path)
        recorder.add_metric("known_cylinder_center_baseline_valid", passed, "boolean")
        recorder.complete(passed=passed, criteria="Exact frozen replay and reference geometry/calibration, two unambiguous sources, full-rank known-cylinder fit, deterministic repeated computation and empty-scene rejection.", note="Errors evaluated only; no grasp accuracy threshold, vision-driven action, physical sensing or capability adoption. Null seed deterministic exception is in the plan.")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
