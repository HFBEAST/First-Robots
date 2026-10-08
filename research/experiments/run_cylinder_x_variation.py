"""One-variable research orchestration; perception/control use the public product APIs."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import mujoco
import numpy as np
from PIL import Image
from experiment_management.run import RunRecorder, sha256_bytes, strict_json_bytes, write_json_pair
from first_robots.depth import MujocoDepthFrameSource, add_fixed_cameras, calibration_from_model
from first_robots.grasping import build_cylinder_scene, cylinder_contacts, render_pick_place_replay
from first_robots.perception import depth_foreground, estimate_upright_cylinder
from first_robots.visual_grasping import configuration_from_estimated_center, simulate_instruction_pick_place


def input_file(path: Path) -> dict:
    return {"kind": "frozen_input", "path": path.relative_to(ROOT).as_posix(), "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    experiment_path = ROOT / parser.parse_args().config
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    paths = [ROOT / experiment[key] for key in ("runtime_configuration", "observation_configuration", "binding_configuration", "grounding_configuration", "predecessor")]
    task, observation, binding, context, predecessor = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    prior = predecessor["observations"]
    if predecessor["status"] != "passed_pending_human_review" or prior["passed_cases"] != prior["planned_cases"] or prior["first_failed_case"] or prior["skipped_case_ids"]:
        raise RuntimeError("Bounded-language/contact prerequisite has not passed")
    conditions = experiment["conditions"]
    if not 1 <= len(conditions) <= 3 or len({item["id"] for item in conditions}) != len(conditions) or conditions[0]["x_m"] != task["cylinder"]["initial_center_world_m"][0]:
        raise ValueError("Require a bounded unique sequence starting at nominal X")
    rid = experiment["experiment_id"]
    output = ROOT / "research/artifacts" / rid
    result_path, record_path = ROOT / "research/reports" / f"{rid}.result.json", ROOT / "research/experiments" / f"{rid}.execution.record.json"
    if any(path.exists() for path in (output, result_path, record_path, ROOT / "research/runs" / f"{rid}.json")):
        raise FileExistsError("Refusing to overwrite position-variation evidence")
    model_path, baseline_path = ROOT / task["model"], ROOT / experiment["baseline_trajectory"]
    current_root, reference_root = ROOT / experiment["current_artifacts"], ROOT / experiment["reference_artifacts"]
    inputs = [input_file(path) for path in [experiment_path, *paths, baseline_path, ROOT / experiment["plan"], Path(__file__), ROOT / "requirements-simulation.txt"]]
    inputs.extend(input_file(path) for directory in (ROOT / "src/first_robots", ROOT / "tests", model_path.parent) for path in sorted(directory.rglob("*")) if path.is_file() and path.suffix != ".pyc")
    inputs.extend(input_file(current_root / f"{name}-{suffix}") for name in binding["required_depth_cameras"] for suffix in ("depth.npy", "calibration.json"))
    inputs.extend(input_file(reference_root / f"{name}-reference-depth.npy") for name in binding["required_depth_cameras"])
    with np.load(baseline_path, allow_pickle=False) as archive:
        baseline = {name: archive[name].copy() for name in archive.files}
    with RunRecorder(run_id=rid, objective="Test fresh dual-depth binding/contact at three cylinder X test points with one fixed instruction and unchanged skill.", script=Path(__file__), repo_root=ROOT, output_root=ROOT / "research/runs", parameters={"experiment": experiment, "task": task, "observation": observation, "binding": binding, "grounding": context}, random_seed=None, inputs=inputs, baseline={"kind": "bounded_language_contact", "reference": predecessor["run_id"]}, level="formal") as recorder:
        recorder.manifest["runtime"]["packages"] = {name: importlib.metadata.version(name) for name in ("mujoco", "numpy", "Pillow", "experiment-management")}
        output.mkdir(parents=True)
        outcomes, nominal_pairs, nominal_center, first_failed = [], None, None, None
        for condition in conditions:
            case_root = output / condition["id"]
            case_root.mkdir()
            outcome = {"condition": condition, "checks": {}, "task": None, "failure": None}
            checks = outcome["checks"]
            candidate_task = copy.deepcopy(task)
            candidate_task["cylinder"]["initial_center_world_m"][0] = condition["x_m"]
            restored = copy.deepcopy(candidate_task)
            restored["cylinder"]["initial_center_world_m"][0] = task["cylinder"]["initial_center_world_m"][0]
            checks["only_initial_x_changed"] = restored == task
            try:
                spec = mujoco.MjSpec.from_file(str(model_path))
                add_fixed_cameras(spec, observation)
                empty_model = spec.compile()
                empty_data = mujoco.MjData(empty_model)
                model, data = build_cylinder_scene(model_path, candidate_task, scene_spec=spec)
                checks["initialized_at_declared_center"] = bool(np.array_equal(data.xpos[model.body("task_cylinder").id], candidate_task["cylinder"]["initial_center_world_m"]))
                snapshot_index = int(np.ceil(task["fixture_settle_s"] / model.opt.timestep))
                for _ in range(snapshot_index):
                    mujoco.mj_step(model, data)
                empty_data.qpos[:] = data.qpos[:empty_model.nq]
                empty_data.qvel[:] = data.qvel[:empty_model.nv]
                mujoco.mj_forward(empty_model, empty_data)
                mujoco.mj_forward(model, data)
                contacts = cylinder_contacts(model, data)
                outcome["fixture_contacts"] = contacts
                checks["fixture_valid"] = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all() and not any(warning.number for warning in data.warning) and contacts["floor_support_force_n"] > 0 and not contacts["forbidden_penetrations"])
                geometry_matches = []
                for index in range(empty_model.ngeom):
                    name = mujoco.mj_id2name(empty_model, mujoco.mjtObj.mjOBJ_GEOM, index)
                    other = model.geom(name).id if name else index
                    geometry_matches.append(bool(np.array_equal(empty_data.geom_xpos[index], data.geom_xpos[other]) and np.array_equal(empty_data.geom_xmat[index], data.geom_xmat[other]) and np.array_equal(empty_model.geom_size[index], model.geom_size[other]) and empty_model.geom_type[index] == model.geom_type[other]))
                checks["reference_geometry_matches"] = bool(model.ngeom == empty_model.ngeom + 1 and all(geometry_matches))
                outcome["retained_geometry_count"] = len(geometry_matches)
                current_source = MujocoDepthFrameSource(model, data, observation)
                empty_source = MujocoDepthFrameSource(empty_model, empty_data, observation)
                pairs, empty_pairs, raw, cameras = [], [], {"qpos": data.qpos.copy(), "qvel": data.qvel.copy()}, {}
                for name in binding["required_depth_cameras"]:
                    reference, current = empty_source.capture(name), current_source.capture(name)
                    calibration = calibration_from_model(model, data, name, observation)
                    saved_calibration = json.loads((current_root / f"{name}-calibration.json").read_text(encoding="utf-8"))
                    empty_calibration = asdict(calibration_from_model(empty_model, empty_data, name, observation))
                    checks[f"{name}_calibration_fixed"] = all(np.array_equal(value, saved_calibration[key]) and np.array_equal(value, empty_calibration[key]) for key, value in asdict(calibration).items())
                    mask, components = depth_foreground(reference, current, calibration)
                    empty_mask, empty_components = depth_foreground(reference, reference, calibration)
                    checks[f"{name}_single_component"] = len(components) == 1
                    checks[f"{name}_empty_control"] = bool(not empty_mask.any() and not empty_components)
                    cameras[name] = {"components": components, "foreground_pixels": int(mask.sum())}
                    raw[f"{name}_current"] = current.depth_m
                    raw[f"{name}_reference"] = reference.depth_m
                    pairs.append((reference, current, calibration))
                    empty_pairs.append((reference, reference, calibration))
                    if nominal_pairs is None:
                        checks[f"{name}_nominal_current_exact"] = bool(np.array_equal(current.depth_m, np.load(current_root / f"{name}-depth.npy", allow_pickle=False)))
                        checks[f"{name}_nominal_reference_exact"] = bool(np.array_equal(reference.depth_m, np.load(reference_root / f"{name}-reference-depth.npy", allow_pickle=False)))
                    else:
                        nominal = next(item for item in nominal_pairs if item[1].frame_id == name)
                        checks[f"{name}_current_responds_to_x"] = not np.array_equal(current.depth_m, nominal[1].depth_m)
                np.savez_compressed(case_root / "depth-snapshot.npz", **raw)
                outcome["cameras"] = cameras
                try:
                    estimate_upright_cylinder(empty_pairs, task["cylinder"]["half_height_m"], binding["support_plane_z_m"])
                    checks["empty_estimate_rejected"] = False
                except ValueError as error:
                    checks["empty_estimate_rejected"] = "got 0" in str(error)
                if not all(checks.values()):
                    raise RuntimeError("Observation prerequisite failed")
                estimate = estimate_upright_cylinder(pairs, task["cylinder"]["half_height_m"], binding["support_plane_z_m"])
                center = np.asarray(estimate["fit"]["center_world_m"])
                outcome["estimate"] = estimate
                truth = data.xpos[model.body("task_cylinder").id].copy()
                delta = center - truth
                outcome["evaluation_only"] = {"settled_truth_world_m": truth.tolist(), "estimate_minus_truth_m": delta.tolist(), "xy_error_m": float(np.linalg.norm(delta[:2])), "accuracy_acceptance": "not_adopted"}
                checks["estimate_responds_to_x"] = estimate == prior["canonical_task"]["perception"] if nominal_center is None else bool((center[0] - nominal_center[0]) * (condition["x_m"] - conditions[0]["x_m"]) > 0)
                effective = configuration_from_estimated_center(candidate_task, center.tolist(), binding["source_site_offsets_m"])
                checks["only_source_targets_adapted"] = all(effective[key] == candidate_task[key] for key in task if key not in binding["source_site_offsets_m"])
                if not all(checks.values()):
                    raise RuntimeError("Pre-dispatch estimate or binding invariant failed")
                report, trace = simulate_instruction_pick_place(experiment["instruction"], context, model_path, candidate_task, pairs, binding)
                outcome["task"] = report
                np.savez_compressed(case_root / "trajectory.npz", **trace)
                checks["snapshot_matches_execution"] = bool(len(trace["qpos"]) > snapshot_index and np.array_equal(trace["qpos"][snapshot_index], raw["qpos"]) and np.array_equal(trace["qvel"][snapshot_index], raw["qvel"]))
                checks["intent_unchanged"] = report["instruction"]["intent"] == prior["canonical_task"]["instruction"]["intent"]
                checks["perception_unchanged_between_estimate_and_execution"] = report["perception"] == estimate
                checks["source_targets_equal_estimate_plus_offsets"] = all(report["target_binding"]["source_sites_world_m"][key] == effective[key] == (center + offset).tolist() for key, offset in binding["source_site_offsets_m"].items())
                checks["physical_task_completed"] = report["controller_invoked"] and report["completed"]
                if nominal_pairs is None:
                    checks["nominal_binding_exact"] = report["target_binding"] == prior["canonical_task"]["target_binding"]
                    checks["nominal_all_trace_arrays_exact"] = bool(set(trace) == set(baseline) and all(np.array_equal(value, baseline[key]) for key, value in trace.items()))
                    nominal_pairs, nominal_center = pairs, center
                else:
                    checks["actual_robot_motion_not_nominal_replay"] = bool(not np.array_equal(trace["qpos"][:, :6], baseline["qpos"][:, :6]) and not np.array_equal(trace["ctrl"], baseline["ctrl"]))
                    frames = [Image.fromarray(frame) for frame in render_pick_place_replay(model_path, effective, trace, frame_stride=100)]
                    frames[0].save(case_root / "motion.gif", save_all=True, append_images=frames[1:], duration=100, loop=0)
                    indices = list(range(0, len(trace["qpos"]), 100))
                    lift_frame = next((index for index, step in enumerate(indices) if trace["phase"][step] == "transfer"), None)
                    frames[lift_frame if lift_frame is not None else -1].save(case_root / ("lift.png" if lift_frame is not None else "stopped.png"))
                if not all(checks.values()):
                    raise RuntimeError("Execution invariant failed: " + report["reason"])
            except (ValueError, RuntimeError) as error:
                outcome["failure"] = str(error)
            outcome["passed"] = bool(outcome["failure"] is None and all(checks.values()))
            outcomes.append(outcome)
            if not outcome["passed"]:
                first_failed = condition["id"]
                break
        skipped = [item["id"] for item in conditions[len(outcomes):]]
        passed = bool(not first_failed and not skipped and all(item["passed"] for item in outcomes))
        summary = {"conditions": outcomes, "first_failed_condition": first_failed, "skipped_condition_ids": skipped, "instruction": experiment["instruction"], "variable": "cylinder_initial_x_only", "scope": "Three noiseless X test points, frozen snapshot feed-forward, predefined skill; no interval/generalization/agent/real-hardware claim"}
        result = {"schema_version": "first-robots/research-result/v1", "run_id": rid, "status": "passed_pending_human_review" if passed else "blocked_pending_human_review", "observations": summary, "review": {"status": "pending_human_review", "adopted": False}}
        record = {"schema_version": "first-robots/experiment-record/v1", "run_id": rid, "kind": "formal_cylinder_x_variation", "result": {"path": result_path.relative_to(ROOT).as_posix(), "sha256": sha256_bytes(strict_json_bytes(result))}, "review": {"status": "pending_human_review", "adopted": False}}
        write_json_pair(first_path=record_path, first_content=record, second_path=result_path, second_content=result)
        for path in sorted(output.rglob("*")):
            if path.is_file():
                recorder.add_artifact(path)
        recorder.add_artifact(record_path)
        recorder.add_artifact(result_path)
        recorder.add_metric("local_x_variation_cases_passed", passed, "boolean")
        recorder.complete(passed=passed, criteria="Fresh nominal exact repeat, controlled X-only input, fixed references/calibration/intent, responsive estimates and actual control, snapshot/binding invariants and unchanged physical postconditions; no skipped cases.", note="Three discrete points only, no accuracy/workspace/capability adoption. Deterministic null seed exception in precommitted plan.")
    print(json.dumps({"run_id": rid, "status": result["status"], "conditions": [{"id": item["condition"]["id"], "passed": item["passed"], "failure": item["failure"]} for item in outcomes], "skipped": skipped}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
