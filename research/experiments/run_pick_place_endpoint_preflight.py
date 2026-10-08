"""Verify the public preflight/controller on frozen observations, without new task inputs."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import sys
from dataclasses import fields
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import mujoco
import numpy as np
from experiment_management.run import RunRecorder, sha256_bytes, strict_json_bytes, write_json_pair
from first_robots.depth import CameraCalibration, DepthFrame
from first_robots.grasping import solve_side_pose
from first_robots.visual_grasping import simulate_instruction_pick_place


def input_file(path: Path) -> dict:
    return {"kind": "frozen_input", "path": path.relative_to(ROOT).as_posix(), "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    experiment_path = ROOT / parser.parse_args().config
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    paths = [ROOT / experiment[key] for key in ("runtime_configuration", "binding_configuration", "grounding_configuration", "predecessor", "query_predecessor")]
    task, binding, context, predecessor, query_predecessor = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    stored = {item["condition"]["id"]: item for item in predecessor["observations"]["conditions"]}
    queries = {item["condition_id"]: item["query"] for item in query_predecessor["observations"]["conditions"]}
    if not stored["X300"]["passed"] or stored["X290"]["task"]["reason"] != "phase_ik_failed:descend" or not all(stored["X290"]["checks"][key] for key in ("snapshot_matches_execution", "perception_unchanged_between_estimate_and_execution", "source_targets_equal_estimate_plus_offsets", "reference_geometry_matches")):
        raise RuntimeError("Frozen observation/control prerequisites have not passed")
    if query_predecessor["status"] != "passed_pending_human_review" or query_predecessor["observations"]["skipped_condition_ids"] or queries["X300"]["status"] != "endpoint_reachable" or queries["X290"]["status"] != "endpoint_unreachable":
        raise RuntimeError("Frozen geometric-query prerequisite has not passed")
    ids = experiment["condition_ids"]
    if ids != ["X300", "X290"]:
        raise ValueError("Require the two frozen conditions in nominal-first order")
    rid = experiment["experiment_id"]
    output = ROOT / "research/artifacts" / rid
    result_path, record_path = ROOT / "research/reports" / f"{rid}.result.json", ROOT / "research/experiments" / f"{rid}.execution.record.json"
    if any(path.exists() for path in (output, result_path, record_path, ROOT / "research/runs" / f"{rid}.json")):
        raise FileExistsError("Refusing to overwrite preflight evidence")
    model_path = ROOT / task["model"]
    snapshots = {name: ROOT / experiment["snapshot_root"] / name / "depth-snapshot.npz" for name in ids}
    calibrations = {name: ROOT / experiment["calibration_root"] / f"{name}-calibration.json" for name in binding["required_depth_cameras"]}
    baseline_path = ROOT / experiment["snapshot_root"] / "X300/trajectory.npz"
    inputs = [input_file(path) for path in (experiment_path, *paths, ROOT / experiment["plan"], Path(__file__), ROOT / "requirements-simulation.txt", baseline_path, *snapshots.values(), *calibrations.values())]
    inputs.extend(input_file(path) for directory in (ROOT / "src/first_robots", ROOT / "tests", model_path.parent) for path in sorted(directory.rglob("*")) if path.is_file() and path.suffix != ".pyc")
    with np.load(baseline_path, allow_pickle=False) as archive:
        baseline = {name: archive[name].copy() for name in archive.files}
    with RunRecorder(run_id=rid, objective="Verify early fixed-horizontal endpoint rejection without movement and unchanged nominal contact execution.", script=Path(__file__), repo_root=ROOT, output_root=ROOT / "research/runs", parameters={"experiment": experiment, "task": task, "binding": binding, "grounding": context}, random_seed=None, inputs=inputs, baseline={"kind": "frozen_x_variation_and_endpoint_query", "reference": predecessor["run_id"], "query_reference": query_predecessor["run_id"]}, level="formal") as recorder:
        recorder.manifest["runtime"]["packages"] = {name: importlib.metadata.version(name) for name in ("mujoco", "numpy", "experiment-management")}
        output.mkdir(parents=True)
        outcomes, first_failed = [], None
        for name in ids:
            prior = stored[name]
            candidate_task = copy.deepcopy(task)
            candidate_task["cylinder"]["initial_center_world_m"][0] = prior["condition"]["x_m"]
            pairs = []
            with np.load(snapshots[name], allow_pickle=False) as archive:
                for camera in binding["required_depth_cameras"]:
                    saved = json.loads(calibrations[camera].read_text(encoding="utf-8"))
                    values = {field.name: saved[field.name] for field in fields(CameraCalibration)}
                    for key in ("position_world_m", "world_from_optical"):
                        values[key] = np.asarray(values[key])
                    calibration = CameraCalibration(**values)
                    calibration.validate()
                    reference = DepthFrame(camera, binding["scene_version"], "mujoco_depth_render", archive[f"{camera}_reference"].copy())
                    current = DepthFrame(camera, binding["scene_version"], "mujoco_depth_render", archive[f"{camera}_current"].copy())
                    pairs.append((reference, current, calibration))
            with patch("mujoco.mj_step", wraps=mujoco.mj_step) as step, patch("first_robots.grasping.solve_side_pose", wraps=solve_side_pose) as iterative:
                report, trace = simulate_instruction_pick_place(experiment["instruction"], context, model_path, candidate_task, pairs, binding)
                counts = {"mj_step": step.call_count, "iterative_ik": iterative.call_count}
            preflight = report["preflight"]
            descend = next(item["query"] for item in preflight["queries"] if item["phase"] == "descend")
            checks = {
                "controller_function_invoked": report["controller_invoked"],
                "perception_exact": report["perception"] == prior["task"]["perception"],
                "binding_exact": report["target_binding"] == prior["task"]["target_binding"],
                "instruction_intent_exact": report["instruction"]["intent"] == prior["task"]["instruction"]["intent"],
                "descend_query_exact": descend == queries[name],
            }
            if name == "X300":
                checks.update({
                    "all_six_endpoints_ready": preflight["status"] == "ready" and [item["phase"] for item in preflight["queries"]] == ["pregrasp", "descend", "lift", "transfer", "lower", "retreat"] and all(item["query"]["status"] == "endpoint_reachable" for item in preflight["queries"]) and not preflight["not_checked_phases"],
                    "physical_task_completed": report["completed"] and report["motion_started"] and counts["mj_step"] > 0 and counts["iterative_ik"] > 0,
                    "all_ten_trace_arrays_exact": len(trace) == 10 and set(trace) == set(baseline) and all(np.array_equal(value, baseline[key]) for key, value in trace.items()),
                })
                np.savez_compressed(output / "X300-trajectory.npz", **trace)
            else:
                checks.update({
                    "blocked_at_descend": preflight["status"] == "blocked" and preflight["blocking_phase"] == "descend" and report["reason"] == "endpoint_preflight_blocked:descend",
                    "skips_explicit": [item["phase"] for item in preflight["queries"]] == ["pregrasp", "descend"] and preflight["not_checked_phases"] == ["lift", "transfer", "lower", "retreat"],
                    "no_physics_or_numerical_ik": counts == {"mj_step": 0, "iterative_ik": 0},
                    "not_manipulation_success": not report["completed"] and not report["motion_started"],
                    "no_execution_records": not trace and not report["phase_checkpoints"] and not report["side_pose_solutions"],
                })
            outcome = {"condition_id": name, "checks": checks, "call_counts": counts, "task": report, "passed": all(checks.values())}
            outcomes.append(outcome)
            if not outcome["passed"]:
                first_failed = name
                break
        skipped = ids[len(outcomes):]
        passed = bool(not first_failed and not skipped and all(item["passed"] for item in outcomes))
        summary = {"conditions": outcomes, "first_failed_condition": first_failed, "skipped_condition_ids": skipped, "scope": "Two frozen virtual inputs; expected X290 rejection verifies a gate, not successful manipulation. No path certificate, alternate grasp, real hardware or capability adoption."}
        result = {"schema_version": "first-robots/research-result/v1", "run_id": rid, "status": "passed_pending_human_review" if passed else "blocked_pending_human_review", "observations": summary, "review": {"status": "pending_human_review", "adopted": False}}
        record = {"schema_version": "first-robots/experiment-record/v1", "run_id": rid, "kind": "formal_pick_place_endpoint_preflight", "result": {"path": result_path.relative_to(ROOT).as_posix(), "sha256": sha256_bytes(strict_json_bytes(result))}, "review": {"status": "pending_human_review", "adopted": False}}
        write_json_pair(first_path=record_path, first_content=record, second_path=result_path, second_content=result)
        for path in sorted(output.iterdir()):
            recorder.add_artifact(path)
        recorder.add_artifact(record_path)
        recorder.add_artifact(result_path)
        recorder.add_metric("early_endpoint_gate_verified", passed, "boolean")
        recorder.complete(passed=passed, criteria="Unchanged nominal trace/contact task and exact upstream/query outputs; X290 blocked before any mj_step or iterative IK, with explicit unchecked phases and no false task success. No skipped condition.", note="Conservative exact-horizontal prerequisite only; original IK/path/contact checks remain required. Human review pending; null seed exception predeclared.")
    print(json.dumps({"run_id": rid, "status": result["status"], "conditions": [{"id": item["condition_id"], "passed": item["passed"], "reason": item["task"]["reason"], "call_counts": item["call_counts"]} for item in outcomes], "skipped": skipped}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
