"""Evaluate the public endpoint query against two frozen targets; never execute motion."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import mujoco
import numpy as np
from experiment_management.run import RunRecorder, sha256_bytes, strict_json_bytes, write_json_pair
from first_robots.grasping import build_cylinder_scene, robot_limits, solve_side_pose
from first_robots.reachability import analyze_horizontal_side_pose


def input_file(path: Path) -> dict:
    return {"kind": "frozen_input", "path": path.relative_to(ROOT).as_posix(), "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    experiment_path = ROOT / parser.parse_args().config
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    task_path, predecessor_path = (ROOT / experiment[key] for key in ("runtime_configuration", "predecessor"))
    task, predecessor = (json.loads(path.read_text(encoding="utf-8")) for path in (task_path, predecessor_path))
    stored = {item["condition"]["id"]: item for item in predecessor["observations"]["conditions"]}
    if not stored["X300"]["passed"] or stored["X290"]["task"]["reason"] != "phase_ik_failed:descend" or not all(stored["X290"]["checks"][key] for key in ("snapshot_matches_execution", "perception_unchanged_between_estimate_and_execution", "source_targets_equal_estimate_plus_offsets", "reference_geometry_matches")):
        raise RuntimeError("Frozen target/physics prerequisites have not passed")
    ids = experiment["condition_ids"]
    if ids != ["X300", "X290"] or not 1 <= experiment["repeat_queries"] <= 10 or not 1 <= experiment["timing_warmup_calls"] <= 10 or not 1 <= experiment["timing_repetitions"] <= 200:
        raise ValueError("Require nominal-first frozen targets and bounded repetitions")
    rid = experiment["experiment_id"]
    output = ROOT / "research/artifacts" / rid
    result_path, record_path = ROOT / "research/reports" / f"{rid}.result.json", ROOT / "research/experiments" / f"{rid}.execution.record.json"
    if any(path.exists() for path in (output, result_path, record_path, ROOT / "research/runs" / f"{rid}.json")):
        raise FileExistsError("Refusing to overwrite endpoint evidence")
    model_path = ROOT / task["model"]
    trajectory_paths = {name: ROOT / experiment["trajectory_root"] / name / "trajectory.npz" for name in ids}
    inputs = [input_file(path) for path in (experiment_path, task_path, predecessor_path, ROOT / experiment["plan"], Path(__file__), ROOT / "requirements-simulation.txt", *trajectory_paths.values())]
    inputs.extend(input_file(path) for directory in (ROOT / "src/first_robots", ROOT / "tests", model_path.parent) for path in sorted(directory.rglob("*")) if path.is_file() and path.suffix != ".pyc")
    model, _ = build_cylinder_scene(model_path, task)
    with RunRecorder(run_id=rid, objective="Verify bounded geometric horizontal endpoint queries and isolate the X290 failure without motion or changing grasp requirements.", script=Path(__file__), repo_root=ROOT, output_root=ROOT / "research/runs", parameters={"experiment": experiment, "task": task}, random_seed=None, inputs=inputs, baseline={"kind": "frozen_x_variation_failure", "reference": predecessor["run_id"]}, level="formal") as recorder:
        recorder.manifest["runtime"]["packages"] = {name: importlib.metadata.version(name) for name in ("mujoco", "numpy", "experiment-management")}
        output.mkdir(parents=True)
        outcomes, first_failed, raw_timings = [], None, {}
        for name in ids:
            prior = stored[name]
            target = prior["task"]["target_binding"]["source_sites_world_m"]["grasp_site_world_m"]
            with np.load(trajectory_paths[name], allow_pickle=False) as trace:
                seed = trace["qpos"][np.flatnonzero(trace["phase"] == "pregrasp")[-1], :6].tolist()
            seed[5] = 1
            query = analyze_horizontal_side_pose(model, target, task["side_pose_ik"], 1)
            numerical = solve_side_pose(model, target, seed, task["side_pose_ik"])
            checks = {"model_supported": query["geometry_supported"], "classification_resolved": query["status"] != "unresolved", "old_numerical_solution_exact": numerical == prior["task"]["side_pose_solutions"]["descend"], "repeat_queries_exact": all(analyze_horizontal_side_pose(model, target, task["side_pose_ik"], 1) == query for _ in range(experiment["repeat_queries"]))}
            witness_checks = []
            for candidate in query["candidates"]:
                data = mujoco.MjData(model)
                qpos = np.asarray(candidate["qpos_rad"])
                data.qpos[:6] = qpos
                mujoco.mj_forward(model, data)
                site = model.site("gripperframe").id
                approach = data.site_xmat[site].reshape(3, 3)[:, 0]
                error = np.r_[data.site_xpos[site] - target, task["side_pose_ik"]["orientation_weight_m"] * approach[2]]
                limits = robot_limits(model)
                witness_checks.append(bool(np.all(qpos >= limits[:, 0]) and np.all(qpos <= limits[:, 1]) and np.linalg.norm(error) <= task["side_pose_ik"]["numerical_tolerance"]))
            checks["classification_evidence_valid"] = bool(query["candidates"] and all(witness_checks)) if query["status"] == "endpoint_reachable" else bool(query["status"] == "endpoint_unreachable" and not query["candidates"] and query["branches"] and all(branch["outcome"] in ("outside_two_link_annulus", "joint_limit_excluded") and (branch["outcome"] != "joint_limit_excluded" or branch["fk_verified"] and branch["excluded_joints"]) for branch in query["branches"]))
            if name == "X300":
                checks["nominal_reachable_witness"] = query["status"] == "endpoint_reachable" and all(witness_checks)
            outcome = {"condition_id": name, "target_world_m": target, "numerical_seed_rad": seed, "checks": checks, "query": query, "numerical": numerical, "witness_fk_checks": witness_checks, "timing": None, "passed": all(checks.values())}
            if outcome["passed"]:
                for _ in range(experiment["timing_warmup_calls"]):
                    analyze_horizontal_side_pose(model, target, task["side_pose_ik"], 1)
                    solve_side_pose(model, target, seed, task["side_pose_ik"])
                samples = {key: [] for key in ("geometric", "iterative")}
                for index in range(experiment["timing_repetitions"]):
                    for method in (("geometric", "iterative") if index % 2 == 0 else ("iterative", "geometric")):
                        started = time.perf_counter_ns()
                        if method == "geometric":
                            measured = analyze_horizontal_side_pose(model, target, task["side_pose_ik"], 1)
                        else:
                            measured = solve_side_pose(model, target, seed, task["side_pose_ik"])
                        elapsed = time.perf_counter_ns() - started
                        samples[method].append(elapsed)
                        if measured != (query if method == "geometric" else numerical):
                            outcome["passed"] = False
                            outcome["checks"]["timed_outputs_exact"] = False
                            break
                    if not outcome["passed"]:
                        break
                outcome["checks"]["timed_outputs_exact"] = outcome["passed"]
                outcome["timing"] = {key: {"samples": len(values), "median_ms": float(np.median(values) / 1e6), "p95_ms": float(np.percentile(values, 95) / 1e6), "max_ms": float(np.max(values) / 1e6)} for key, values in samples.items() if values}
                raw_timings.update({f"{name}_{key}_ns": np.asarray(values, dtype=np.int64) for key, values in samples.items()})
            outcomes.append(outcome)
            if not outcome["passed"]:
                first_failed = name
                break
        skipped = ids[len(outcomes):]
        passed = bool(not first_failed and not skipped and all(item["passed"] for item in outcomes))
        np.savez_compressed(output / "timing-samples.npz", **raw_timings)
        summary = {"conditions": outcomes, "first_failed_condition": first_failed, "skipped_condition_ids": skipped, "motion_executed": False, "performance_acceptance": "not_adopted; local elapsed observations, not a deadline guarantee", "scope": "Supported-model exact horizontal endpoint geometry only; no collision/path/grasp success or real hardware adoption"}
        result = {"schema_version": "first-robots/research-result/v1", "run_id": rid, "status": "passed_pending_human_review" if passed else "blocked_pending_human_review", "observations": summary, "review": {"status": "pending_human_review", "adopted": False}}
        record = {"schema_version": "first-robots/experiment-record/v1", "run_id": rid, "kind": "formal_horizontal_side_reachability", "result": {"path": result_path.relative_to(ROOT).as_posix(), "sha256": sha256_bytes(strict_json_bytes(result))}, "review": {"status": "pending_human_review", "adopted": False}}
        write_json_pair(first_path=record_path, first_content=record, second_path=result_path, second_content=result)
        for path in sorted(output.iterdir()):
            recorder.add_artifact(path)
        recorder.add_artifact(record_path)
        recorder.add_artifact(result_path)
        recorder.add_metric("horizontal_endpoint_query_verified", passed, "boolean")
        recorder.complete(passed=passed, criteria="Nominal FK/limit witness, resolved failed-target branch evidence, exact old numerical outputs and repeated/timed outputs, no skipped target or motion.", note="Endpoint query remains separate from control. Timings descriptive; no real-time, workspace interval, contact or capability adoption. Null seed exception in plan.")
    print(json.dumps({"run_id": rid, "status": result["status"], "conditions": [{"id": item["condition_id"], "status": item["query"]["status"], "passed": item["passed"], "timing": item["timing"]} for item in outcomes], "skipped": skipped}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
