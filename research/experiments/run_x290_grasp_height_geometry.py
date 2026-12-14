"""Check frozen nominal and blocked endpoints, then vary only X290 grasp site Z."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import mujoco
import numpy as np
from first_robots.grasping import PICK_PLACE_PHASES, build_cylinder_scene, solve_side_pose
from first_robots.reachability import preflight_pick_place_endpoints
from first_robots.visual_grasping import configuration_from_estimated_center
from research.protocols.pick_place_evidence import finish_run, read_json, start_run, verified_result


def evaluate(name: str, height: int, prior: dict, task: dict, binding: dict) -> dict:
    source = prior["target_binding"]
    candidate = configuration_from_estimated_center(task, source["source_center_world_m"], binding["source_site_offsets_m"])
    candidate["cylinder"]["initial_center_world_m"][0] = {"X300": .300, "X290": .290}[name]
    checks = {"original_sites": all(candidate[key] == value for key, value in source["source_sites_world_m"].items())}
    candidate["grasp_site_world_m"][2] = height / 1000
    frozen = copy.deepcopy(candidate)
    model, data = build_cylinder_scene(ROOT / task["model"], candidate)
    before = [v.copy() for v in (data.qpos, data.qvel, data.ctrl)]
    with patch("mujoco.mj_step", wraps=mujoco.mj_step) as step, patch("first_robots.grasping.solve_side_pose", wraps=solve_side_pose) as ik:
        preflight = preflight_pick_place_endpoints(model, candidate)
        repeat = preflight_pick_place_endpoints(model, candidate)
    queries = preflight["queries"]
    phases = [(phase, key, closed) for phase, key, closed in PICK_PLACE_PHASES if key]
    ready = preflight["status"] == "ready"
    count = 6 if ready else 2
    checks.update({
        "repeat_exact": preflight == repeat,
        "no_motion_or_ik": step.call_count == ik.call_count == 0,
        "unchanged": candidate == frozen and data.time == 0 and all(np.array_equal(a, b) for a, b in zip(before, (data.qpos, data.qvel, data.ctrl))),
        "resolved": (ready or (preflight["status"] == "blocked" and preflight["blocking_phase"] == "descend"))
                    and len(queries) == count and preflight["not_checked_phases"] == [item[0] for item in phases[count:]],
        "targets_and_witnesses": all(
            entry["phase"] == phase and entry["query"]["target_world_m"] == frozen[key]
            and entry["query"].get("geometry", {}).get("jaw_command_rad") == (task["closed_gripper_command_rad"] if closed else task["initial_qpos_rad"][5])
            and (entry["query"]["status"] == "endpoint_unreachable" and not entry["query"]["candidates"]
                 if not ready and phase == "descend" else
                 entry["query"]["status"] == "endpoint_reachable" and bool(entry["query"]["candidates"])
                 and all(b["fk_verified"] and not b["excluded_joints"] for b in entry["query"]["candidates"]))
            for entry, (phase, key, closed) in zip(queries, phases)),
    })
    if height == 70:
        checks["exact_predecessor"] = preflight == prior["preflight"] and ready == (name == "X300")
    descend = next((q["query"] for q in queries if q["phase"] == "descend"), {})
    branch = next((b for b in descend.get("branches", []) if b["pitch_sum_rad"] == 0 and b["radial_sign"] == 1 and b.get("elbow_sign") == -1), None)
    checks["forward_branch_fk"] = bool(branch and branch["fk_verified"])
    wrist = branch["qpos_rad"][3] if branch else None
    margin = wrist - descend["geometry"]["joint_actuator_limits_rad"][3][0] if branch else None
    return {"condition_id": f"{name}-Z{height}", "height_mm": height, "checks": checks, "passed": all(checks.values()),
            "status": preflight["status"], "wrist_rad": wrist, "margin_rad": margin,
            "mj_step_calls": step.call_count, "iterative_ik_calls": ik.call_count,
            "descend": descend, "checked_phases": [q["phase"] for q in queries], "not_checked_phases": preflight["not_checked_phases"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    config = ROOT / parser.parse_args().config
    experiment = read_json(config)
    inputs = [ROOT / experiment[key] for key in ("runtime_configuration", "binding_configuration")]
    task, binding = map(read_json, inputs)
    baseline, prior = verified_result(experiment["predecessor"], inputs)
    params = baseline["execution"]["parameters"]
    if (task != params["task"] or binding != params["binding"] or prior["skipped_condition_ids"]
            or [c["condition_id"] for c in prior["conditions"] if c["passed"]] != ["X300", "X290"]
            or experiment["x290_height_mm"] != [75, 80, 85, 90]):
        raise ValueError("Preflight controls or declared height sequence changed")
    stored = {c["condition_id"]: c["task"] for c in prior["conditions"]}
    cases = [("X300", 70), ("X290", 70)] + [("X290", z) for z in experiment["x290_height_mm"]]
    parameters = {"experiment": experiment, "task": task, "binding": binding}
    with start_run(Path(__file__), config, parameters, inputs, "Compare X290 grasp heights using only fixed horizontal endpoint geometry.") as recorder:
        outcomes = []
        for name, height in cases:
            case = evaluate(name, height, stored[name], task, binding)
            outcomes.append(case)
            print(json.dumps({k: v for k, v in case.items() if k != "descend"}))
            if not case["passed"]:
                break
        skipped = [f"{name}-Z{height}" for name, height in cases[len(outcomes):]]
        passed = not skipped and all(case["passed"] for case in outcomes)
        eligible = [case["height_mm"] for case in outcomes[2:] if case["status"] == "ready"] if passed else []
        summary = {"conditions": outcomes, "skipped_condition_ids": skipped, "candidate_height_mm": min(eligible, default=None),
                   "scope": "Discrete exact-horizontal prerequisites only. No continuous interval, motion, contact or automatic fallback."}
        recorder.add_metric("ready_variants", len(eligible), "count")
        finish_run(recorder, summary, passed, "Both controls reproduced, all four heights resolved with repeatable FK checks, no physics or iterative IK.")
    if not passed:
        raise SystemExit("Geometry comparison blocked. Skipped: " + str(skipped))


if __name__ == "__main__":
    main()
