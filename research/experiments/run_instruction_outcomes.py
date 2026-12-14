"""Observe the public instruction path against frozen evidence, without changing its gates."""
from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import mujoco
import numpy as np
from experiment_management.run import sha256_bytes
from first_robots.feedback import instruction_feedback
from first_robots.grasping import simulate_pick_place, solve_side_pose
from first_robots.visual_grasping import capture_scene_depth, simulate_scene_instruction
from research.protocols.pick_place_evidence import finish_run, read_json, start_run, verified_result


def observe_case(text, params, snapshot, calibrations):
    """Count task steps inside controller calls separately from rendering setup."""
    checks = {}
    counts = {"task_steps": 0}

    def capture(*args):
        pairs = capture_scene_depth(*args)
        with np.load(snapshot, allow_pickle=False) as raw:
            for before, current, camera in pairs:
                name = camera.frame_id
                checks[name + "_depth_exact"] = (np.array_equal(before.depth_m, raw[name + "_reference"])
                                                 and np.array_equal(current.depth_m, raw[name + "_current"]))
                checks[name + "_calibration_exact"] = all(np.array_equal(value, calibrations[name][key])
                                                          for key, value in asdict(camera).items())
        if len(pairs) != 2 or not all(checks.values()):
            raise ValueError("Frozen camera prerequisite failed")
        return pairs

    def control(*args):
        start = step.call_count
        result = simulate_pick_place(*args)
        counts["task_steps"] += step.call_count - start
        return result

    with (patch("mujoco.mj_step", wraps=mujoco.mj_step) as step,
          patch("first_robots.grasping.solve_side_pose", wraps=solve_side_pose) as ik,
          patch("first_robots.visual_grasping.capture_scene_depth", side_effect=capture) as camera,
          patch("first_robots.visual_grasping.simulate_pick_place", side_effect=control) as controller):
        report, trace = simulate_scene_instruction(text, params["grounding"], ROOT / params["task"]["model"],
                                                   params["task"], params["observation"], params["binding"])
        counts.update(observation_steps=step.call_count - counts["task_steps"], iterative_ik=ik.call_count,
                      captures=camera.call_count, controller=controller.call_count)
    return report, trace, instruction_feedback(report), counts, checks


def contact_checks(report, trace, snapshot):
    checkpoints = {c["phase"]: c for c in report.get("phase_checkpoints", [])}
    contacts = {phase: c.get("contacts", {}) for phase, c in checkpoints.items()}
    with np.load(snapshot, allow_pickle=False) as raw:
        matches = len(trace.get("qpos", [])) > 400 and all(np.array_equal(trace[k][400], raw[k]) for k in ("qpos", "qvel"))
    return {
        "snapshot_state_exact": matches,
        "opposed_grip": all(contacts.get(phase, {}).get(jaw, 0) > 0 for phase in ("close", "lift", "transfer")
                            for jaw in ("fixed_jaw_force_n", "moving_jaw_force_n")),
        "off_support": all(checkpoints.get(phase, {}).get("cylinder_bottom_z_m", 0) > 0
                           and contacts[phase]["floor_support_force_n"] == 0 for phase in ("lift", "transfer")),
        "released_in_region": report["completed"] and report["region_b_contains_cylinder"] and report["released_on_support"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    config = ROOT / parser.parse_args().config
    experiment = read_json(config)
    rid = experiment["experiment_id"]
    keys = {"task": "runtime", "binding": "binding", "grounding": "grounding", "observation": "observation"}
    paths = {name: ROOT / experiment[key + "_configuration"] for name, key in keys.items()}
    inputs = list(paths.values())
    params = {name: read_json(path) for name, path in paths.items()}
    params["experiment"] = experiment
    manifest, baseline = verified_result(experiment["baseline"], inputs)
    original = manifest["execution"]["parameters"]
    stored = {case["condition_id"]: case["task"] for case in baseline["conditions"] if case["passed"]}
    if (any(params[k] != original[k] for k in ("task", "binding", "grounding"))
            or original["experiment"]["instruction"] != experiment["instruction"]
            or set(stored) != {"X300", "X290"} or baseline["skipped_condition_ids"]):
        raise ValueError("Original instruction, controls or baseline missing")
    snapshots = {name: ROOT / original["experiment"]["snapshot_root"] / name / "depth-snapshot.npz" for name in stored}
    calibration_paths = {cam: ROOT / original["experiment"]["calibration_root"] / f"{cam}-calibration.json"
                         for cam in params["binding"]["required_depth_cameras"]}
    trajectory = ROOT / "research/artifacts" / experiment["baseline"] / "X300-trajectory.npz"
    frozen = [*snapshots.values(), *calibration_paths.values(), trajectory]
    hashes = {i["path"]: i["sha256"] for i in manifest["inputs"] + manifest["artifacts"]}
    if any(sha256_bytes(path.read_bytes()) != hashes[path.relative_to(ROOT).as_posix()] for path in frozen):
        raise ValueError("Upstream raw inputs changed")
    inputs.extend(frozen)
    calibrations = {name: read_json(path) for name, path in calibration_paths.items()}
    variant = "geometry" in experiment
    if variant:
        previous, feedback_run = verified_result(experiment["predecessor"], inputs)
        _, geometry = verified_result(experiment["geometry"], inputs)
        if (feedback_run["skipped_condition_ids"] or geometry["skipped_condition_ids"] or geometry["candidate_height_mm"] != 75
                or previous["execution"]["parameters"]["observation"] != params["observation"]
                or feedback_run["conditions"][1]["feedback"]["reason"] != "endpoint_preflight_blocked:descend"
                or experiment["grasp_offset_z_m"] != .020):
            raise ValueError("Candidate or X290 controls not established")
        params["binding"]["source_site_offsets_m"]["grasp_site_world_m"][2] = experiment["grasp_offset_z_m"]
        params["task"]["cylinder"]["initial_center_world_m"][0] = .290
        cases = {"X290-Z75": {"text": experiment["instruction"]}}
        objective = "Check one X290 contact simulation with only the source grasp height increased to 75 mm."
    else:
        corpus = ROOT / experiment["corpus"]
        inputs.append(corpus)
        cases = {key: {"text": experiment["instruction"]} for key in ("X300", "X290")}
        cases.update({c["id"]: c for c in read_json(corpus)["cases"] if c["status"] != "ready"})
        if len(cases) != 16:
            raise ValueError("Expected two controls and fourteen non-ready inputs")
        objective = "Verify fresh observation, task execution and feedback against 008 and non-ready 005 inputs."

    with start_run(Path(__file__), config, params, inputs, objective) as recorder:
        results = []
        for name, case in cases.items():
            scene = "X290" if name.startswith("X290") else "X300"
            current = copy.deepcopy(params)
            current["task"]["cylinder"]["initial_center_world_m"][0] = .290 if scene == "X290" else .300
            snapshot = snapshots[scene]
            report, trace, feedback, calls, checks = observe_case(case["text"], current, snapshot, calibrations)
            checks["reason_preserved"] = feedback["reason"] == report["reason"]
            if "status" in case:
                checks.update({
                    "language_and_feedback": feedback["status"] == case["status"] and feedback["reason"] == case["reason"]
                                             and report["instruction"]["intent"] is None and "未启动" in feedback["message"],
                    "no_dispatch": not any(calls.values()) and not trace and not feedback["controller_invoked"]
                                   and not feedback["motion_started"] and not feedback["completed"],
                })
            else:
                prior = stored[scene]
                checks["one_snapshot_one_dispatch"] = calls["captures"] == calls["controller"] == 1 and calls["observation_steps"] == 400
                if variant:
                    expected = copy.deepcopy(prior["target_binding"])
                    expected["source_sites_world_m"]["grasp_site_world_m"][2] = .075
                    descend = next((q["query"] for q in report.get("preflight", {}).get("queries", []) if q["phase"] == "descend"), None)
                    candidate = next(c for c in geometry["conditions"] if c["condition_id"] == name)
                    checks.update({
                        "only_grasp_z_changed": report.get("target_binding") == expected and report.get("perception") == prior["perception"]
                                                and report.get("instruction") == prior["instruction"],
                        "geometry_exact": descend == candidate["descend"] and report["preflight"]["status"] == "ready"
                                          and len(report["preflight"]["queries"]) == 6,
                    })
                else:
                    checks["report_exact"] = report == prior
                if name == "X300":
                    with np.load(trajectory, allow_pickle=False) as original_trace:
                        checks["ten_trace_arrays_exact"] = len(trace) == 10 and set(trace) == set(original_trace.files) and all(
                            np.array_equal(original_trace[key], value) for key, value in trace.items())
                if name == "X290":
                    checks["early_block"] = not trace and calls["task_steps"] == calls["iterative_ik"] == 0
                    checks["feedback"] = (feedback["status"] == "blocked" and not feedback["completed"] and not feedback["motion_started"]
                                          and all(word in feedback["message"] for word in ("水平侧抓", "腕关节", "未启动")))
                else:
                    checks.update(contact_checks(report, trace, snapshot))
                    checks["execution"] = calls["task_steps"] == 5800 and calls["iterative_ik"] == 6
                    checks["feedback"] = (feedback["status"] == "completed" and feedback["completed"] and feedback["motion_started"]
                                          and "B 区" in feedback["message"] and "松开" in feedback["message"])
            passed = all(checks.values())
            item = {"condition_id": name, "x_m": current["task"]["cylinder"]["initial_center_world_m"][0],
                    "text": case["text"], "checks": checks, "call_counts": calls, "feedback": feedback, "passed": passed}
            print(json.dumps(item, ensure_ascii=False))
            if variant or not passed:
                item["task"] = report
                if trace:
                    output = ROOT / "research/artifacts" / rid / f"{name}-trajectory.npz"
                    output.parent.mkdir(parents=True)
                    np.savez_compressed(output, **trace)
                    recorder.add_artifact(output)
            results.append(item)
            if not passed:
                break
        skipped = list(cases)[len(results):]
        success = not skipped and all(c["passed"] for c in results)
        summary = {"conditions": results, "skipped_condition_ids": skipped, "scope": objective}
        recorder.add_metric("verified_cases", sum(c["passed"] for c in results), "count")
        finish_run(recorder, summary, success, "All declared input, motion, contact and feedback checks true with no skipped cases.")
    if not success:
        raise SystemExit("Blocked at " + name + ". Skipped: " + str(skipped))


if __name__ == "__main__":
    main()
