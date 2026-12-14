"""Paired, immutable simulation inputs. Execution and safety stay in the original skill."""
from __future__ import annotations

import copy
import importlib.metadata
import inspect
import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import mujoco
import numpy as np
from experiment_management.run import sha256_bytes
from first_robots.feedback import instruction_feedback
from first_robots.grasping import build_cylinder_scene, simulate_pick_place, solve_side_pose
from first_robots.language import resolve_instruction
from first_robots.perception import estimate_upright_cylinder
from first_robots.reachability import preflight_pick_place_endpoints
from first_robots.visual_grasping import capture_scene_depth, configuration_from_estimated_center, simulate_instruction_pick_place
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


# Frozen 005 functions. Check both definitions against the archived runner before each study.
def choose_binding(bindings, evaluate):
    """No motion and no fallback on uncertainty, other phases or execution failures."""
    attempts = []
    for binding in bindings[:2]:
        result = evaluate(binding)
        attempts.append(result)
        if result["status"] == "ready":
            return binding, attempts
        if (result["status"], result["blocking_phase"], result["reason"]) != (
                "blocked", "descend", "all_exact_horizontal_branches_excluded"):
            break
    return None, attempts


def plan(text, context, observe, model, nominal, bindings):
    resolution = resolve_instruction(text, context)
    if (resolution.status != "ready" or any(b["scene_version"] != context["scene_version"] for b in bindings)
            or resolution.intent.object_id != "task_cylinder"
            or resolution.intent.destination_id != "region_b"):
        return resolution, None, [], []
    pairs = observe()
    estimate = estimate_upright_cylinder(pairs, nominal["cylinder"]["half_height_m"], bindings[0]["support_plane_z_m"])

    def evaluate(binding):
        candidate = configuration_from_estimated_center(nominal, estimate["fit"]["center_world_m"], binding["source_site_offsets_m"])
        return preflight_pick_place_endpoints(model, candidate)

    selected, attempts = choose_binding(bindings, evaluate)
    return resolution, selected, attempts, pairs


def checked_input(manifest, relative, inputs):
    path = ROOT / relative
    checksums = {r["path"]: r["sha256"] for r in manifest["inputs"] + manifest["artifacts"]}
    if sha256_bytes(path.read_bytes()) != checksums[relative]:
        raise ValueError("Changed evidence: " + relative)
    inputs.append(path)
    return path


def prepare(exp):
    inputs = [Path(__file__)]
    selector, choices = verified_result(exp["selector"], inputs)
    params = selector["execution"]["parameters"]
    refs = params["experiment"]
    baseline, original = verified_result(refs["baseline"], inputs)
    control, outcomes = verified_result(refs["control"], inputs)
    contact, raised = verified_result(refs["contact"], inputs)
    _, repeat = verified_result(refs["predecessor"], inputs)
    if (any(o["skipped_condition_ids"] or not all(r["passed"] for r in o["conditions"])
            for o in (choices, original, outcomes, raised)) or not all(repeat["checks"].values())):
        raise ValueError("Reference did not finish cleanly")
    archived = checked_input(selector, "research/experiments/run_bounded_grasp_selection.py", inputs).read_text("utf-8")
    if any(inspect.getsource(fn) not in archived for fn in (choose_binding, plan)):
        raise ValueError("Selection policy drift from 005")
    if (selector["runtime"]["python"] != sys.version.split()[0]
            or any(importlib.metadata.version(k) != v for k, v in selector["runtime"]["packages"].items())):
        raise ValueError("Different simulation environment")
    for manifest in (control, contact, selector):
        for item in manifest["inputs"]:
            if item["path"].startswith(("config/", "assets/", "src/")):
                checked_input(manifest, item["path"], [])
    default = control["execution"]["parameters"]
    alternative = copy.deepcopy(default["binding"])
    alternative["source_site_offsets_m"]["grasp_site_world_m"][2] = .020
    if (params["bindings"] != [default["binding"], alternative]
            or contact["execution"]["parameters"]["binding"] != alternative
            or any(params[k] != default[k] for k in ("grounding", "observation", "task"))
            or default["experiment"]["instruction"] != exp["instruction"]):
        raise ValueError("Frozen instruction or configuration differs")
    prior = {r["condition_id"] + "-A": {"task": r["task"], "feedback": f["feedback"]}
             for r, f in zip(original["conditions"], outcomes["conditions"])}
    prior["X290-B"] = raised["conditions"][0]
    prior["X300-A"]["trajectory"] = refs["control_trace"]
    prior["X290-B"]["trajectory"] = refs["contact_trace"]
    checked_input(baseline, refs["control_trace"], inputs)
    checked_input(contact, refs["contact_trace"], inputs)
    for row in choices["conditions"][:2]:
        prior[row["condition_id"] + "-C"] = row
    root = baseline["execution"]["parameters"]["experiment"]
    snapshots = {x: checked_input(baseline, f"{root['snapshot_root']}/X{x}/depth-snapshot.npz", inputs)
                 for x in (290, 300)}
    calibrations = {k: read_json(checked_input(baseline, f"{root['calibration_root']}/{k}-calibration.json", inputs))
                    for k in default["binding"]["required_depth_cameras"]}
    if exp["predecessor"] != exp["selector"]:
        m, previous = verified_result(exp["predecessor"], inputs)
        if previous["skipped_condition_ids"] or not all(c["passed"] for c in previous["conditions"]):
            raise ValueError("Incomplete previous stage")
        for item in m["inputs"]:
            if item["path"].startswith(("src/", "assets/", "research/protocols/")):
                checked_input(m, item["path"], [])
        for row in previous["conditions"]:
            if row["condition_id"] in exp.get("repeat", []):
                prior[row["condition_id"]] = row
                if row.get("trajectory"):
                    checked_input(m, row["trajectory"], inputs)
        if not set(exp.get("repeat", [])).issubset(prior):
            raise ValueError("Missing requested repeat")
    return {**params, "experiment": exp}, list(dict.fromkeys(inputs)), prior, snapshots, calibrations


def arrays_equal(trace, other):
    return (set(trace) == set(other) and all(trace[k].dtype == other[k].dtype
            and np.array_equal(trace[k], other[k]) for k in trace))


def capture(scene, params, snapshots, calibrations, out, recorder):
    start = perf_counter_ns()
    with patch("mujoco.mj_step", wraps=mujoco.mj_step) as step:
        pairs = capture_scene_depth(ROOT / scene["model"], scene, params["observation"])
    elapsed = perf_counter_ns() - start
    x = round(scene["cylinder"]["initial_center_world_m"][0] * 1000)
    raw = {}
    for before, current, cam in pairs:
        if not all(np.array_equal(v, calibrations[cam.frame_id][k]) for k, v in asdict(cam).items()):
            raise ValueError("Calibration drift")
        for frame, suffix in ((before, "_reference"), (current, "_current")):
            frame.depth_m.flags.writeable = False
            raw[cam.frame_id + suffix] = frame.depth_m
    if step.call_count != 400 or len(raw) != 4:
        raise ValueError("Unexpected acquisition")
    if x in snapshots:
        path = snapshots[x]
        with np.load(path, allow_pickle=False) as saved:
            if not all(np.array_equal(saved[k], v) for k, v in raw.items()):
                raise ValueError("Reference depth mismatch")
    else:
        path = out / f"X{x}-depth.npz"
        np.savez_compressed(path, **raw)
        recorder.add_artifact(path)
    binding = params["bindings"][0]
    estimate = estimate_upright_cylinder(pairs, scene["cylinder"]["half_height_m"], binding["support_plane_z_m"])
    return pairs, {"snapshot": path.relative_to(ROOT).as_posix(), "sha256": sha256_bytes(path.read_bytes()),
                   "capture_ns": elapsed, "capture_steps": step.call_count, "estimate": estimate}


def contact_valid(report, trace):
    points = {p["phase"]: p for p in report["phase_checkpoints"]}
    return (len(trace) == 10 and len(trace["time_s"]) == 5810
            and all(points[p]["contacts"][j] > 0 for p in ("close", "lift", "transfer")
                    for j in ("fixed_jaw_force_n", "moving_jaw_force_n"))
            and all(points[p]["cylinder_bottom_z_m"] > 0 and points[p]["contacts"]["floor_support_force_n"] == 0
                    for p in ("lift", "transfer"))
            and report["region_b_contains_cylinder"] and report["released_on_support"]
            and all(report["side_pose_solutions"][p]["converged"] for p in report["side_pose_solutions"]))


def screen_pressure(model, params, scene):
    # Nominal geometry only, before taking a snapshot. Never pass the label to the selector.
    center = list(scene["cylinder"]["initial_center_world_m"])
    center[2] = scene["cylinder"]["half_height_m"] + params["bindings"][0]["support_plane_z_m"]
    return [preflight_pick_place_endpoints(model, configuration_from_estimated_center(
        scene, center, binding["source_site_offsets_m"])) for binding in params["bindings"]]


def descend_excluded(preflight):
    if (preflight["status"], preflight["blocking_phase"], preflight["reason"]) != (
            "blocked", "descend", "all_exact_horizontal_branches_excluded"):
        return False
    query = preflight["queries"][-1]["query"]
    return (not query["candidates"] and bool(query["branches"]) and all(
        (b["outcome"] == "outside_two_link_annulus" and abs(b["elbow_cosine"]) > 1)
        or (b["outcome"] == "joint_limit_excluded" and b["fk_verified"] and any(
            j["value_rad"] < j["lower_rad"] or j["value_rad"] > j["upper_rad"] for j in b["excluded_joints"]))
        for b in query["branches"]))


def describe_attempts(attempts, bindings):
    return [{"offset_z_m": b["source_site_offsets_m"]["grasp_site_world_m"][2], "status": a["status"],
             "blocking_phase": a["blocking_phase"], "reason": a["reason"]} for a, b in zip(attempts, bindings)]


def evaluate(row, params, model, scene, pairs, snapshot, fixed, prior, out, recorder):
    name = row["condition_id"]
    policy = name[-1]
    checks = row["checks"]
    bindings = params["bindings"]
    text = params["experiment"]["instruction"]
    context = params["grounding"]
    attempts = []
    selected = None
    row.update(selection_ns=0, execution_ns=0)
    with (patch("mujoco.mj_step", wraps=mujoco.mj_step) as step,
          patch("first_robots.grasping.solve_side_pose", wraps=solve_side_pose) as ik,
          patch("first_robots.visual_grasping.simulate_pick_place", wraps=simulate_pick_place) as controller):
        if policy == "C":
            start = perf_counter_ns()
            resolution, selected, attempts, used = plan(text, context, lambda: pairs, model, params["task"], bindings)
            row["selection_ns"] = perf_counter_ns() - start
            row["attempts"] = describe_attempts(attempts, bindings)
            first = fixed["A"][0]["preflight"]
            expected = [first]
            if descend_excluded(first):
                expected.append(fixed["B"][0]["preflight"])
            expected_binding = bindings[len(expected)-1] if expected[-1]["status"] == "ready" else None
            checks["no_motion_during_selection"] = step.call_count == ik.call_count == controller.call_count == 0
            checks["same_input_and_preflights"] = (resolution.status == "ready" and used is pairs
                                                   and attempts == expected and selected == expected_binding)
            if not all(checks.values()):
                row["unexpected_preflights"] = attempts
                return
        else:
            selected = bindings["AB".index(policy)]
        row["selection_queries"] = sum(len(a["queries"]) for a in attempts)
        row["snapshot_sha256"] = snapshot["sha256"]
        row["height_mm"] = None if selected is None else (70 if selected == bindings[0] else 75)
        if selected is None:
            both = len(attempts) == 2 and all(descend_excluded(a) for a in attempts)
            row["feedback"] = {"status": attempts[-1]["status"], "reason": attempts[-1]["reason"],
                               "message": ("当前水平侧抓的 70 和 75 mm 下探姿态都受阻。未启动搬运。"
                                           if both else "当前候选未通过姿态预检。未启动搬运，请复核所列阶段。"),
                               "controller_invoked": False, "motion_started": False, "completed": False,
                               "source": "research_summary"}
            row.update(controller_calls=controller.call_count, task_steps=step.call_count, iterative_ik=ik.call_count,
                       controller_queries=0, trajectory=None)
            checks["no_dispatch"] = controller.call_count == step.call_count == ik.call_count == 0
            return
        start = perf_counter_ns()
        report, trace = simulate_instruction_pick_place(text, context, ROOT / scene["model"], copy.deepcopy(scene), pairs, selected)
        row["execution_ns"] = perf_counter_ns() - start
        row.update(controller_calls=controller.call_count, task_steps=step.call_count, iterative_ik=ik.call_count,
                   controller_queries=len(report["preflight"]["queries"]), feedback=instruction_feedback(report))
    center = snapshot["estimate"]["fit"]["center_world_m"]
    offsets = selected["source_site_offsets_m"]
    actual = controller.call_args.args[1]
    checks["same_scene_and_only_source_offsets"] = (report["perception"] == snapshot["estimate"]
        and actual == configuration_from_estimated_center(scene, center, offsets)
        and actual["grasp_site_world_m"][2] == row["height_mm"] / 1000
        and all(actual[k] == (np.asarray(center) + v).tolist() for k, v in offsets.items()))
    checks["single_dispatch"] = controller.call_count == 1 and report["controller_invoked"]
    checks["feedback_consistent"] = (row["feedback"]["completed"] == report["completed"]
                                     and row["feedback"]["motion_started"] == report["motion_started"] == (step.call_count > 0))
    if report["completed"]:
        checks["complete_task"] = (step.call_count == 5800 and ik.call_count == 6
                                   and report["preflight"]["status"] == "ready" and contact_valid(report, trace))
    elif report["preflight"]["status"] != "ready":
        checks["blocked_before_motion"] = not trace and step.call_count == ik.call_count == 0
    else:
        checks["failed_task_recorded"] = bool(report["reason"]) and row["feedback"]["status"] == "execution_failed"
    reference = prior.get(name)
    same_trace = None
    if policy == "C":
        key = "A" if selected == bindings[0] else "B"
        paired, arrays, path = fixed[key]
        checks["task_identical"] = report == paired
        checks["trace_identical"] = arrays_equal(trace, arrays)
        row["paired_with"] = name[:-1] + key
        if checks["trace_identical"]:
            same_trace = path
    if reference:
        checks["reference_feedback"] = row["feedback"] == reference["feedback"]
        if "task" in reference:
            checks["reference_task"] = report == reference["task"]
        if "snapshot_sha256" in reference:
            checks["reference_snapshot"] = row["snapshot_sha256"] == reference["snapshot_sha256"]
        if policy == "C":
            checks["reference_selection"] = all(row[k] == reference[k] for k in ("controller_calls", "task_steps", "attempts"))
        if reference.get("trajectory"):
            with np.load(ROOT / reference["trajectory"], allow_pickle=False) as old:
                checks["reference_trace"] = arrays_equal(trace, old)
            if checks["reference_trace"]:
                same_trace = reference["trajectory"]
    if trace and not same_trace:
        path = out / f"{name}-trajectory.npz"
        np.savez_compressed(path, **trace)
        recorder.add_artifact(path)
        same_trace = path.relative_to(ROOT).as_posix()
    row["trajectory"] = same_trace
    if policy != "C":
        fixed[policy] = report, trace, same_trace
    if policy != "C" or not all(checks.values()):
        row["task"] = report


def run(script, config):
    exp = read_json(config)
    params, inputs, prior, snapshots, calibrations = prepare(exp)
    cases = [(case["x_mm"], policy) for case in exp["cases"] for policy in case["strategies"]]
    names = [f"X{x}-{policy}" for x, policy in cases]
    if len(set(names)) != len(names) or len(names) > 36:
        raise ValueError("Duplicate case or budget exceeded")
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    scenes, results = {}, []
    with start_run(script, config, params, inputs, "Compare fixed and conditional grasp heights on paired frozen observations.") as recorder:
        out.mkdir(parents=True)
        start = perf_counter_ns()
        model, _ = build_cylinder_scene(ROOT / params["task"]["model"], params["task"])
        model_ns = perf_counter_ns() - start
        cache = {}
        for name, (x, policy) in zip(names, cases):
            row = {"condition_id": name, "x_mm": x, "checks": {}}
            results.append(row)
            scene = copy.deepcopy(params["task"])
            scene["cylinder"]["initial_center_world_m"][0] = x / 1000
            pressure = exp.get("pressure_mm") == x
            try:
                if x not in cache:
                    if pressure:
                        tests = screen_pressure(model, params, scene)
                        row["nominal_geometry"] = tests
                        if not all(descend_excluded(p) for p in tests):
                            raise ValueError("Nominal dual-block prerequisite not satisfied")
                    pairs, snapshot = capture(scene, params, snapshots, calibrations, out, recorder)
                    scenes[f"X{x}"] = snapshot
                    cache[x] = (pairs, snapshot, {})
                pairs, snapshot, fixed = cache[x]
                evaluate(row, params, model, scene, pairs, snapshot, fixed, prior, out, recorder)
                if pressure:
                    row["checks"]["stress_stop"] = (descend_excluded(row["task"]["preflight"]) if policy != "C" else
                        len(row["attempts"]) == 2 and row["height_mm"] is None and row["checks"]["no_dispatch"])
                if exp["stage"] == "reference" and name == "X300-B":
                    row["checks"]["reference_extension_ready"] = row["feedback"]["completed"]
                if name in exp.get("repeat", []):
                    old = prior[name]
                    row["checks"]["repeat_decision"] = all(row[k] == old[k] for k in (
                        "height_mm", "feedback", "task_steps", "iterative_ik", "controller_calls",
                        "selection_queries", "controller_queries", "snapshot_sha256")) and row.get("attempts") == old.get("attempts")
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                row["checks"]["recorded_without_exception"] = False
            row["passed"] = bool(row["checks"]) and all(row["checks"].values())
            print(name, row.get("height_mm"), row.get("feedback", {}).get("reason"), row.get("error", ""),
                  "failed checks:", [k for k, v in row["checks"].items() if not v], flush=True)
            if not row["passed"]:
                break
        skipped = names[len(results):]
        passed = not skipped and all(r["passed"] for r in results)
        recorder.add_metric("evaluated", sum("feedback" in r for r in results), "count")
        finish_run(recorder, {"conditions": results, "scenes": scenes, "skipped_condition_ids": skipped,
                              "selector_model_setup_ns": model_ns, "calibrations": calibrations}, passed,
                   "Frozen controls, actual dispatch and contact checks, matched selected and fixed reports and traces.")
    if not passed:
        raise SystemExit("Study stopped at " + name)
