"""Research only: check two predeclared grasp bindings before a single simulated dispatch."""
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
from experiment_management.run import sha256_bytes
from first_robots.feedback import instruction_feedback
from first_robots.grasping import build_cylinder_scene, simulate_pick_place, solve_side_pose
from first_robots.language import resolve_instruction
from first_robots.perception import estimate_upright_cylinder
from first_robots.reachability import preflight_pick_place_endpoints
from first_robots.visual_grasping import capture_scene_depth, configuration_from_estimated_center, simulate_instruction_pick_place
from research.protocols.pick_place_evidence import finish_run, read_json, start_run, verified_result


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


def guard_checks(bindings):
    blocked = {"status": "blocked", "blocking_phase": "descend", "reason": "all_exact_horizontal_branches_excluded"}
    ready = {"status": "ready"}
    checks = {}
    for key, first, second, expected in (
        ("unresolved", {**blocked, "status": "unresolved"}, ready, 1),
        ("other_phase", {**blocked, "blocking_phase": "transfer"}, ready, 1),
        ("exhausted", blocked, blocked, 2),
    ):
        answers = iter([first, second])
        choice, attempts = choose_binding((*bindings, bindings[0]), lambda _: next(answers))
        checks[key] = choice is None and len(attempts) == expected
    return checks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    config = ROOT / parser.parse_args().config
    experiment = read_json(config)
    inputs = [ROOT / experiment[key] for key in ("control_trace", "contact_trace")]
    baseline, origin = verified_result(experiment["baseline"], inputs)
    control, language = verified_result(experiment["control"], inputs)
    contact, candidate = verified_result(experiment["contact"], inputs)
    repeat, reproduce = verified_result(experiment["predecessor"], inputs)
    for path, record in zip(inputs[:2], [baseline, contact]):
        if sha256_bytes(path.read_bytes()) != {a["path"]: a["sha256"] for a in record["artifacts"]}[path.relative_to(ROOT).as_posix()]:
            raise ValueError("Frozen trajectory changed")
    original = control["execution"]["parameters"]
    alternate = contact["execution"]["parameters"]
    expected = copy.deepcopy(original["binding"])
    expected["source_site_offsets_m"]["grasp_site_world_m"][2] = .020
    if (alternate["binding"] != expected or original["binding"]["source_site_offsets_m"]["grasp_site_world_m"][2] != .015
            or alternate["grounding"] != original["grounding"] or alternate["observation"] != original["observation"]
            or not all(reproduce["checks"].values()) or repeat["baseline"]["reference"] != experiment["contact"]
            or any(s["skipped_condition_ids"] for s in (origin, language, candidate))):
        raise ValueError("Unverified grasp candidates")
    bindings = (original["binding"], alternate["binding"])
    task, context = original["task"], original["grounding"]
    model_path = ROOT / task["model"]
    model, _ = build_cylinder_scene(model_path, task)
    observed = {item["condition_id"]: item for item in language["conditions"]}
    prior = {item["condition_id"]: item["task"] for item in origin["conditions"]}
    contact_task = candidate["conditions"][0]["task"]
    params = {"experiment": experiment, "task": task, "bindings": bindings, "grounding": context, "observation": original["observation"]}
    order = ["X300", "X290", "N02", "N07", "isolated_guards"]
    with start_run(Path(__file__), config, params, inputs, "Evaluate one bounded pre-motion grasp choice on the two original inputs.") as recorder:
        outcomes = []
        for name in order:
            item = {"condition_id": name}
            checks = {}
            if name == "isolated_guards":
                checks = guard_checks(bindings)
            else:
                scene = copy.deepcopy(task)
                scene["cylinder"]["initial_center_world_m"][0] = observed[name]["x_m"]
                text = observed[name]["text"]
                capture_steps = []

                def observe():
                    start = step.call_count
                    pairs = capture_scene_depth(model_path, scene, original["observation"])
                    capture_steps.append(step.call_count - start)
                    return pairs

                with (patch("mujoco.mj_step", wraps=mujoco.mj_step) as step,
                      patch("first_robots.grasping.solve_side_pose", wraps=solve_side_pose) as ik,
                      patch("first_robots.visual_grasping.simulate_pick_place", wraps=simulate_pick_place) as controller):
                    resolution, chosen, attempts, pairs = plan(text, context, observe, model, task, bindings)
                    checks["no_task_during_selection"] = step.call_count == sum(capture_steps) and ik.call_count == controller.call_count == 0
                    item.update(text=text, capture_steps=capture_steps, attempts=[
                        {"offset_z_m": b["source_site_offsets_m"]["grasp_site_world_m"][2], "status": a["status"],
                         "blocking_phase": a["blocking_phase"], "reason": a["reason"]} for b, a in zip(bindings, attempts)])
                    if name in prior:
                        expected_report = prior[name] if name == "X300" else contact_task
                        expected_queries = [prior[name]["preflight"]]
                        if name == "X290":
                            expected_queries.append(contact_task["preflight"])
                        checks["queries_exact"] = attempts == expected_queries and capture_steps == [400]
                        checks["binding_selected"] = chosen == bindings[len(expected_queries) - 1]
                        if all(checks.values()):
                            report, trace = simulate_instruction_pick_place(text, context, model_path, scene, pairs, chosen)
                            item["feedback"] = instruction_feedback(report)
                            checks["execution_exact"] = report == expected_report and report["completed"] and item["feedback"]["completed"]
                            checks["single_dispatch"] = controller.call_count == 1 and ik.call_count == 6 and step.call_count - sum(capture_steps) == 5800
                            with np.load(inputs[0 if name == "X300" else 1], allow_pickle=False) as original_trace:
                                checks["ten_arrays_exact"] = (len(trace) == 10 and set(trace) == set(original_trace.files)
                                                              and all(np.array_equal(trace[k], original_trace[k]) for k in trace))
                            if not all(checks.values()):
                                item["task"] = report
                                output = ROOT / "research/artifacts" / experiment["experiment_id"] / "different-trajectory.npz"
                                output.parent.mkdir(parents=True)
                                np.savez_compressed(output, **trace)
                                recorder.add_artifact(output)
                        else:
                            item["unexpected_queries"] = attempts
                    else:
                        checks["no_dispatch"] = (not attempts and chosen is None and not capture_steps and not controller.call_count
                                                 and resolution.reason == observed[name]["feedback"]["reason"] and resolution.intent is None)
                        item["reason"] = resolution.reason
                    item.update(controller_calls=controller.call_count, task_steps=step.call_count - sum(capture_steps))
            item.update(checks=checks, passed=all(checks.values()))
            outcomes.append(item)
            print(json.dumps({k: v for k, v in item.items() if k not in ("task", "unexpected_queries")}, ensure_ascii=False))
            if not item["passed"]:
                break
        skipped = order[len(outcomes):]
        passed = not skipped and all(item["passed"] for item in outcomes)
        recorder.add_metric("checks_completed", len(outcomes), "count")
        finish_run(recorder, {"conditions": outcomes, "skipped_condition_ids": skipped}, passed,
                   "Exact nominal and alternate preflights, one execution per positive case, exact reports/traces and no negative dispatch.")
    if not passed:
        raise SystemExit("Selection comparison blocked at " + name)


if __name__ == "__main__":
    main()
