"""Evaluate a frozen instruction corpus against the existing snapshot/contact skill."""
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

import numpy as np
from experiment_management.run import RunRecorder, sha256_bytes, strict_json_bytes, write_json_pair
from first_robots.depth import CameraCalibration, DepthFrame
from first_robots.language import resolve_instruction
from first_robots.visual_grasping import simulate_instruction_pick_place


def input_file(path: Path) -> dict:
    return {"kind": "frozen_input", "path": path.relative_to(ROOT).as_posix(), "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    experiment_path = ROOT / parser.parse_args().config
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    task_path, binding_path, context_path, corpus_path, predecessor_path = (ROOT / experiment[name] for name in ("runtime_configuration", "binding_configuration", "grounding_configuration", "corpus", "predecessor"))
    task, binding, context, corpus, predecessor = (json.loads(path.read_text(encoding="utf-8")) for path in (task_path, binding_path, context_path, corpus_path, predecessor_path))
    prior = predecessor["observations"]
    if predecessor["status"] != "passed_pending_human_review" or not prior["execution_snapshot_state_matches"] or not all(prior["repeat_comparison"][key] for key in ("identical", "perception_identical", "binding_identical")):
        raise RuntimeError("Repeated frozen-depth/contact prerequisite has not passed")
    if not 1 <= len(corpus["cases"]) <= 64 or len({case["id"] for case in corpus["cases"]}) != len(corpus["cases"]):
        raise ValueError("Corpus must have bounded, unique case IDs")
    rid = experiment["experiment_id"]
    output = ROOT / "research/artifacts" / rid
    result_path, record_path = ROOT / "research/reports" / f"{rid}.result.json", ROOT / "research/experiments" / f"{rid}.execution.record.json"
    if any(path.exists() for path in (output, result_path, record_path, ROOT / "research/runs" / f"{rid}.json")):
        raise FileExistsError("Refusing to overwrite instruction evidence")
    model_path = ROOT / task["model"]
    baseline_path = ROOT / experiment["baseline_trajectory"]
    current_root, reference_root = ROOT / experiment["current_artifacts"], ROOT / experiment["reference_artifacts"]
    inputs = [input_file(path) for path in (experiment_path, task_path, binding_path, context_path, corpus_path, predecessor_path, baseline_path, ROOT / experiment["plan"], Path(__file__), ROOT / "requirements-simulation.txt")]
    inputs.extend(input_file(ROOT / path) for path in ("src/first_robots/language.py", "src/first_robots/visual_grasping.py", "src/first_robots/perception.py", "src/first_robots/depth.py", "src/first_robots/grasping.py", "src/first_robots/simulation.py", "src/first_robots/cli.py", "tests/test_language.py", "tests/test_visual_grasping.py", "tests/test_status.py"))
    inputs.extend(input_file(path) for path in sorted(model_path.parent.rglob("*")) if path.is_file())
    pairs = []
    for name in binding["required_depth_cameras"]:
        paths = [current_root / f"{name}-depth.npy", reference_root / f"{name}-reference-depth.npy", current_root / f"{name}-calibration.json"]
        inputs.extend(input_file(path) for path in paths)
        serialized = json.loads(paths[2].read_text(encoding="utf-8"))
        values = {field.name: serialized[field.name] for field in fields(CameraCalibration)}
        for key in ("position_world_m", "world_from_optical"):
            values[key] = np.asarray(values[key])
        current = DepthFrame(name, binding["scene_version"], "mujoco_depth_render", np.load(paths[0], allow_pickle=False))
        reference = DepthFrame(name, binding["scene_version"], "mujoco_depth_render", np.load(paths[1], allow_pickle=False))
        pairs.append((reference, current, CameraCalibration(**values)))
    with np.load(baseline_path, allow_pickle=False) as archive:
        baseline = {name: archive[name].copy() for name in archive.files}
    with RunRecorder(run_id=rid, objective="Validate bounded offline language grounding and dispatch/refusal without changing the validated fixed depth/contact task.", script=Path(__file__), repo_root=ROOT, output_root=ROOT / "research/runs", parameters={"experiment": experiment, "task": task, "binding": binding, "grounding": context}, random_seed=None, inputs=inputs, baseline={"kind": "fresh_process_depth_contact_repeat", "reference": predecessor["run_id"]}, level="formal") as recorder:
        recorder.manifest["runtime"]["packages"] = {name: importlib.metadata.version(name) for name in ("mujoco", "numpy", "Pillow", "experiment-management")}
        output.mkdir(parents=True)
        observations, canonical_task, first_failed = [], None, None
        for case in corpus["cases"]:
            resolution = resolve_instruction(case["text"], context)
            outcome = {"case_id": case["id"], "status": resolution.status, "reason": resolution.reason, "intent": asdict(resolution.intent) if resolution.intent else None, "expected_resolution_matches": resolution.status == case["status"] and resolution.reason == case["reason"]}
            if not outcome["expected_resolution_matches"]:
                outcome.update(passed=False, controller_invoked=False, gateway="not_evaluated_after_resolution_mismatch")
            else:
                report, trace = simulate_instruction_pick_place(case["text"], context, model_path, task, pairs, binding)
                outcome["controller_invoked"] = report["controller_invoked"]
                if resolution.status == "ready":
                    comparisons = {name: bool(name in baseline and np.array_equal(value, baseline[name])) for name, value in trace.items()}
                    outcome.update(intent_matches_expected=outcome["intent"] == corpus["expected_ready_intent"], completed=report["completed"], trace_comparison={"arrays": comparisons, "identical": bool(set(trace) == set(baseline) and all(comparisons.values()))}, perception_identical=report["perception"] == prior["task"]["perception"], binding_identical=report["target_binding"] == prior["task"]["target_binding"])
                    outcome["passed"] = bool(outcome["intent_matches_expected"] and report["completed"] and outcome["trace_comparison"]["identical"] and outcome["perception_identical"] and outcome["binding_identical"] and report["instruction"] == asdict(resolution))
                    if canonical_task is None:
                        canonical_task = report
                        np.savez_compressed(output / "canonical-trajectory.npz", **trace)
                else:
                    outcome.update(trace_empty=not trace, completed=report["completed"])
                    outcome["passed"] = bool(not report["controller_invoked"] and not trace and not report["completed"] and report["instruction"]["intent"] is None and report["instruction"] == asdict(resolution))
            observations.append(outcome)
            if not outcome["passed"]:
                first_failed = case["id"]
                break
        (output / "case-observations.json").write_bytes(strict_json_bytes(observations))
        skipped = [case["id"] for case in corpus["cases"][len(observations):]]
        passed = bool(not first_failed and not skipped and canonical_task is not None and all(item["passed"] for item in observations))
        summary = {"planned_cases": len(corpus["cases"]), "evaluated_cases": len(observations), "ready_cases": sum(item["status"] == "ready" for item in observations), "nonready_cases": sum(item["status"] != "ready" for item in observations), "passed_cases": sum(item["passed"] for item in observations), "first_failed_case": first_failed, "skipped_case_ids": skipped, "language_backend": "offline_bounded_grammar_v1", "llm": "not_evaluated", "canonical_task": canonical_task, "case_observations_path": (output / "case-observations.json").relative_to(ROOT).as_posix(), "replay": {"path": "research/artifacts/EXP-20261008-003-depth-driven-pick-place/motion.gif", "scope": "Existing replay, not newly rendered; valid for successful cases only because all actual trace arrays exactly equal 004/003"}}
        result = {"schema_version": "first-robots/research-result/v1", "run_id": rid, "status": "passed_pending_human_review" if passed else "blocked_pending_human_review", "observations": summary, "review": {"status": "pending_human_review", "adopted": False}}
        record = {"schema_version": "first-robots/experiment-record/v1", "run_id": rid, "kind": "formal_bounded_language_skill_binding", "result": {"path": result_path.relative_to(ROOT).as_posix(), "sha256": sha256_bytes(strict_json_bytes(result))}, "review": {"status": "pending_human_review", "adopted": False}}
        write_json_pair(first_path=record_path, first_content=record, second_path=result_path, second_content=result)
        for path in sorted(output.iterdir()):
            recorder.add_artifact(path)
        recorder.add_artifact(record_path)
        recorder.add_artifact(result_path)
        recorder.add_metric("bounded_instruction_cases_passed", passed, "boolean")
        recorder.complete(passed=passed, criteria="Every predeclared resolution matches; supported instructions complete identical prior motion/perception/binding, nonready requests never dispatch motion or generate a trace; no skipped cases.", note="Finite offline grammar only; no LLM/agent, general language, live vision or hardware claim. Null seed deterministic exception documented in plan. One canonical trace, no duplicate replay.")
    print(json.dumps({"run_id": rid, "status": result["status"], **{key: summary[key] for key in ("planned_cases", "evaluated_cases", "ready_cases", "nonready_cases", "passed_cases", "first_failed_case", "skipped_case_ids", "language_backend")}}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
