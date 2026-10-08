"""Record the fixed frozen-depth-to-contact chain or its independent process repeat."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import sys
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import mujoco
import numpy as np
from PIL import Image, ImageDraw
from experiment_management.run import RunRecorder, sha256_bytes, strict_json_bytes, write_json_pair
from first_robots.depth import CameraCalibration, DepthFrame
from first_robots.grasping import render_pick_place_replay
from first_robots.perception import estimate_upright_cylinder
from first_robots.visual_grasping import configuration_from_estimated_center, simulate_depth_pick_place


def input_file(path: Path) -> dict:
    return {"kind": "frozen_input", "path": path.relative_to(ROOT).as_posix(), "sha256": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    experiment_path = ROOT / parser.parse_args().config
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    task_path, binding_path = (ROOT / experiment[name] for name in ("runtime_configuration", "binding_configuration"))
    task, binding = (json.loads(path.read_text(encoding="utf-8")) for path in (task_path, binding_path))
    predecessor_path = ROOT / experiment["predecessor"]
    predecessor = json.loads(predecessor_path.read_text(encoding="utf-8"))
    baseline_path = ROOT / experiment["contact_baseline_result"]
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if predecessor["status"] != "passed_pending_human_review" or not predecessor["observations"]["reference_prerequisite_valid"] or not predecessor["observations"]["repeat_computation_identical"] or not predecessor["observations"]["empty_control_rejected"] or baseline["status"] != "passed_pending_human_review" or not baseline["observations"][0]["repeat_trace_comparison"]["identical"]:
        raise RuntimeError("Perception or contact-task prerequisite has not passed")
    repeat_result = None
    if experiment.get("repeat_reference"):
        repeat_result = json.loads((ROOT / experiment["repeat_reference"]).read_text(encoding="utf-8"))
        if repeat_result["status"] != "passed_pending_human_review":
            raise RuntimeError("First depth-driven execution must pass before repeating")
    current_root, reference_root = ROOT / experiment["current_artifacts"], ROOT / experiment["reference_artifacts"]
    rid = experiment["experiment_id"]
    output = ROOT / "research/artifacts" / rid
    result_path, record_path = ROOT / "research/reports" / f"{rid}.result.json", ROOT / "research/experiments" / f"{rid}.execution.record.json"
    if any(path.exists() for path in (output, result_path, record_path, ROOT / "research/runs" / f"{rid}.json")):
        raise FileExistsError("Refusing to overwrite depth-driven execution evidence")
    model_path = ROOT / task["model"]
    inputs = [input_file(path) for path in (experiment_path, task_path, binding_path, ROOT / experiment["plan"], predecessor_path, baseline_path, ROOT / experiment["contact_baseline_trajectory"], current_root / "settled-state.npz", Path(__file__), ROOT / "requirements-simulation.txt")]
    inputs.extend(input_file(ROOT / path) for path in ("src/first_robots/visual_grasping.py", "src/first_robots/perception.py", "src/first_robots/depth.py", "src/first_robots/grasping.py", "src/first_robots/simulation.py", "tests/test_visual_grasping.py"))
    if repeat_result is not None:
        inputs.extend(input_file(ROOT / experiment[name]) for name in ("repeat_reference", "repeat_trajectory"))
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
    inputs.extend(input_file(path) for path in sorted(model_path.parent.rglob("*")) if path.is_file())
    timestep = mujoco.MjModel.from_xml_path(str(model_path)).opt.timestep
    snapshot_index = int(np.ceil(task["fixture_settle_s"] / timestep))
    with np.load(current_root / "settled-state.npz", allow_pickle=False) as state, np.load(ROOT / experiment["contact_baseline_trajectory"], allow_pickle=False) as prior_trace:
        snapshot_qpos, snapshot_qvel = state["qpos"].copy(), state["qvel"].copy()
        baseline_state_matches = bool(np.array_equal(prior_trace["qpos"][snapshot_index], snapshot_qpos) and np.array_equal(prior_trace["qvel"][snapshot_index], snapshot_qvel))
    if not baseline_state_matches:
        raise RuntimeError("Observation fixture does not match the validated control fixture; motion not attempted")
    before_motion_estimate = estimate_upright_cylinder(pairs, task["cylinder"]["half_height_m"], binding["support_plane_z_m"])
    if before_motion_estimate != predecessor["observations"]["estimate"]:
        raise RuntimeError("Recomputed perception differs from prerequisite; motion not attempted")
    with RunRecorder(run_id=rid, objective="Verify the frozen dual-depth estimate drives the original gated contact task, without true-position correction.", script=Path(__file__), repo_root=ROOT, output_root=ROOT / "research/runs", parameters={"task": task, "binding": binding, "experiment": experiment}, random_seed=None, inputs=inputs, baseline={"kind": "validated_perception_and_contact", "reference": predecessor["run_id"]}, level="formal") as recorder:
        recorder.manifest["runtime"]["packages"] = {name: importlib.metadata.version(name) for name in ("mujoco", "numpy", "Pillow", "experiment-management")}
        output.mkdir(parents=True)
        report, trace = simulate_depth_pick_place(model_path, task, pairs, binding)
        candidate = configuration_from_estimated_center(task, report["perception"]["fit"]["center_world_m"], binding["source_site_offsets_m"])
        (output / "effective-task.json").write_bytes(strict_json_bytes(candidate))
        np.savez_compressed(output / "trajectory.npz", **trace)
        changed_keys = [name for name in task if task[name] != candidate[name]]
        source_binding_valid = bool(set(changed_keys) == set(binding["source_site_offsets_m"]) and all(np.array_equal(report["target_binding"]["source_sites_world_m"][name], np.asarray(report["perception"]["fit"]["center_world_m"]) + offset) for name, offset in binding["source_site_offsets_m"].items()))
        state_matches = bool(len(trace["qpos"]) > snapshot_index and np.array_equal(trace["qpos"][snapshot_index], snapshot_qpos) and np.array_equal(trace["qvel"][snapshot_index], snapshot_qvel))
        repeat_comparison = None
        if repeat_result is not None:
            with np.load(ROOT / experiment["repeat_trajectory"], allow_pickle=False) as reference:
                comparisons = {name: bool(name in reference and np.array_equal(values, reference[name])) for name, values in trace.items()}
                repeat_comparison = {"arrays": comparisons, "identical": bool(set(reference.files) == set(trace) and all(comparisons.values())), "perception_identical": report["perception"] == repeat_result["observations"]["task"]["perception"], "binding_identical": report["target_binding"] == repeat_result["observations"]["task"]["target_binding"]}
        report["actual_duration_s"] = float(trace["time_s"][-1])
        report["recorded_states"] = len(trace["time_s"])
        report["maximum_jaw_normal_force_n"] = {name: float(np.max(trace[name])) for name in ("fixed_jaw_force_n", "moving_jaw_force_n")}
        hold_drift = None
        if state_matches:
            settle = next(item for item in report["phase_checkpoints"] if item["phase"] == "fixture_settle")
            hold_drift = (np.asarray(settle["cylinder_center_world_m"]) - trace["cylinder_center_m"][snapshot_index]).tolist()
        observations = {"task": report, "configuration_changed_keys": changed_keys, "source_binding_valid": source_binding_valid, "baseline_snapshot_state_matches": baseline_state_matches, "execution_snapshot_state_matches": state_matches, "snapshot_timestep_index": snapshot_index, "snapshot_to_pregrasp_hold_s": task["motion"]["hold_s"], "hold_center_drift_m_evaluation_only": hold_drift, "perception_matches_predecessor": report["perception"] == before_motion_estimate, "repeat_comparison": repeat_comparison, "wrist_rgb": "not_evaluated", "natural_language": "not_evaluated"}
        passed = bool(report["completed"] and source_binding_valid and state_matches and observations["perception_matches_predecessor"] and (repeat_comparison is None or all(repeat_comparison[key] for key in ("identical", "perception_identical", "binding_identical"))))
        if experiment["render_replay"]:
            stride = 100
            indices = list(range(0, len(trace["qpos"]), stride))
            if indices[-1] != len(trace["qpos"]) - 1:
                indices.append(len(trace["qpos"]) - 1)
            frames = render_pick_place_replay(model_path, candidate, trace, frame_stride=stride)
            images, snapshots = [], {}
            for frame, index in zip(frames, indices):
                image = Image.fromarray(frame)
                phase = str(trace["phase"][index])
                ImageDraw.Draw(image).text((8, 8), f"depth-driven {phase}  t={trace['time_s'][index]:.2f}s", fill="white")
                images.append(image)
                if phase in ("close", "lift", "transfer", "final_settle"):
                    snapshots[phase] = image
            images[0].save(output / "motion.gif", save_all=True, append_images=images[1:], duration=500, loop=0)
            for phase, image in snapshots.items():
                image.save(output / f"phase-{phase}.png")
        result = {"schema_version": "first-robots/research-result/v1", "run_id": rid, "status": "passed_pending_human_review" if passed else "blocked_pending_human_review", "observations": observations, "review": {"status": "pending_human_review", "adopted": False}}
        record = {"schema_version": "first-robots/experiment-record/v1", "run_id": rid, "kind": "formal_frozen_depth_pick_place_repeat" if repeat_result else "formal_frozen_depth_pick_place", "result": {"path": result_path.relative_to(ROOT).as_posix(), "sha256": sha256_bytes(strict_json_bytes(result))}, "review": {"status": "pending_human_review", "adopted": False}}
        write_json_pair(first_path=record_path, first_content=record, second_path=result_path, second_content=result)
        for path in sorted(output.iterdir()):
            recorder.add_artifact(path)
        recorder.add_artifact(record_path)
        recorder.add_artifact(result_path)
        recorder.add_metric("frozen_depth_contact_task_completed", passed, "boolean")
        recorder.complete(passed=passed, criteria="Validated frozen estimate binds only the source targets, observation/control snapshot states agree, original contact/placement gates pass; repeat requires exact trace/perception/binding equality.", note="Snapshot feed-forward only; prior-derived Z, synthetic B containment not point accuracy, no live vision, language or hardware capability. Null seed deterministic exception documented in plan.")
    print(json.dumps({"run_id": rid, "status": result["status"], "reason": report["reason"], "center_error_to_b_m": report["evaluation_only_radial_error_to_b_m"], "changed_keys": changed_keys, "snapshot_state_matches": state_matches, "hold_drift_m": hold_drift, "repeat": repeat_comparison}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
