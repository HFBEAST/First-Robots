"""Fresh-process replay check for the single predeclared contact candidate."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import numpy as np
from PIL import Image
from experiment_management.run import sha256_bytes
from first_robots.feedback import instruction_feedback
from first_robots.grasping import render_pick_place_replay
from first_robots.visual_grasping import simulate_scene_instruction
from research.protocols.pick_place_evidence import finish_run, read_json, start_run, verified_result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    config = ROOT / parser.parse_args().config
    experiment = read_json(config)
    inputs = [ROOT / experiment["trajectory"]]
    baseline, observations = verified_result(experiment["predecessor"], inputs)
    prior, = observations["conditions"]
    if not prior["passed"] or not prior["task"]["completed"] or observations["skipped_condition_ids"]:
        raise ValueError("Expected a completed candidate with no skips")
    hashes = {r["path"]: r["sha256"] for r in baseline["artifacts"]}
    if sha256_bytes(inputs[0].read_bytes()) != hashes[experiment["trajectory"]]:
        raise ValueError("Predecessor trajectory changed")
    for item in baseline["inputs"]:
        if item["path"].startswith(("assets/", "src/", "config/")) and sha256_bytes((ROOT / item["path"]).read_bytes()) != item["sha256"]:
            raise ValueError("Frozen input changed: " + item["path"])
    if (baseline["runtime"]["python"] != sys.version.split()[0]
            or any(importlib.metadata.version(k) != v for k, v in baseline["runtime"]["packages"].items())):
        raise ValueError("Simulation environment differs from predecessor")
    params = baseline["execution"]["parameters"]
    params["instruction"] = params["experiment"]["instruction"]
    params["experiment"] = experiment
    task = params["task"]
    model = ROOT / task["model"]
    output = ROOT / "research/artifacts" / experiment["experiment_id"]
    with start_run(Path(__file__), config, params, inputs, "Repeat the X290 75 mm contact case in a fresh process.") as recorder:
        recorder.manifest["runtime"]["packages"]["Pillow"] = importlib.metadata.version("Pillow")
        report, trace = simulate_scene_instruction(params["instruction"], params["grounding"], model, task,
                                                    params["observation"], params["binding"])
        feedback = instruction_feedback(report)
        with np.load(inputs[0], allow_pickle=False) as stored:
            equal = {k: k in trace and trace[k].dtype == stored[k].dtype and np.array_equal(trace[k], stored[k]) for k in stored.files}
        checks = {"task_report": report == prior["task"], "feedback": feedback == prior["feedback"],
                  "all_ten_arrays": len(equal) == 10 and set(equal) == set(trace) and all(equal.values())}
        passed = all(checks.values())
        summary = {"checks": checks, "trace_arrays_equal": equal, "feedback": feedback}
        output.mkdir(parents=True)
        if passed:
            lift = next(c for c in report["phase_checkpoints"] if c["phase"] == "lift")
            summary.update({
                "lift_bottom_mm": lift["cylinder_bottom_z_m"] * 1000,
                "distance_to_b_mm": report["evaluation_only_radial_error_to_b_m"] * 1000,
                "peak_jaw_forces_n": [float(trace[key].max()) for key in ("fixed_jaw_force_n", "moving_jaw_force_n")],
                "minimum_wrist_rad": float(trace["qpos"][:, 3].min()),
                "states": len(trace["qpos"]), "simulated_s": float(trace["time_s"][-1]),
            })
            frames = [Image.fromarray(frame) for frame in render_pick_place_replay(model, task, trace, frame_stride=experiment["frame_stride"])]
            artifact = output / "motion.gif"
            frames[0].save(artifact, save_all=True, append_images=frames[1:], duration=experiment["duration_ms"], loop=0)
            summary["rendered_frames"] = len(frames)
        else:
            summary["task"] = report
            artifact = output / "different-trajectory.npz"
            np.savez_compressed(artifact, **trace)
        recorder.add_artifact(artifact)
        recorder.add_metric("identical_arrays", sum(equal.values()), "count")
        finish_run(recorder, summary, passed, "Full task, feedback and ten trajectory arrays exactly equal to 003.")
    print(json.dumps(summary["checks"]))
    if not passed:
        raise SystemExit("Fresh process result differs from 003")


if __name__ == "__main__":
    main()
