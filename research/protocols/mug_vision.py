"""Evaluate depth observations without exposing scene pose to the estimator."""
from dataclasses import asdict
from pathlib import Path

import numpy as np

from first_robots.mug_vision import CAMERAS, VERSION, capture_mug_depth, estimate_mug
from first_robots.visual_grasping import capture_scene_depth
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def record_frames(pairs, path, rec):
    frames = {}
    for before, after, cal in pairs:
        for key, value in asdict(cal).items():
            frames[cal.frame_id + "_" + key] = value
        frames[cal.frame_id + "_before"] = before.depth_m
        frames[cal.frame_id + "_after"] = after.depth_m
    np.savez_compressed(path, **frames)
    rec.add_artifact(path)
    return path.relative_to(ROOT).as_posix()


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), ROOT / CAMERAS, ROOT / "config/sim_pick_place.json", ROOT / "config/sim_mug.json",
             ROOT / "research/protocols/mug_revision.py"]
    parent, prior = verified_result(exp["predecessor"], files)
    require(not prior["skipped"] and len(prior["conditions"]) == 8, "Incomplete language study")
    task = read_json(ROOT / "config/sim_pick_place.json")
    fixture = read_json(ROOT / "config/sim_mug.json")["fixture"]
    params = dict(experiment=exp, task=task, fixture=fixture, calibration=read_json(ROOT / CAMERAS))
    require(task == parent["execution"]["parameters"]["task"], "Changed physical base")
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    summary = dict(conditions={}, skipped=[t[0] for t in exp["tests"]])
    with start_run(script, config, params, files, "Single empty mug recognition from fixed paired depth.") as rec:
        passed = False
        try:
            out.mkdir(parents=True)
            for name, yaw, dy, reject in exp["tests"]:
                xy = np.array(fixture["source_xy_m"]) + [0, dy]
                if name == "cylinder":
                    observation = dict(params["calibration"], scene_version=VERSION)
                    pairs = capture_scene_depth(Path(task["model"]), task, observation)
                elif name == "one_view":
                    pairs = gold[:1]
                elif name == "empty":
                    pairs = [(a, a, cal) for a, _, cal in gold]
                else:
                    pairs = capture_mug_depth(task, xy.tolist(), yaw)
                if name == "gold":
                    gold = pairs
                row = summary["conditions"][name] = dict(frames=record_frames(pairs, out / (name + ".npz"), rec))
                try:
                    result = estimate_mug(pairs)
                except ValueError as error:
                    row["rejection"] = str(error)
                    require(reject and reject in str(error), "Unexpected observation failure")
                else:
                    row["estimate"] = result
                    distance = float(np.linalg.norm(xy - result["center_xy_m"]))
                    row["offset_to_initial_mm"] = distance * 1000
                    require(not reject and result["yaw"] == yaw and distance < task["cylinder"]["radius_m"],
                            "Unexpected estimate")
                    if name == "shift":
                        origin = summary["conditions"]["gold"]["estimate"]["center_xy_m"]
                        require(result["center_xy_m"][1] > origin[1], "Ignored movement")
                print(name, row.get("rejection", row.get("estimate")), flush=True)
                summary["skipped"].remove(name)
            passed = len(summary["conditions"]) == 9 and not summary["skipped"]
        except Exception as exc:
            summary["error"] = repr(exc)
            print(summary["error"], summary["skipped"])
        rec.add_metric("checked", len(exp["tests"]) - len(summary["skipped"]), "count")
        finish_run(rec, summary, passed, "Check the four observations and the five independent rejections.")
    if not passed:
        raise SystemExit("Review the first contradictory observation")
