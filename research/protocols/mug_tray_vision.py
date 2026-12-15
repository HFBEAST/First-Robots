"""Isolate tray perception from all control and language."""
from pathlib import Path

import numpy as np

from first_robots.mug_vision import CAMERAS, capture_mug_depth, estimate_mug
from first_robots.tray import WALL
from research.protocols.mug_revision import require
from research.protocols.mug_vision import record_frames
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), ROOT / CAMERAS, ROOT / "config/sim_pick_place.json", ROOT / "config/sim_mug.json",
             ROOT / "research/protocols/mug_revision.py", ROOT / "research/protocols/mug_vision.py"]
    parent, prior = verified_result(exp["predecessor"], files)
    task = read_json(ROOT / "config/sim_pick_place.json")
    fixture = read_json(ROOT / "config/sim_mug.json")["fixture"]
    require(not prior["skipped"] and len(prior["confirmations"]) == 3 and
            task == parent["execution"]["parameters"]["task"], "Check 019")
    params = dict(experiment=exp, task=task, fixture=fixture, calibration=read_json(ROOT / CAMERAS))
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    summary = dict(conditions={}, skipped=[t[0] for t in exp["tests"]])
    images, centers = {}, {}
    with start_run(script, config, params, files, "Localize the tray from paired depth before planning.") as rec:
        passed = False
        try:
            out.mkdir(parents=True)
            for name, xy, reject in exp["tests"]:
                if name == "one_view":
                    pairs = images["gold"][:1]
                elif name in ("one_tray_view", "disagree"):
                    other = "missing" if name == "one_tray_view" else "opposite"
                    pairs = [images["gold"][0], images[other][1]]
                else:
                    pairs = capture_mug_depth(dict(task, tray_xy_m=xy), fixture["source_xy_m"], 180)
                images[name] = pairs
                row = summary["conditions"][name] = dict(frames=record_frames(pairs, out / (name + ".npz"), rec))
                try:
                    obs = estimate_mug(pairs, with_tray=True)
                except ValueError as error:
                    row["rejection"] = str(error)
                    require(reject and reject in str(error), "Unexpected refusal")
                else:
                    row["estimate"] = obs
                    require(not reject and obs["yaw"] == 180 and np.linalg.norm(
                        np.subtract(obs["center_xy_m"], fixture["source_xy_m"])) < task["cylinder"]["radius_m"],
                        "Unexpected observation")
                    center = centers[name] = np.array(obs["tray"]["center_xy_m"])
                    row["error_mm"] = float(1000 * np.linalg.norm(center - xy))
                    require(np.all(np.abs(center - xy) < WALL), "Wrong tray")
                    if name == "opposite":
                        require(center[1] < centers["gold"][1], "Y ignored")
                    if name in ("shift", "far"):
                        require((center[0] - centers["opposite"][0]) * (xy[0] - .355) > 0, "X ignored")
                print(name, row.get("error_mm", row.get("rejection")), flush=True)
                summary["skipped"].remove(name)
            passed = len(images) == 9 and len(centers) == 4 and not summary["skipped"]
        except Exception as exc:
            summary["error"] = repr(exc)
            print(summary["error"], summary["skipped"])
        rec.add_metric("checked", len(exp["tests"]) - len(summary["skipped"]), "count")
        finish_run(rec, summary, passed, "Four positions and five independent refusals.")
    if not passed:
        raise SystemExit("Review tray depth evidence")
