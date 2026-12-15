"""Measure a known tile and validate proposed footprints without invoking control."""
from pathlib import Path

import numpy as np

from first_robots.mug_vision import capture_mug_depth, estimate_mug
from research.protocols.mug_revision import require
from research.protocols.mug_tray_dialogue import inputs
from research.protocols.mug_vision import record_frames
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def run(script, config):
    exp = read_json(config)
    files = inputs(__file__) + [ROOT / "research/protocols/mug_tray_dialogue.py", ROOT / "research/protocols/mug_vision.py"]
    parent, prior = verified_result(exp["predecessor"], files)
    require(not prior["skipped"] and not prior["mismatches"], "Check 023")
    previous = parent["execution"]["parameters"]
    center = previous["scenes"]["gold"]
    params = dict(experiment=exp, task=previous["task"], center=center)
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    summary = dict(conditions={}, skipped=[t[0] for t in exp["tests"]])
    images = {}
    with start_run(script, config, params, files, "Identify available space on a simulated occupied tray.") as rec:
        passed = False
        try:
            out.mkdir(parents=True)
            for name, yaw, tile, expected in exp["tests"]:
                if name in ("conflict", "single"):
                    pairs = [images["left"][0], images["right" if name == "conflict" else "empty"][1]]
                else:
                    task = dict(params["task"], tray_xy_m=center, tile=tile)
                    pairs = capture_mug_depth(task, [.355, 0], yaw)
                images[name] = pairs
                row = summary["conditions"][name] = dict(frames=record_frames(pairs, out / (name + ".npz"), rec))
                try:
                    obs = estimate_mug(pairs, with_tray=True)
                except ValueError as error:
                    row["rejection"] = str(error)
                    require(name in ("conflict", "single") and expected in str(error), "Unexpected refusal")
                else:
                    row["estimate"] = obs
                    tray = obs["tray"]
                    x, y = tray["center_xy_m"]
                    slots = tray["landing_x_m"]
                    require(obs["yaw"] == yaw and np.linalg.norm(np.subtract(center, [x,y])) < .005
                            and name not in ("single", "conflict"), "Wrong observation")
                    if tile:
                        require(abs(tray["tile"][0]-tile[0]) < .005 and tray["tile"][1] == tile[1], "Wrong tile")
                        require(bool(slots) == (expected != "none"), "Wrong vacancy")
                        for pos in slots:
                            require((pos > center[0]) == (expected == "right") and abs(pos-tile[0]) > .075
                                    and abs(pos-center[0]) < .065 and abs(y-center[1]) < .036, "Footprint overlaps")
                    else:
                        require(tray["tile"] is None and slots == [x], "Empty baseline")
                summary["skipped"].remove(name)
                print(name, row.get("rejection", row.get("estimate", {}).get("tray", {}).get("landing_x_m")), flush=True)
            passed = len(images) == 8 and not summary["skipped"]
        except Exception as error:
            summary["error"] = repr(error)
            print(summary["error"], summary["skipped"])
        rec.add_metric("checked", len(images)-int("error" in summary), "count")
        finish_run(rec, summary, passed, "Valid measured footprints, no slot in the middle and two conflicting observations.")
    if not passed:
        raise SystemExit("Inspect perception before planning")
