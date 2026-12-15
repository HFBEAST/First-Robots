"""031: continuous handle heading re-test with the default gate compared against the pre-change source.

Observation only, no motion, no model. Same conditions and criterion as 028 except the corrected gate:
the refactored estimate_mug must give field-by-field identical output to estimate_mug from the frozen
reference commit, on the same depth frames.
"""
import copy
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np

from first_robots import tray
from first_robots.mug_vision import CAMERAS, VERSION, capture_mug_depth, estimate_handle_heading, estimate_mug
from first_robots.visual_grasping import capture_scene_depth
from research.protocols.mug_heading import conditions, handle_max_y, save_frames, settled_truth, wrap
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def load_reference(exp, out):
    """Load estimate_mug from the frozen reference commit as an isolated module, after checking its hash."""
    ref = exp["reference"]
    source = subprocess.run(["git", "-C", str(ROOT), "show", f"{ref['commit']}:{ref['path']}"],
                            capture_output=True, check=True).stdout
    require("sha256:" + hashlib.sha256(source).hexdigest() == ref["sha256"], "reference source hash mismatch")
    path = out / "reference_mug_vision.py"
    path.write_bytes(source)
    spec = importlib.util.spec_from_file_location("first_robots.mug_vision_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, path


def plain(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def call(function, pairs, with_tray):
    try:
        return plain(function(pairs, with_tray=with_tray))
    except ValueError as error:
        return {"rejected": str(error)}


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), ROOT / "research/protocols/mug_heading.py", ROOT / CAMERAS,
             ROOT / "config/sim_pick_place.json", ROOT / "config/sim_mug.json",
             ROOT / "research/protocols/mug_revision.py"]
    verified_result(exp["predecessor"], files)
    task = read_json(ROOT / "config/sim_pick_place.json")
    params = dict(experiment=exp, task=task, calibration=read_json(ROOT / CAMERAS))
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    names = [n for n, _, _ in conditions(exp)] + [n for n, _ in exp["negatives"]]
    summary = dict(conditions={}, negatives={}, skipped=list(names))
    limit = exp["error_limit_deg"]
    with start_run(script, config, params, files, "Continuous handle heading re-test, default compared with frozen source.") as rec:
        passed = False
        try:
            out.mkdir(parents=True)
            reference, ref_path = load_reference(exp, out)
            rec.add_artifact(ref_path)
            gold = None
            for name, group, yaw in conditions(exp):
                t = copy.deepcopy(task)
                xy = group["source_xy_m"]
                with_tray = bool(group.get("tray_xy_m"))
                if with_tray:
                    t["tray_xy_m"] = group["tray_xy_m"]
                    clearance = group["tray_xy_m"][1] - tray.HALF[1] - handle_max_y(yaw, xy)
                    require(clearance >= exp["tray_handle_clearance_m"], f"{name}: frozen tray angle overlaps")
                pairs = capture_mug_depth(t, xy, yaw)
                truth_yaw, truth_xy = settled_truth(t, xy, yaw)
                current = call(estimate_mug, pairs, with_tray)
                frozen = call(reference.estimate_mug, pairs, with_tray)
                same = current == frozen
                default = current.get("yaw", "rejected: " + current.get("rejected", ""))
                est = estimate_handle_heading(pairs, with_tray=with_tray)
                err = wrap(est["heading_deg"] - truth_yaw)
                row = summary["conditions"][name] = dict(
                    group=group["name"], commanded_yaw_deg=yaw, truth_yaw_deg=truth_yaw, truth_xy_m=truth_xy,
                    heading_deg=est["heading_deg"], error_deg=err, error_vs_commanded_deg=wrap(est["heading_deg"] - yaw),
                    camera_disagreement_deg=est["camera_disagreement_deg"],
                    per_camera_error_deg={k: wrap(v["heading_deg"] - truth_yaw) for k, v in est["cameras"].items()},
                    handle_top_points={k: v["handle_top"] for k, v in est["cameras"].items()},
                    center_error_mm=float(np.linalg.norm(np.subtract(est["center_xy_m"], truth_xy)) * 1000),
                    default_vote=default, default_matches_reference=same, within_limit=abs(err) <= limit)
                if "tray" in est:
                    row["tray_center_xy_m"] = est["tray"]["center_xy_m"]
                require(same, f"{name}: default estimate_mug differs from reference source")
                if name in exp["saved_frames"]:
                    row["frames"] = save_frames(pairs, out / f"{name}.npz", rec)
                if name == exp["gold"]:
                    gold = pairs
                print(name, round(err, 3), round(est["camera_disagreement_deg"], 2), default, flush=True)
                summary["skipped"].remove(name)
            for name, kind in exp["negatives"]:
                if kind == "cylinder":
                    pairs = capture_scene_depth(Path(task["model"]), task, dict(params["calibration"], scene_version=VERSION))
                elif kind == "one_view":
                    pairs = gold[:1]
                elif kind == "empty":
                    pairs = [(a, a, cal) for a, _, cal in gold]
                else:
                    raise ValueError("Unknown negative control")
                try:
                    est = estimate_handle_heading(pairs)
                except ValueError as error:
                    summary["negatives"][name] = dict(rejection=str(error))
                else:
                    summary["negatives"][name] = dict(unexpected_estimate=plain(est))
                    require(False, f"{name}: estimator guessed")
                print(name, summary["negatives"][name], flush=True)
                summary["skipped"].remove(name)
            rows = list(summary["conditions"].values())
            errors = np.abs([r["error_deg"] for r in rows])
            unseen = [n for n, r in summary["conditions"].items() if r["group"].startswith("offgrid")]
            summary["statistics"] = dict(
                count=len(rows), max_abs_error_deg=float(errors.max()), mean_abs_error_deg=float(errors.mean()),
                max_camera_disagreement_deg=max(r["camera_disagreement_deg"] for r in rows),
                max_per_camera_abs_error_deg=max(abs(e) for r in rows for e in r["per_camera_error_deg"].values()),
                max_center_error_mm=max(r["center_error_mm"] for r in rows),
                unseen_max_abs_error_deg=float(max(abs(summary["conditions"][n]["error_deg"]) for n in unseen)),
                over_limit=[n for n, r in summary["conditions"].items() if not r["within_limit"]],
                default_accepted={n: r["default_vote"] for n, r in summary["conditions"].items()
                                  if not isinstance(r["default_vote"], str)},
                by_group={g["name"]: float(max(abs(r["error_deg"]) for r in rows if r["group"] == g["name"]))
                          for g in exp["groups"]})
            summary["research_criterion_met"] = not summary["statistics"]["over_limit"]
            passed = not summary["skipped"]
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            print(summary["error"], summary["skipped"], flush=True)
        finish_run(rec, summary, passed,
                   "Every frozen condition estimated, every negative rejected, default identical to frozen source; error limit reported.",
                   note="Deterministic simulation, noise-free virtual depth, one mug geometry. Pending human review.")
    if not passed:
        raise SystemExit("Review partial evidence, no retries")
