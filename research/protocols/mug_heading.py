"""Continuous handle heading from paired depth. Observation only, no motion, no model."""
import copy
import math
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from first_robots import mug, tray
from first_robots.mug_vision import CAMERAS, VERSION, capture_mug_depth, estimate_handle_heading, estimate_mug
from first_robots.visual_grasping import capture_scene_depth
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def settled_truth(task, xy, yaw):
    """Independent re-simulation of the same settle. Research side only, never passed to the estimator."""
    t = copy.deepcopy(task)
    t["cylinder"]["initial_center_world_m"][:2] = xy
    model, data = mug.scene(t["model"], t, yaw)
    for _ in range(int(np.ceil(t["fixture_settle_s"] / model.opt.timestep))):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    w, _, _, z = data.body("task_cylinder").xquat
    return float(math.degrees(2 * math.atan2(z, w)) % 360), data.body("task_cylinder").xpos[:2].tolist()


def wrap(angle):
    return float((angle + 180) % 360 - 180)


def handle_max_y(yaw, xy):
    """Footprint of handle grip and links in world Y. Used to freeze which tray angles are placeable."""
    t = math.radians(yaw)
    corners = [(x, y) for x in (.058, .076) for y in (-.014, .014)] + [(x, y) for x in (.033, .067) for y in (-.007, .007)]
    return max(xy[1] + math.sin(t) * x + math.cos(t) * y for x, y in corners)


def save_frames(pairs, path, rec):
    frames = {}
    for before, after, cal in pairs:
        for key, value in asdict(cal).items():
            frames[cal.frame_id + "_" + key] = value
        frames[cal.frame_id + "_before"] = before.depth_m
        frames[cal.frame_id + "_after"] = after.depth_m
    np.savez_compressed(path, **frames)
    rec.add_artifact(path)
    return path.relative_to(ROOT).as_posix()


def conditions(exp):
    for group in exp["groups"]:
        for yaw in group["yaws"]:
            yield f"{group['name']}_{yaw:g}", group, yaw


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), ROOT / CAMERAS, ROOT / "config/sim_pick_place.json", ROOT / "config/sim_mug.json",
             ROOT / "research/protocols/mug_revision.py"]
    verified_result(exp["predecessor"], files)
    task = read_json(ROOT / "config/sim_pick_place.json")
    params = dict(experiment=exp, task=task, calibration=read_json(ROOT / CAMERAS))
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    names = [n for n, _, _ in conditions(exp)] + [n for n, _ in exp["negatives"]]
    summary = dict(conditions={}, negatives={}, skipped=list(names))
    limit = exp["error_limit_deg"]
    with start_run(script, config, params, files, "Continuous handle heading from fixed paired depth, observation only.") as rec:
        passed = False
        try:
            out.mkdir(parents=True)
            gold = None
            for name, group, yaw in conditions(exp):
                t = copy.deepcopy(task)
                xy = group["source_xy_m"]
                if group.get("tray_xy_m"):
                    t["tray_xy_m"] = group["tray_xy_m"]
                    clearance = group["tray_xy_m"][1] - tray.HALF[1] - handle_max_y(yaw, xy)
                    require(clearance >= exp["tray_handle_clearance_m"], f"{name}: frozen tray angle overlaps")
                pairs = capture_mug_depth(t, xy, yaw)
                truth_yaw, truth_xy = settled_truth(t, xy, yaw)
                est = estimate_handle_heading(pairs, with_tray=bool(group.get("tray_xy_m")))
                try:
                    default = estimate_mug(pairs, with_tray=bool(group.get("tray_xy_m")))["yaw"]
                except ValueError as error:
                    default = "rejected: " + str(error)
                err = wrap(est["heading_deg"] - truth_yaw)
                row = summary["conditions"][name] = dict(
                    group=group["name"], commanded_yaw_deg=yaw, truth_yaw_deg=truth_yaw, truth_xy_m=truth_xy,
                    heading_deg=est["heading_deg"], error_deg=err, error_vs_commanded_deg=wrap(est["heading_deg"] - yaw),
                    camera_disagreement_deg=est["camera_disagreement_deg"],
                    per_camera_error_deg={k: wrap(v["heading_deg"] - truth_yaw) for k, v in est["cameras"].items()},
                    handle_top_points={k: v["handle_top"] for k, v in est["cameras"].items()},
                    center_error_mm=float(np.linalg.norm(np.subtract(est["center_xy_m"], truth_xy)) * 1000),
                    default_vote=default, within_limit=abs(err) <= limit)
                if "tray" in est:
                    row["tray_center_xy_m"] = est["tray"]["center_xy_m"]
                supported = yaw in (0, 90, 180)
                require(default == yaw if supported else isinstance(default, str), f"{name}: default vote changed")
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
                    summary["negatives"][name] = dict(unexpected_estimate=est)
                    require(False, f"{name}: estimator guessed")
                print(name, summary["negatives"][name], flush=True)
                summary["skipped"].remove(name)
            rows = list(summary["conditions"].values())
            errors = np.abs([r["error_deg"] for r in rows])
            summary["statistics"] = dict(
                count=len(rows), max_abs_error_deg=float(errors.max()), mean_abs_error_deg=float(errors.mean()),
                max_camera_disagreement_deg=max(r["camera_disagreement_deg"] for r in rows),
                max_center_error_mm=max(r["center_error_mm"] for r in rows),
                over_limit=[n for n, r in summary["conditions"].items() if not r["within_limit"]],
                default_accepted=sorted({r["commanded_yaw_deg"] for r in rows if not isinstance(r["default_vote"], str)}),
                by_group={g["name"]: float(max(abs(r["error_deg"]) for r in rows if r["group"] == g["name"]))
                          for g in exp["groups"]})
            summary["research_criterion_met"] = not summary["statistics"]["over_limit"]
            passed = not summary["skipped"]
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            print(summary["error"], summary["skipped"], flush=True)
        finish_run(rec, summary, passed,
                   "Every frozen condition estimated, every negative rejected, default vote unchanged; error limit reported.",
                   note="Deterministic simulation, noise-free virtual depth, one mug geometry. Pending human review.")
    if not passed:
        raise SystemExit("Review partial evidence, no retries")
