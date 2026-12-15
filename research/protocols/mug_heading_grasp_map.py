"""032: heading-to-grasp feasibility map on the tray task, using the optional continuous heading estimate.

Research-side only. The product session still accepts only 0/90/180. For each frozen mug heading the
paired depth is captured with a tray, the continuous estimator gives heading, mug centre and tray, then
handle and body grasps are previewed with targets bound to the estimate. A combination that passes the
preview is executed with the physical mug at its true pose and the tray at its true place. No model call.
"""
import copy
import math
from pathlib import Path

import mujoco
import numpy as np

from first_robots import grasping, mug, tray
from first_robots.mug_session import placed
from first_robots.mug_vision import CAMERAS, capture_mug_depth, estimate_handle_heading, estimate_mug
from research.protocols.mug_heading import handle_max_y, settled_truth, wrap
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

PARTS = ("handle", "body")
LABEL = {"handle": "杯把", "body": "杯身"}  # mug_session.placed takes the Chinese part names


def clearance(yaw, xy, tray_xy):
    """Gap between the handle footprint and the near tray wall along Y, for either tray side."""
    if tray_xy[1] > xy[1]:
        return tray_xy[1] - tray.HALF[1] - handle_max_y(yaw, xy)
    return -tray_xy[1] - tray.HALF[1] - handle_max_y(-yaw, (xy[0], -xy[1]))


def side_for(exp, yaw):
    for name in exp["tray_order"]:
        if clearance(yaw, exp["source_xy_m"], exp["trays"][name]) >= exp["tray_handle_clearance_m"]:
            return name
    raise ValueError(f"{yaw}: no frozen tray side clears the handle")


def simulate(base, control_yaw, part, fixture, scene_tray, physical=None):
    """Targets from control_yaw and the fixture; the scene uses the physical pose when given."""
    path = Path(base["model"])
    task = dict(base, tray_xy_m=list(scene_tray), tile=None)
    task = mug.configure(task, control_yaw, part, fixture, model=mujoco.MjModel.from_xml_path(str(path)))
    scene_yaw = control_yaw
    if physical is not None:
        task["cylinder"]["initial_center_world_m"][:2] = physical[0]
        scene_yaw = physical[1]
    model, data = mug.scene(path, task, scene_yaw)
    report, trace = grasping._simulate_scene(model, data, task, lambda m, d: mug.contacts(m, d, part))
    return task, report, trace


def accepted(report, part):
    margin = report.get("tray", {}).get("margin_xy_m")
    return bool(placed(report, LABEL[part]) and margin is not None and min(margin) >= 0)


def landed(report, trace, part):
    return bool(accepted(report, part) and trace["tray_support_force_n"][-1] > 0
                and all(trace[k][-1] == 0 for k in ("floor_support_force_n", "fixed_jaw_force_n", "moving_jaw_force_n")))


def preview(base, fixture_base, est, part):
    """Same slot loop as the session: first passing landing slot, stop when the approach itself fails."""
    trials = []
    for x in est["tray"]["landing_x_m"]:
        fixture = dict(fixture_base, source_xy_m=est["center_xy_m"], destination_xy_m=[x, est["tray"]["center_xy_m"][1]],
                       heading_compensation=True)
        task, report, _ = simulate(base, est["heading_deg"], part, fixture, est["tray"]["center_xy_m"])
        ok = accepted(report, part)
        trials.append(dict(x_m=x, passed=ok, reason=report["reason"],
                           compensation=task.get("heading_compensation"),
                           margin_xy_m=report.get("tray", {}).get("margin_xy_m")))
        if ok:
            return fixture, trials
        if report["reason"].endswith(":descend"):
            break
    return None, trials


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), ROOT / "research/protocols/mug_heading.py", ROOT / CAMERAS,
             ROOT / "config/sim_pick_place.json", ROOT / "config/sim_mug.json",
             ROOT / "research/protocols/mug_revision.py"]
    verified_result(exp["predecessor"], files)
    task = read_json(ROOT / "config/sim_pick_place.json")
    mug_cfg = read_json(ROOT / "config/sim_mug.json")
    params = dict(experiment=exp, task=task, mug=mug_cfg, calibration=read_json(ROOT / CAMERAS))
    names = [f"yaw_{y:g}" for y in exp["yaws"]]
    summary = dict(conditions={}, default_path={}, skipped=list(names))
    with start_run(script, config, params, files, "Heading-to-grasp feasibility map on the tray, preview then execute.") as rec:
        passed = False
        try:
            fixture_base = {k: mug_cfg["fixture"][k] for k in PARTS}
            xy = exp["source_xy_m"]
            for name, yaw in zip(names, exp["yaws"]):
                side = side_for(exp, yaw)
                tray_xy = exp["trays"][side]
                scene = dict(copy.deepcopy(task), tray_xy_m=tray_xy)
                pairs = capture_mug_depth(scene, xy, yaw)
                truth_yaw, truth_xy = settled_truth(scene, xy, yaw)
                est = estimate_handle_heading(pairs, with_tray=True)
                err = wrap(est["heading_deg"] - truth_yaw)
                require(abs(err) <= exp["perception_limit_deg"], f"{name}: perception outside the 031 criterion")
                require(est["tray"]["landing_x_m"], f"{name}: no landing slot in an empty tray")
                row = summary["conditions"][name] = dict(
                    commanded_yaw_deg=yaw, tray_side=side, tray_xy_m=tray_xy, truth_yaw_deg=truth_yaw,
                    heading_deg=est["heading_deg"], heading_error_deg=err,
                    center_error_mm=float(np.linalg.norm(np.subtract(est["center_xy_m"], truth_xy)) * 1000),
                    tray_center_error_mm=float(np.linalg.norm(np.subtract(est["tray"]["center_xy_m"], tray_xy)) * 1000),
                    handle_clearance_mm=clearance(yaw, xy, tray_xy) * 1000, parts={})
                for part in PARTS:
                    fixture, trials = preview(task, fixture_base, est, part)
                    cell = row["parts"][part] = dict(preview_passed=fixture is not None, preview_trials=trials)
                    if fixture is not None:
                        executed, report, trace = simulate(task, est["heading_deg"], part, fixture, tray_xy,
                                                           physical=(xy, yaw))
                        target = executed["placement_region"]["center_world_m"][:2]
                        final = report["final_cylinder_center_world_m"][:2]
                        cell.update(executed=True, execution_passed=landed(report, trace, part),
                                    execution_reason=report["reason"],
                                    placement_error_mm=float(np.linalg.norm(np.subtract(final, target)) * 1000),
                                    wall_margin_mm=float(min(report["tray"]["margin_xy_m"]) * 1000),
                                    final_xy_m=final, target_xy_m=target)
                    else:
                        cell.update(executed=False)
                    print(name, side, part, cell["preview_passed"], cell.get("execution_passed"),
                          round(cell.get("placement_error_mm", float("nan")), 2), flush=True)
                if yaw in exp["default_path_yaws"]:
                    # Default product path: three-way vote and the same targets bound to its output.
                    vote = estimate_mug(pairs, with_tray=True)
                    ref = summary["default_path"][name] = dict(yaw=vote["yaw"], parts={})
                    for part in PARTS:
                        dest = [vote["tray"]["landing_x_m"][0], vote["tray"]["center_xy_m"][1]]
                        fixture = dict(fixture_base, source_xy_m=vote["center_xy_m"], destination_xy_m=dest,
                                       heading_compensation=True)
                        _, report, _ = simulate(task, vote["yaw"], part, fixture, vote["tray"]["center_xy_m"])
                        first = row["parts"][part]["preview_trials"][0]["passed"]
                        ref["parts"][part] = dict(preview_passed=accepted(report, part), reason=report["reason"],
                                                  continuous_first_slot_passed=first)
                        require(accepted(report, part) == first, f"{name}: default path disagrees on {part}")
                summary["skipped"].remove(name)
            rows = summary["conditions"].values()
            cells = [(r, p, r["parts"][p]) for r in rows for p in PARTS]
            summary["statistics"] = dict(
                conditions=len(rows),
                preview_passed={p: [r["commanded_yaw_deg"] for r, q, c in cells if q == p and c["preview_passed"]] for p in PARTS},
                preview_failed={p: {f"{r['commanded_yaw_deg']:g}": c["preview_trials"][-1]["reason"]
                                    for r, q, c in cells if q == p and not c["preview_passed"]} for p in PARTS},
                executed=sum(c["executed"] for _, _, c in cells),
                execution_failed=[f"{r['commanded_yaw_deg']:g}_{p}" for r, p, c in cells if c["executed"] and not c["execution_passed"]],
                no_feasible_grasp=[r["commanded_yaw_deg"] for r in rows if not any(r["parts"][p]["preview_passed"] for p in PARTS)],
                max_heading_error_deg=max(abs(r["heading_error_deg"]) for r in rows),
                max_placement_error_mm={p: max([c["placement_error_mm"] for _, q, c in cells if q == p and c["executed"]], default=None) for p in PARTS},
                min_wall_margin_mm=min([c["wall_margin_mm"] for _, _, c in cells if c["executed"]], default=None))
            summary["h1_preview_execution_consistent"] = not summary["statistics"]["execution_failed"]
            passed = not summary["skipped"]
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            print(summary["error"], summary["skipped"], flush=True)
        finish_run(rec, summary, passed,
                   "Every frozen heading perceived within the 031 criterion and previewed for both grasps; passing previews executed.",
                   note="Deterministic simulation, empty tray, one mug geometry, research-side arbitrary yaw. Pending human review.")
    if not passed:
        raise SystemExit("Review partial evidence, no retries")
