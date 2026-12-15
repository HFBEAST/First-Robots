"""034: re-execute three 032 headings to save trajectories for the "turn the mug" demo clip.

Research-side only, no model call. Uses the 032 functions unchanged (perception, tray side rule, preview
loop, execution at the true pose). Every recomputed value must equal the verified 032 row exactly;
any difference stops the run. Trajectories of executed grasps are saved for a derived video.
"""
import copy
import json
from pathlib import Path

import numpy as np

from first_robots.mug_vision import CAMERAS, capture_mug_depth, estimate_handle_heading
from research.protocols.mug_heading import settled_truth, wrap
from research.protocols.mug_heading_grasp_map import PARTS, landed, preview, side_for, simulate
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def same(a, b):
    return json.loads(json.dumps(a)) == json.loads(json.dumps(b))


def run(script, config):
    exp = read_json(config)
    files = [Path(__file__), ROOT / "research/protocols/mug_heading_grasp_map.py", ROOT / "research/protocols/mug_heading.py",
             ROOT / CAMERAS, ROOT / "config/sim_pick_place.json", ROOT / "config/sim_mug.json",
             ROOT / "research/protocols/mug_revision.py"]
    ref_run, ref = verified_result(exp["reference_run"], files)
    ref_exp = ref_run["execution"]["parameters"]["experiment"]
    task = read_json(ROOT / "config/sim_pick_place.json")
    mug_cfg = read_json(ROOT / "config/sim_mug.json")
    params = dict(experiment=exp, reference_experiment=ref_exp, task=task, mug=mug_cfg)
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    names = [f"yaw_{y:g}" for y in exp["demo_yaws"]]
    summary = dict(conditions={}, skipped=list(names))
    with start_run(script, config, params, files, "Re-execute three 032 headings and save trajectories for a demo clip.") as rec:
        passed = False
        try:
            out.mkdir(parents=True)
            fixture_base = {k: mug_cfg["fixture"][k] for k in PARTS}
            xy = ref_exp["source_xy_m"]
            for name, yaw in zip(names, exp["demo_yaws"]):
                old = ref["conditions"][name]
                side = side_for(ref_exp, yaw)
                tray_xy = ref_exp["trays"][side]
                scene = dict(copy.deepcopy(task), tray_xy_m=tray_xy)
                pairs = capture_mug_depth(scene, xy, yaw)
                truth_yaw, _ = settled_truth(scene, xy, yaw)
                est = estimate_handle_heading(pairs, with_tray=True)
                row = summary["conditions"][name] = dict(commanded_yaw_deg=yaw, tray_side=side, tray_xy_m=tray_xy,
                                                         heading_deg=est["heading_deg"],
                                                         heading_error_deg=wrap(est["heading_deg"] - truth_yaw), parts={})
                require(same([side, est["heading_deg"], row["heading_error_deg"]],
                             [old["tray_side"], old["heading_deg"], old["heading_error_deg"]]), f"{name}: perception differs from 032")
                for part in PARTS:
                    fixture, trials = preview(task, fixture_base, est, part)
                    cell = row["parts"][part] = dict(preview_passed=fixture is not None, preview_trials=trials)
                    require(same(cell, {k: old["parts"][part][k] for k in cell}), f"{name}/{part}: preview differs from 032")
                    if fixture is None:
                        continue
                    executed, report, trace = simulate(task, est["heading_deg"], part, fixture, tray_xy, physical=(xy, yaw))
                    target = executed["placement_region"]["center_world_m"][:2]
                    final = report["final_cylinder_center_world_m"][:2]
                    cell.update(execution_passed=landed(report, trace, part),
                                placement_error_mm=float(np.linalg.norm(np.subtract(final, target)) * 1000), final_xy_m=final)
                    require(same([cell["execution_passed"], cell["placement_error_mm"], final],
                                 [old["parts"][part][k] for k in ("execution_passed", "placement_error_mm", "final_xy_m")]),
                            f"{name}/{part}: execution differs from 032")
                    path = out / f"{name}_{part}.npz"
                    np.savez_compressed(path, **trace)
                    rec.add_artifact(path)
                    cell["trace"] = path.relative_to(ROOT).as_posix()
                print(name, side, {p: (c["preview_passed"], c.get("execution_passed")) for p, c in row["parts"].items()}, flush=True)
                summary["skipped"].remove(name)
            summary["matches_032"] = True
            passed = not summary["skipped"]
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            print(summary["error"], summary["skipped"], flush=True)
        finish_run(rec, summary, passed, "Three 032 headings recomputed with identical results; executed trajectories saved.",
                   note="Deterministic simulation, derived demo material, research-side arbitrary yaw. Pending human review.")
    if not passed:
        raise SystemExit("Review partial evidence, no retries")
