"""044–045: search one component of the grasp offset after both default previews fail."""
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from first_robots.mug_vision import CAMERAS, capture_mug_depth, estimate_handle_heading
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_heading import settled_truth, wrap
from research.protocols.mug_heading_grasp_map import PARTS, accepted, landed, side_for, simulate
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def candidate(styles, est, part, delta_mm, axis=0):
    """Single-axis displacement from the standard part target. No fixture truth or labels."""
    fixture = dict(deepcopy(styles), source_xy_m=est["center_xy_m"],
                   destination_xy_m=[est["tray"]["landing_x_m"][0], est["tray"]["center_xy_m"][1]],
                   heading_compensation=True)
    fixture[part]["xy_offset_m"][axis] += delta_mm / 1000
    return fixture


def search(base, styles, est, offsets, attempts, *, both=False, axis=0):
    selected = None
    for delta in offsets:
        dx, dy = (delta, 0) if axis == 0 else (0, delta)
        for part in PARTS:
            fixture = candidate(styles, est, part, delta, axis)
            task, report, _ = simulate(base, est["heading_deg"], part, fixture, est["tray"]["center_xy_m"])
            require(report["reason"].split(":")[0] not in ("nonfinite_simulation_state", "simulator_warning"),
                    report["reason"])
            site = task["grasp_site_world_m"]
            ok = accepted(report, part)
            phases = report["phase_checkpoints"]
            attempts.append(dict(part=part, dx_mm=dx, dy_mm=dy, site_m=site, passed=ok, reason=report["reason"],
                                 blocking=phases[-1].get("blocking_contacts", []) if phases else []))
            if ok:
                selected = (part, dx, dy, fixture)
                if not both:
                    return selected
    return selected


def execute(base, est, choice, xy, yaw, tray_xy):
    part, dx, dy, fixture = choice
    task, report, trace = simulate(base, est["heading_deg"], part, fixture, tray_xy, physical=(xy, yaw))
    final = report["final_cylinder_center_world_m"][:2]
    target = task["placement_region"]["center_world_m"][:2]
    return dict(part=part, dx_mm=dx, dy_mm=dy, passed=landed(report, trace, part), reason=report["reason"],
                site_m=task["grasp_site_world_m"], final_xy_m=final, target_xy_m=target,
                error_mm=float(1000 * np.linalg.norm(np.subtract(final, target))),
                margin_xy_m=report.get("tray", {}).get("margin_xy_m"),
                checkpoints=report["phase_checkpoints"],
                final_forces_n={k: float(v[-1]) for k, v in trace.items() if k.endswith("_force_n")})


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / CAMERAS, ROOT / "config/sim_pick_place.json", ROOT / "config/sim_mug.json",
             ROOT / "research/handoff.json"]
    files += [ROOT / f"research/protocols/{name}.py" for name in
              ("mug_heading", "mug_heading_grasp_map", "mug", "mug_revision", "check_handoff")]
    _, previous = verified_result(exp["predecessor"], files)
    axis = int("y_offsets_mm" in exp)
    offsets = exp["y_offsets_mm" if axis else "x_offsets_mm"]
    if axis:
        require(not previous["statistics"]["recovered"] and len(previous["statistics"]["no_plan"]) == 13,
                "Expected 044 negative control")
    manifest, ref = verified_result(exp["benchmark"], files)
    prior = manifest["execution"]["parameters"]
    grid = prior["experiment"]
    base = read_json(ROOT / "config/sim_pick_place.json")
    mug = read_json(ROOT / "config/sim_mug.json")
    require(base == prior["task"] and mug == prior["mug"] and read_json(ROOT / CAMERAS) == prior["calibration"],
            "032 fixture or calibration changed")
    styles = {k: mug["fixture"][k] for k in PARTS}
    xy = grid["source_xy_m"]
    yaws = exp["golden_yaws"] + [y for y in grid["yaws"] if y not in exp["golden_yaws"]]
    require(sorted(yaws) == list(range(0, 360, 15)), "Unexpected heading grid")
    params = dict(experiment=exp, task=base, mug=mug, grid=grid, calibration=prior["calibration"])
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    rows, observed = {}, {}
    summary = dict(conditions=rows, baseline_remaining=yaws.copy(), search_remaining=None)
    with start_run(script, config, params, files, "Can a bounded single-axis offset search recover complete tray placements?") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        out.mkdir(parents=True)
        progress = out / "progress.jsonl"

        def save(stage, yaw, row):
            with progress.open("a", encoding="utf8", newline="\n") as stream:
                print(json.dumps(dict(stage=stage, yaw=yaw, row=row), allow_nan=False), file=stream)
            print(stage, yaw, row["outcome"], len(row.get("search", [])), flush=True)

        passed = False
        try:
            for yaw in yaws:
                key = f"yaw_{yaw}"
                old = ref["conditions"][key]
                tray_xy = grid["trays"][side_for(grid, yaw)]
                scene = dict(deepcopy(base), tray_xy_m=tray_xy)
                pairs = capture_mug_depth(scene, xy, yaw)
                truth, _ = settled_truth(scene, xy, yaw)
                est = observed[yaw] = estimate_handle_heading(pairs, with_tray=True)
                row = rows[key] = dict(heading_deg=est["heading_deg"], center_xy_m=est["center_xy_m"],
                                       tray_est_xy_m=est["tray"]["center_xy_m"], tray_xy_m=tray_xy, baseline=[])
                require(abs(wrap(est["heading_deg"] - truth)) <= grid["perception_limit_deg"]
                        and len(est["tray"]["landing_x_m"]) == 1 and tray_xy == old["tray_xy_m"], key + " scene")
                if axis:
                    require(all(previous["conditions"][key][k] == v for k, v in row.items() if k != "baseline"),
                            key + " observations differ from 044")
                chosen = search(base, styles, est, [0], row["baseline"], both=True)
                for a in row["baseline"]:
                    trial = old["parts"][a["part"]]["preview_trials"][0]
                    require((a["passed"], a["reason"]) == (trial["passed"], trial["reason"]), key + " preview")
                if chosen:
                    result = row["execution"] = execute(base, est, chosen, xy, yaw, tray_xy)
                    require(result["passed"] and old["parts"][chosen[0]]["execution_passed"], key + " execution")
                row["outcome"] = "retained" if chosen else "blocked"
                summary["baseline_remaining"].remove(yaw)
                save("baseline", yaw, row)
            blocked = [y for y in yaws if rows[f"yaw_{y}"]["outcome"] == "blocked"]
            require(sorted(blocked) == ref["statistics"]["no_feasible_grasp"] and len(blocked) == 13, "Baseline drift")
            summary["search_remaining"] = blocked.copy()
            for yaw in blocked:
                row = rows[f"yaw_{yaw}"]
                est = observed[yaw]
                row["search"] = []
                start = perf_counter()
                choice = search(base, styles, est, offsets, row["search"], axis=axis)
                row["search_s"] = perf_counter() - start
                expected = [(dx, p) for dx in offsets for p in PARTS]
                require([(a["dy_mm" if axis else "dx_mm"], a["part"]) for a in row["search"]] ==
                        expected[:len(row["search"])] and (choice or len(row["search"]) == len(expected)), "Order")
                for a in row["search"]:
                    original = next(b["site_m"] for b in row["baseline"] if b["part"] == a["part"])
                    require(np.allclose(np.subtract(a["site_m"], original), [a["dx_mm"]/1000, a["dy_mm"]/1000, 0],
                                        rtol=0, atol=1e-12), "Unintended grasp target change")
                row["outcome"] = "no_plan"
                if choice:
                    result = row["execution"] = execute(base, est, choice, xy, yaw, row["tray_xy_m"])
                    require(result["site_m"] == row["search"][-1]["site_m"], "Changed target")
                    require(result["reason"].split(":")[0] not in ("nonfinite_simulation_state", "simulator_warning"),
                            result["reason"])
                    row["outcome"] = "recovered" if result["passed"] else "execution_failed"
                summary["search_remaining"].remove(yaw)
                save("search", yaw, row)
            stats = summary["statistics"] = {tag: sorted(y for y in yaws if rows[f"yaw_{y}"]["outcome"] == tag)
                                            for tag in ("retained", "recovered", "execution_failed", "no_plan")}
            rec.add_metric("recovered", len(stats["recovered"]), "count")
            passed = sum(map(len, stats.values())) == len(yaws)
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            print(summary["error"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        finish_run(rec, summary, passed, "Reproduced 032, all paired outcomes recorded, including negative results.",
                   note="Deterministic simulation, null seed. Single axis search, pending human review.")
    if not passed:
        raise SystemExit("Review partial evidence, do not repeat this ID.")
