"""050. Paired holdout on unseen layouts: product precheck versus the 047 ensemble in gripping phases.

The whole 032 layout (mug source and both trays) is translated by fixed shifts, so the relative geometry
is unchanged while arm configurations differ. For every heading the same observation feeds two pipelines:
the product controller, and the research replica with the gripping-phase gate. Both run the default grasps,
then the 044 X and 045 Y searches when no default preview passes, and execute every accepted preview in the
true scene. The replica without a gate must equal the product on every default preview of the new layouts.
"""
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from first_robots.mug_vision import CAMERAS, capture_mug_depth, estimate_handle_heading
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_gated_regrid import ensemble_gate, episode, landed_by, outcome, same_run
from research.protocols.mug_held_prediction import fixture_for
from research.protocols.mug_heading import settled_truth, wrap
from research.protocols.mug_heading_grasp_map import PARTS, side_for
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

GATES = ("product", "ensemble")


def shifted(grid, shift):
    """Translate the source and both trays together. Tray order and clearance rule are unchanged."""
    out = deepcopy(grid)
    out["source_xy_m"] = [float(a + b) for a, b in zip(grid["source_xy_m"], shift)]
    out["trays"] = {k: [float(a + b) for a, b in zip(v, shift)] for k, v in grid["trays"].items()}
    return out


def brief(row):
    """Search attempts keep the decision trail only, to bound the record size."""
    gate = [dict(phase=g["phase"], blocked=g["blocked"]) for g in row.get("gate_log", [])]
    blocking = row["blocking"]
    return dict(part=row["part"], offset_mm=row["offset_mm"], reason=row["reason"], accepted=row["accepted"],
                site_m=row["site_m"], blocking=blocking if isinstance(blocking, dict) else blocking[:1], gate=gate)


def pipeline(base, styles, est, xy, yaw, tray_xy, offsets, gate_for):
    """One heading through one precheck: defaults, then single-axis searches only if no default preview passes."""
    product = gate_for is None

    def run(part, offset, physical=None):
        gate = None if product else gate_for(part)
        scene_tray = tray_xy if physical else est["tray"]["center_xy_m"]
        task, report, trace = episode(base, est, part, fixture_for(styles, est, part, *offset), scene_tray,
                                      physical=physical, gate=gate, product=product)
        return dict(outcome(task, report, trace, part), gate_log=[] if product else gate.log)

    row = dict(default={}, search=None)
    for part in PARTS:
        cell = row["default"][part] = dict(preview=run(part, [0, 0]))
        if cell["preview"]["accepted"]:
            cell["execution"] = run(part, [0, 0], physical=(xy, yaw))
    row["default_landed"] = [p for p in PARTS if row["default"][p].get("execution", {}).get("landed")]
    if any(row["default"][p]["preview"]["accepted"] for p in PARTS):
        return row
    row["search"] = {}
    for name, (axis, values) in offsets.items():
        attempts, start, choice = [], perf_counter(), None
        for delta in values:
            offset = [delta, 0] if axis == 0 else [0, delta]
            for part in PARTS:
                result = dict(run(part, offset), part=part, offset_mm=offset)
                attempts.append(brief(result))
                if result["accepted"]:
                    choice = (part, offset)
                    break
            if choice:
                break
        entry = row["search"][name] = dict(attempts=attempts, seconds=perf_counter() - start)
        if choice:
            entry["execution"] = dict(run(choice[0], choice[1], physical=(xy, yaw)), part=choice[0], offset_mm=choice[1])
    return row


def executions(row):
    found = [c["execution"] for c in row["default"].values() if "execution" in c]
    return found + [e["execution"] for e in (row.get("search") or {}).values() if "execution" in e]


def tally(rows, yaws):
    """Per precheck: completed cells and execution-level contacts. Perception failures count for neither."""
    out = {}
    for gate in GATES:
        done = sorted(y for y in yaws if rows[y].get(gate) and landed_by(dict(rows[y][gate], search=rows[y][gate]["search"] or {})))
        ex = [e for y in yaws if rows[y].get(gate) for e in executions(rows[y][gate])]
        out[gate] = dict(cells=done, executions=len(ex), landed=sum(e["landed"] for e in ex),
                         stepped_contacts=[e["reason"] for e in ex if e["stepped_contact"]],
                         blocked_in_execution=[e["reason"] for e in ex if e["reason"].startswith(("gate_predicted_contact", "forbidden_sampled_penetration"))])
    out["gained"] = sorted(set(out["ensemble"]["cells"]) - set(out["product"]["cells"]))
    out["lost"] = sorted(set(out["product"]["cells"]) - set(out["ensemble"]["cells"]))
    out["perception_failed"] = sorted(y for y in yaws if rows[y].get("perception_failed"))
    return out


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json", ROOT / CAMERAS, ROOT / "config/sim_pick_place.json",
             ROOT / "config/sim_mug.json"]
    files += [ROOT / f"research/protocols/{name}.py" for name in
              ("mug_gated_regrid", "mug_held_prediction", "mug_grasp_search", "mug_heading", "mug_heading_grasp_map",
               "mug_revision", "check_handoff")]
    m049, d049 = verified_result(exp["predecessor"], files)
    m047, d047 = verified_result(exp["gate_source"], files)
    m045, _ = verified_result(exp["lateral"], files)
    m044, _ = verified_result(exp["axial"], files)
    m032, _ = verified_result(exp["benchmark"], files)
    require(d047["decision"]["selected"] == "ensemble" and m047["execution"]["parameters"]["experiment"]["ensemble"]
            == m049["execution"]["parameters"]["experiment"]["ensemble"] == exp["ensemble"], "Gate parameters differ from 047/049")
    require(d049["statistics"]["gated_cells"] and not d049["statistics"]["stepped_contacts"], "049 premise")
    grid = m032["execution"]["parameters"]["experiment"]
    base = read_json(ROOT / "config/sim_pick_place.json")
    mug_cfg = read_json(ROOT / "config/sim_mug.json")
    require(base == m032["execution"]["parameters"]["task"] and mug_cfg == m032["execution"]["parameters"]["mug"]
            and read_json(ROOT / CAMERAS) == m032["execution"]["parameters"]["calibration"], "032 inputs changed")
    styles = {k: mug_cfg["fixture"][k] for k in PARTS}
    motion = base["motion"]
    ensemble = [(f, m) for f in exp["ensemble"]["friction_scale"] for m in exp["ensemble"]["mass_scale"]]
    gate_for = lambda part: ensemble_gate(ensemble, part, motion)
    offsets = dict(x=(0, m044["execution"]["parameters"]["experiment"]["x_offsets_mm"]),
                   y=(1, m045["execution"]["parameters"]["experiment"]["y_offsets_mm"]))
    yaws = sorted(grid["yaws"])
    require(yaws == list(range(0, 360, 15)) and [0, 0] not in exp["shifts_m"], "Grid or shifts")
    params = dict(experiment=exp, task=base, mug=mug_cfg, grid=grid, calibration=m032["execution"]["parameters"]["calibration"])
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    progress = out / "progress.jsonl"
    summary = dict(layouts={}, unfinished=[f"layout_{i}" for i in range(len(exp["shifts_m"]))] + ["tables"])
    with start_run(script, config, params, files, "Does the held-object gate keep its 049 behaviour on unseen layouts?") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        out.mkdir(parents=True)
        passed = False
        try:
            for index, shift in enumerate(exp["shifts_m"]):
                layout = shifted(grid, shift)
                xy = layout["source_xy_m"]
                rows, replica = {}, 0
                summary["layouts"][f"layout_{index}"] = entry = dict(shift_m=shift, source_xy_m=xy, trays=layout["trays"], rows=rows)
                for yaw in yaws:
                    tray_xy = layout["trays"][side_for(layout, yaw)]
                    scene = dict(deepcopy(base), tray_xy_m=tray_xy)
                    est = estimate_handle_heading(capture_mug_depth(scene, xy, yaw), with_tray=True)
                    truth, truth_xy = settled_truth(scene, xy, yaw)
                    row = rows[yaw] = dict(tray_xy_m=tray_xy, heading_deg=est["heading_deg"], center_xy_m=est["center_xy_m"],
                                           tray_est_xy_m=est["tray"]["center_xy_m"], heading_error_deg=wrap(est["heading_deg"] - truth),
                                           center_error_mm=float(1000 * np.linalg.norm(np.subtract(est["center_xy_m"], truth_xy))))
                    if abs(row["heading_error_deg"]) > grid["perception_limit_deg"] or not est["tray"]["landing_x_m"]:
                        row["perception_failed"] = True
                    else:
                        for part in PARTS:
                            args = (base, est, part, fixture_for(styles, est, part), est["tray"]["center_xy_m"])
                            require(same_run(episode(*args, product=True), episode(*args)), f"{index} {yaw} {part} replica")
                            replica += 1
                        row["product"] = pipeline(base, styles, est, xy, yaw, tray_xy, offsets, None)
                        row["ensemble"] = pipeline(base, styles, est, xy, yaw, tray_xy, offsets, gate_for)
                    with progress.open("a", encoding="utf8", newline="\n") as stream:
                        print(json.dumps(dict(layout=index, yaw=yaw, row=row), allow_nan=False), file=stream)
                    print(index, yaw, {g: (row[g]["default_landed"], {n: e.get("execution", {}).get("reason") for n, e in (row[g]["search"] or {}).items()})
                                       for g in GATES if g in row}, flush=True)
                entry["replica_identical_previews"] = replica
                entry["tally"] = tally(rows, yaws)
                summary["unfinished"].remove(f"layout_{index}")
            layouts = summary["layouts"].values()
            summary["overall"] = {g: dict(cells=sum(len(l["tally"][g]["cells"]) for l in layouts),
                                          executions=sum(l["tally"][g]["executions"] for l in layouts),
                                          landed=sum(l["tally"][g]["landed"] for l in layouts),
                                          stepped_contacts=sum(len(l["tally"][g]["stepped_contacts"]) for l in layouts),
                                          blocked_in_execution=sum(len(l["tally"][g]["blocked_in_execution"]) for l in layouts))
                                  for g in GATES}
            summary["overall"].update(gained=sum(len(l["tally"]["gained"]) for l in layouts),
                                      lost=sum(len(l["tally"]["lost"]) for l in layouts),
                                      perception_failed=sum(len(l["tally"]["perception_failed"]) for l in layouts),
                                      cells_assessed=sum(len(yaws) - len(l["tally"]["perception_failed"]) for l in layouts))
            summary["unfinished"].remove("tables")
            for g in GATES:
                rec.add_metric(f"{g}_cells", summary["overall"][g]["cells"], "count")
                rec.add_metric(f"{g}_stepped_contacts", summary["overall"][g]["stepped_contacts"], "count")
            passed = not summary["unfinished"]
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        finish_run(rec, summary, passed, "Every heading of every shifted layout assessed by both prechecks.",
                   note="Deterministic simulation, null seed. Research sidecar only, product gate unchanged. Pending review.")
    if not passed:
        raise SystemExit("Inspect partial evidence. Do not retry this ID.")
