"""079. Staged commitment with a verified way back and a re-observation error model.

Policy, per route from 073/078:
1. Commit the grasp half only if all eight cup-centre copies lift the mug (as 078) and a put-back that
   reverses the approach (place at the grasp point, withdraw to the entry, rise) succeeds from the nominal
   lifted state and from all eight copy lifted states.
2. After lifting in the true scene, execute the rest only if it passes from the actual state and from eight
   copies whose second-half targets are shifted by the half-pixel error at the lifted cup (re-observation
   error). Otherwise preview and execute the verified put-back from the actual state.
Every part 078 computed must reproduce first.
"""
from copy import copy, deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from first_robots import tray
from first_robots.mug_session import placed
from first_robots.mug_vision import capture_mug_depth, estimate_handle_heading
from research.protocols import mug_approach as plan
from research.protocols import mug_staged_commit as staged
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_pixel_recovery import check_path, offsets
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

SECOND_HALF_SITES = ("transfer_site_world_m", "place_site_world_m", "withdraw_site_world_m", "clear_site_world_m")


def reverse_path(path, est, height):
    """Put the mug back at the grasp point, then leave along the way it came in."""
    entry = list(path["entry"])
    return dict(entry=entry, via=path["via"], destination=list(est["center_xy_m"]),
                withdraw=entry, clear=[entry[0], entry[1], height])


def backout_task(base, styles, est, path, physical=None):
    task, _, _, phases = staged.setup(base, styles, est, reverse_path(path, est, base["lift_site_world_m"][2]), physical)
    task["place_site_world_m"][2] -= tray.BED  # Table, not tray bed.
    return task, phases


def back(model, state, task, phases):
    report, trace = staged.segment(model, copy(state), task, phases, "return")
    forces = {k: float(v[-1]) for k, v in trace.items() if k.endswith("_force_n")} if trace else {}
    ok = bool(placed(report, "杯身", continuing=True) and forces.get("floor_support_force_n", 0) > 0
              and forces.get("fixed_jaw_force_n", 1) == 0 and forces.get("moving_jaw_force_n", 1) == 0)
    last = (report["phase_checkpoints"] or [{}])[-1]
    return dict(reason=report["reason"], placed=ok, blocking=last.get("blocking_contacts", [])[:2],
                stepped_contact=report["reason"].startswith("forbidden_actual_penetration"),
                final_xy_m=report.get("final_cylinder_center_world_m", [None, None])[:2])


def shifted(task, delta):
    out = deepcopy(task)
    for name in SECOND_HALF_SITES:
        if name in out:
            out[name] = [out[name][0] + delta[0], out[name][1] + delta[1], out[name][2]]
    return out


def lifted_offsets(cameras, state, half_height):
    body = state.body("task_cylinder")
    return list(offsets(cameras, body.xpos[:2].tolist(), float(body.xpos[2] + half_height)))


def assess(prev, case, reference, old, row, height):
    base, styles = prev["task"], {k: prev["mug"]["fixture"][k] for k in ("body", "handle")}
    styles["body"] = dict(styles["body"], z_m=height)
    name, dx, dy, tx, ty, yaw = case[:6]
    grid = prev["grid"]
    xy = [grid["source_xy_m"][0] + dx / 1000, grid["source_xy_m"][1] + dy / 1000]
    tray_xy = [grid["trays"]["opposite"][0] + tx / 1000, grid["trays"]["opposite"][1] + ty / 1000]
    pairs = capture_mug_depth(dict(deepcopy(base), tray_xy_m=tray_xy), xy, yaw)
    cameras = [c for _, _, c in pairs]
    est = estimate_handle_heading(pairs, with_tray=True)
    require(json.loads(json.dumps(est)) == reference["observation"], "Observation changed")
    path = reference["path"]
    same = lambda key, value: require(json.loads(json.dumps(value)) == old[key], f"{name} {key} differs from 078")

    # Reproduce 078: whole-route rejection, split, first-half copies.
    log = []
    whole = check_path(plan.rollout, base, styles, est, path, cameras, log)
    require(not whole and json.loads(json.dumps(log)) == reference["samples"], "073 drift")
    task, model, data, phases = staged.setup(base, styles, est, path)
    lift_report, _ = staged.segment(model, data, task, phases, "lift")
    require(lift_report["reason"] == "held", "Nominal lift")
    nominal = (model, copy(data))
    copies, lifted = [], []
    for probe in offsets(cameras, est["center_xy_m"], 2 * base["cylinder"]["half_height_m"]):
        center = np.add(est["center_xy_m"], probe["delta_m"]).tolist()
        t, m, d, ph = staged.setup(base, styles, est, path, (center, est["heading_deg"], est["tray"]["center_xy_m"]))
        report, _ = staged.segment(m, d, t, ph, "lift")
        copies.append(dict(probe, center=center, **staged.first_half(report)))
        lifted.append((m, copy(d)))
    same("first_half_copies", copies)
    row["first_half_copies_held"] = sum(c["held"] for c in copies)

    # 1. A verified way back before committing.
    btask, bphases = backout_task(base, styles, est, path)
    row["way_back"] = dict(nominal=back(*nominal, btask, bphases),
                           copies=[back(m, d, btask, bphases) for m, d in lifted])
    ok_back = row["way_back"]["nominal"]["placed"] and all(r["placed"] for r in row["way_back"]["copies"])
    row["commit"] = bool(row["first_half_copies_held"] == 8 and ok_back)
    if not row["commit"]:
        row["decision"] = "refused_before_motion"
        return

    # 2. Grasp half in the true scene.
    t, m, d, ph = staged.setup(base, styles, est, path, (xy, yaw, tray_xy))
    executed, _ = staged.segment(m, d, t, ph, "lift")
    row["first_half_execution"] = dict(staged.first_half(executed),
                                       stepped_contact=executed["reason"].startswith("forbidden_actual_penetration"))
    same("first_half_execution", row["first_half_execution"])
    if executed["reason"] != "held":
        row["decision"] = "first_half_failed"
        return

    # 3. Rest of the route against re-observation error at the lifted cup.
    report, trace = staged.segment(m, copy(d), t, ph, "place")
    row["second_half_nominal"] = staged.second_half(report, trace)
    same("second_half_preview", row["second_half_nominal"])
    row["second_half_shifted"] = []
    for probe in lifted_offsets(cameras, d, base["cylinder"]["half_height_m"]):
        report, trace = staged.segment(m, copy(d), shifted(t, probe["delta_m"]), ph, "place")
        result = staged.second_half(report, trace)
        row["second_half_shifted"].append(dict(probe, reason=result["reason"], landed=result["landed"],
                                               blocking=result["blocking"], held_prediction=result["held_prediction"]))
    go = row["second_half_nominal"]["landed"] and all(s["landed"] for s in row["second_half_shifted"])
    if go:
        done, trace = staged.segment(m, d, t, ph, "place")
        row["second_half_execution"] = result = staged.second_half(done, trace)
        result["center_error_mm"] = float(1000 * np.linalg.norm(np.subtract(result["final_xy_m"], tray_xy)))
        same("second_half_execution", result)
        row["decision"] = "landed" if result["landed"] else "execution_failed"
        return
    btask, bphases = backout_task(base, styles, est, path, (xy, yaw, tray_xy))
    row["way_back_actual"] = back(m, d, btask, bphases)
    if row["way_back_actual"]["placed"]:
        report, _ = staged.segment(m, d, btask, bphases, "return")
        row["put_back_execution"] = dict(reason=report["reason"],
                                         stepped_contact=report["reason"].startswith("forbidden_actual_penetration"))
        row["decision"] = "put_back" if report["reason"] == "pick_place_completed" else "holding"
    else:
        row["decision"] = "holding"


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, prior = verified_result(exp["predecessor"], files)
    m075, recovered = verified_result(exp["recovery"], files)
    p075 = m075["execution"]["parameters"]
    prev = dict(p075, experiment=p075["frozen_strategy"])
    for item in m075["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    files.append(ROOT / "research/protocols/mug_staged_commit.py")
    _, reference = verified_result(exp["reference"], files)
    cases = p075["experiment"]["cases"]
    require([c[0] for c in cases] == exp["tags"], "Case set changed")
    summary = dict(unfinished=list(exp["tags"]), rows={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(manifest["execution"]["parameters"], experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for case in cases:
                tag = case[0]
                old = prior["rows"][tag]
                row = summary["rows"][tag] = dict(grasp_z_m=staged.grasp_height(recovered[tag], reference[tag]["path"]))
                require(row["grasp_z_m"] == old["grasp_z_m"], "Grasp height changed")
                assess(prev, case, reference[tag], old, row, row["grasp_z_m"])
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, row["decision"], row.get("commit"), flush=True)
            rows = summary["rows"].values()
            summary["totals"] = {d: sum(r["decision"] == d for r in rows)
                                 for d in ("landed", "put_back", "refused_before_motion", "holding", "first_half_failed")}
            summary["totals"]["stepped_contacts"] = sum(bool(r.get(k, {}).get("stepped_contact")) for r in rows
                                                        for k in ("first_half_execution", "second_half_execution", "put_back_execution"))
            rec.add_metric("landed", summary["totals"]["landed"], "count")
            rec.add_metric("stepped_contacts", summary["totals"]["stepped_contacts"], "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "078 reproduced; way back gated before motion; re-observation copies after lift.",
                   note="Deterministic simulation, null seed. Pending review.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
