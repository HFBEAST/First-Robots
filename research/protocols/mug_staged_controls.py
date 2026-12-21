"""Paired route checks. Keep real execution separate from lifted-state copies."""
from copy import copy, deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from first_robots.mug_session import placed
from first_robots.mug_vision import capture_mug_depth, estimate_handle_heading
from research.protocols import mug_approach as plan
from research.protocols import mug_staged_backout as way
from research.protocols import mug_staged_commit as staged
from research.protocols import mug_transfer_check as transfer
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_pixel_recovery import check_path, offsets
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def plain(x):
    return json.loads(json.dumps(x, allow_nan=False))


def action(back_ok, nominal_ok, copies):
    require(len(copies) == 8, "Incomplete second-half checks")
    if not back_ok:
        return "holding"
    return "place" if nominal_ok and all(copies) else "return"


def returned(report, forces):
    return (placed(report, "杯身", continuing=True) and forces["floor_support_force_n"] > 0
            and all(forces[k + "_force_n"] == 0 for k in ("fixed_jaw", "moving_jaw", "tray_support"))
            and {"release", "withdraw", "clear", "retreat", "final_settle"}
            <= {p["phase"] for p in report["phase_checkpoints"]})


def frames(trace):
    indices = list(range(0, len(trace["time_s"]), 10))
    if indices and indices[-1] != len(trace["time_s"]) - 1:
        indices.append(len(trace["time_s"]) - 1)
    return {k: trace[k][indices].tolist() for k in ("time_s", "phase", "qpos")}


def split(base, styles, est, path, cameras, physical, row):
    task, model, data, phases = staged.setup(base, styles, est, path)
    report, _ = staged.segment(model, data, task, phases, "lift")
    row["nominal"] = staged.first_half(report)
    require(row["nominal"]["held"], "Nominal lift changed")
    home, reverse = way.backout_task(base, styles, est, path)
    row["nominal_back"] = way.back(model, data, home, reverse)
    copies = row["lift_copies"] = []
    for probe in offsets(cameras, est["center_xy_m"], 2 * base["cylinder"]["half_height_m"]):
        center = np.add(est["center_xy_m"], probe["delta_m"]).tolist()
        pose = (center, est["heading_deg"], est["tray"]["center_xy_m"])
        t, m, d, ph = staged.setup(base, styles, est, path, pose)
        report, _ = staged.segment(m, d, t, ph, "lift")
        copies.append(dict(probe, **staged.first_half(report)))
    require(len(copies) == 8, "Missing lift copies")
    if not row["nominal_back"]["placed"] or not all(c["held"] for c in copies):
        row.update(decision="refused_before_motion", feedback="抬升或原路放回预检未通过，未启动搬运。")
        return

    t, m, d, ph = staged.setup(base, styles, est, path, physical)
    report, trace = staged.segment(m, d, t, ph, "lift")
    row["lift"] = staged.first_half(report)
    row["lift_frames"] = frames(trace)
    row["decision"] = "first_half_failed"
    require(row["lift"]["held"], report["reason"])
    home, reverse = way.backout_task(base, styles, est, path, physical)
    row["actual_back"] = way.back(m, d, home, reverse)
    report, trace = staged.segment(m, copy(d), t, ph, "place")
    row["preview"] = staged.second_half(report, trace)
    shifted = row["shifted"] = []
    for probe in way.lifted_offsets(cameras, d, base["cylinder"]["half_height_m"]):
        report, trace = staged.segment(m, copy(d), way.shifted(t, probe["delta_m"]), ph, "place")
        shifted.append(dict(probe, **staged.second_half(report, trace)))
    row["action"] = choice = action(row["actual_back"]["placed"], row["preview"]["landed"],
                                    [s["landed"] for s in shifted])
    if choice == "holding":
        row.update(decision="holding", feedback="已拿起杯子，放回路线未通过复核，已持杯停止，请检查。")
        return
    selected, seq = (t, ph) if choice == "place" else (home, reverse)
    report, trace = staged.segment(m, d, selected, seq, choice)
    row["end_frames"] = frames(trace)
    row["decision"] = "execution_failed"
    if choice == "place":
        row["execution"] = result = staged.second_half(report, trace)
        require(result["landed"] and result == row["preview"], "Placement drift")
        row.update(decision="landed", feedback="已夹住杯身放进托盘，夹爪已撤回。")
    else:
        forces = {k: float(v[-1]) for k, v in trace.items() if k.endswith("_force_n")}
        xy = report["final_cylinder_center_world_m"][:2]
        row["execution"] = dict(reason=report["reason"], forces_n=forces, final_xy_m=xy,
                                error_mm=1000 * math.dist(xy, physical[0]),
                                reached=[p["phase"] for p in report["phase_checkpoints"]],
                                stepped_contact=report["reason"].startswith("forbidden_actual_penetration"))
        require(returned(report, forces) and xy == row["actual_back"]["final_xy_m"], "Put-back drift")
        row.update(decision="put_back", feedback="放盘路线未通过复核，已将杯子放回桌面，夹爪已撤回。")


def assess(params, case, reference, row):
    tag, dx, tx, yaw = case
    grid, base = params["grid"], params["task"]
    styles = {k: params["mug"]["fixture"][k] for k in ("body", "handle")}
    xy = [grid["source_xy_m"][0] + dx / 1000, grid["source_xy_m"][1]]
    tray = [grid["trays"]["opposite"][0] + tx / 1000, grid["trays"]["opposite"][1]]
    pairs = capture_mug_depth(dict(deepcopy(base), tray_xy_m=tray), xy, yaw)
    cameras = [c for _, _, c in pairs]
    est = estimate_handle_heading(pairs, with_tray=True)
    text = params["experiment"]["command"]
    require(transfer.intent(text) == ("body", False), "Instruction drift")
    row.update(xy=xy, tray=tray, yaw=yaw, observation=deepcopy(est))
    if reference:
        require(plain(est) == reference["observation"], "073 observation changed")
        path = reference["path"]
    else:
        selection = row["selection"] = {}
        est["bed_views"] = plan.observed_bed(pairs, est)
        transfer.decide(base, styles, est, params["frozen"], text, selection)
        del est["bed_views"]
        if selection["decision"] != "execute":
            require(selection["decision"] == "refused", "Unexpected routing")
            row.update(whole="no_route", decision="no_route", feedback=selection["feedback"])
            return
        path = selection["attempts"][-1]["path"]
    row["path"] = path
    nominal = plan.rollout(base, styles, est, path)
    require(nominal["landed"] and nominal["site_m"][2] == .075, "Nominal route drift")
    probes = row["whole_copies"] = []
    allowed = check_path(plan.rollout, base, styles, est, path, cameras, probes)
    require(len(probes) == 8 if allowed else not probes[-1]["landed"], "Invalid whole gate")
    if reference:
        require(not allowed and plain(probes) == reference["samples"], "073 rejection changed")
    physical = (xy, yaw, tray)
    row["whole"] = "refused_before_motion"
    if allowed:
        ex = plan.rollout(base, styles, est, path, physical)
        row["whole_execution"] = {k: ex[k] for k in ("landed", "reason", "stepped_contact", "blocking")}
        row["whole"] = "landed" if ex["landed"] else "execution_failed"
        require(ex["landed"] and not ex["stepped_contact"], "Whole execution failed")
    split(base, styles, est, path, cameras, physical, row)
    if tag == "combined":
        require(row["decision"] in ("put_back", "refused_before_motion"), "Hazard not resolved")
    require(row["decision"] != "holding", "No verified return after lifting")


def golden(row, original):
    require(row["decision"] == original["decision"] == "landed", "080 decision drift")
    checks = [(row["lift"], original["first_half_execution"]),
              (row["nominal_back"], original["way_back"]["nominal"]),
              (row["actual_back"], original["way_back_actual"]),
              (row["preview"], original["second_half_nominal"])]
    for actual, old in checks:
        require(all(plain(value) == old[key] for key, value in actual.items()), "080 preview drift")
    for actual, old in zip(row["shifted"], original["second_half_shifted"], strict=True):
        require({k: plain(actual[k]) for k in old} == old, "080 shifted target drift")
    expected = dict(original["second_half_execution"])
    del expected["center_error_mm"]
    require(plain(row["execution"]) == expected, "080 independent execution drift")


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, prior = verified_result(exp["predecessor"], files)
    _, old = verified_result(exp["reference"], files)
    params = dict(manifest["execution"]["parameters"], experiment=exp)
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    tags = [c[0] for c in exp["cases"]]
    require(tags[:2] == ["angle_a", "combined"] and len(set(tags)) == len(tags) == 8, "Case order")
    require(old["combined"]["archived_reason"] == "forbidden_actual_penetration:withdraw", "Hazard changed")
    summary = dict(unfinished=tags.copy(), rows={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, params, files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for i, case in enumerate(exp["cases"]):
                tag = case[0]
                row = summary["rows"][tag] = {}
                print(tag, "start", flush=True)
                assess(params, case, old[tag] if i < 2 else None, row)
                if i == 0:
                    golden(row, prior["rows"][tag])
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, row["whole"], row["decision"], flush=True)
            for key in ("whole", "decision"):
                rec.add_metric(key + "_new_landed", sum(summary["rows"][k][key] == "landed" for k in tags[2:]), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Reproduce control, intercept hazard, account for all six pairs.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
