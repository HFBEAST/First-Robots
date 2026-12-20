"""077-078. Upper bound of staged commitment: screen only the grasp half before moving, plan the rest after lift.

073 rejected four historically successful routes because perturbed cup-centre copies predicted contact in
the second half (transfer or withdrawal). Here the same route is cut after lift. The first half must pass
the same eight half-pixel copies, then executes in the true scene. The second half is previewed from the
actual lifted state and executed only if it passes the unchanged gates; otherwise a put-back is tried.
The lifted state is the simulator's own, i.e. exact re-observation is assumed: an upper bound only.
077 stopped because it used the default 75 mm grasp height for routes recorded at 65 mm; 078 takes the
height of each route from the verified 075 attempts and must reproduce every row 077 wrote.
"""
from copy import copy, deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from first_robots import grasping, mug, mug_hold
from first_robots.mug_session import placed
from first_robots.mug_vision import capture_mug_depth, estimate_handle_heading
from research.protocols import mug_approach as plan
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_gated_regrid import STOP, outcome, scene
from research.protocols.mug_held_prediction import fixture_for
from research.protocols.mug_pixel_recovery import check_path, offsets
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


class Split(tuple):
    """Phase table whose segment slices cut a route right after lift (used only inside one call)."""

    def __new__(cls, phases):
        obj = super().__new__(cls, phases)
        obj.cut = [p for p, _, _ in phases].index("lift") + 1
        return obj

    def __getitem__(self, key):
        if key == slice(None, 4):
            return tuple(self)[:self.cut]
        if key in (slice(4, None), slice(4, 5)):
            return tuple(self)[self.cut:]
        return tuple.__getitem__(self, key)


def setup(base, styles, est, path, physical=None):
    """Same scene, sites and phase table as mug_approach.rollout."""
    fixture = fixture_for(styles, est, "body")
    if "destination" in path:
        fixture["destination_xy_m"] = path["destination"]
    tray_xy = est["tray"]["center_xy_m"] if physical is None else physical[2]
    task, model, data = scene(base, est, "body", fixture, tray_xy, None if physical is None else physical[:2])
    task["pregrasp_site_world_m"] = path["entry"]
    phases = grasping.PICK_PLACE_PHASES
    if path["via"] is not None:
        task["via_site_world_m"] = path["via"]
        phases = (("via", "via_site_world_m", False),) + phases
    if "withdraw" in path:
        extra = (("withdraw", "withdraw_site_world_m", False), ("clear", "clear_site_world_m", False))
        for phase, name, _ in extra:
            task[name] = path[phase]
        phases = phases[:-1] + extra + phases[-1:]
    require(task["held_check"], "Held check disabled")
    return task, model, data, Split(phases)


def segment(model, data, task, phases, name):
    with patch.object(grasping, "PICK_PLACE_PHASES", phases):
        report, trace = grasping._simulate_scene(model, data, task, lambda m, d: mug.contacts(m, d, "body"),
                                                 segment=name)
    require(report["reason"].split(":")[0] not in STOP, report["reason"])
    return report, trace


def first_half(report):
    phases = {p["phase"]: p for p in report["phase_checkpoints"] if "contacts" in p}
    lift = phases.get("lift", {}).get("contacts", {})
    return dict(reason=report["reason"], held=report["reason"] == "held",
                jaw_forces_n=[lift.get("fixed_jaw_force_n"), lift.get("moving_jaw_force_n")],
                reached=list(phases), blocking=(report["phase_checkpoints"] or [{}])[-1].get("blocking_contacts", [])[:2],
                held_prediction=(report["phase_checkpoints"] or [{}])[-1].get("held_prediction"))


def second_half(report, trace):
    forces = {k: float(v[-1]) for k, v in trace.items() if k.endswith("_force_n")} if trace else {}
    margin = report.get("tray", {}).get("margin_xy_m")
    landed = bool(placed(report, "杯身", continuing=True) and margin is not None and min(margin) >= 0
                  and forces.get("tray_support_force_n", 0) > 0
                  and all(forces.get(k, 1) == 0 for k in ("floor_support_force_n", "fixed_jaw_force_n", "moving_jaw_force_n")))
    last = (report["phase_checkpoints"] or [{}])[-1]
    return dict(reason=report["reason"], landed=landed, final_xy_m=report.get("final_cylinder_center_world_m", [None] * 2)[:2],
                forces_n=forces, margin_xy_m=margin, blocking=last.get("blocking_contacts", [])[:2],
                held_prediction=last.get("held_prediction"),
                stepped_contact=report["reason"].startswith("forbidden_actual_penetration"))


def put_back(state, base, mug_fixture, est, tray_xy):
    """The product's held put-back, from a copy of the given lifted state."""
    target = SimpleNamespace(zone="放回", center_xy_m=list(est["center_xy_m"]), yaw=est["heading_deg"],
                             tray_xy_m=list(tray_xy), displacement=None)
    task = {k: v for k, v in base.items() if k != "tray_xy_m"}
    after, report, trace = mug_hold.resume(state, task, mug_fixture, target, "body")
    ok = placed(report, "杯身", continuing=True)
    return after, dict(reason=report["reason"], placed=bool(ok),
                       stepped_contact=report["reason"].startswith("forbidden_actual_penetration"))


def grasp_height(recovered, path):
    """Grasp height of a route, from verified 075 attempts on the same path (as 073 set it)."""
    found = set()

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("path"), dict) and "site_m" in x and x["path"] == path:
                found.add(x["site_m"][2])
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(recovered)
    require(len(found) == 1, "Ambiguous grasp height")
    return found.pop()


def failed_rows(run_id, inputs):
    """Rows the stopped 077 already wrote. Its manifest must say failed and the hashes must hold."""
    manifest_path = ROOT / "research/runs" / f"{run_id}.json"
    manifest = read_json(manifest_path)
    progress = ROOT / "research/artifacts" / run_id / "progress.jsonl"
    expected = {item["path"]: item["sha256"] for item in manifest["artifacts"]}
    require(manifest["results"]["passed"] is False and expected[progress.relative_to(ROOT).as_posix()]
            == "sha256:" + hashlib.sha256(progress.read_bytes()).hexdigest(), f"Unverified {run_id}")
    inputs.extend([manifest_path, progress])
    return {json.loads(line)["tag"]: json.loads(line)["row"] for line in progress.read_text(encoding="utf8").splitlines()}


def assess(prev, case, reference, row, height):
    base, styles = prev["task"], {k: prev["mug"]["fixture"][k] for k in ("body", "handle")}
    styles["body"] = dict(styles["body"], z_m=height)
    mug_fixture = dict(prev["mug"]["fixture"], body=styles["body"])
    name, dx, dy, tx, ty, yaw = case[:6]
    grid = prev["grid"]
    xy = [grid["source_xy_m"][0] + dx / 1000, grid["source_xy_m"][1] + dy / 1000]
    tray_xy = [grid["trays"]["opposite"][0] + tx / 1000, grid["trays"]["opposite"][1] + ty / 1000]
    pairs = capture_mug_depth(dict(deepcopy(base), tray_xy_m=tray_xy), xy, yaw)
    cameras = [c for _, _, c in pairs]
    est = estimate_handle_heading(pairs, with_tray=True)
    require(json.loads(json.dumps(est)) == reference["observation"], "Observation changed")
    est["bed_views"] = plan.observed_bed(pairs, est)
    path = reference["path"]

    # A. The 073 whole-route nominal preview and its rejection reproduce.
    nominal = plan.rollout(base, styles, est, path)
    log = []
    whole = check_path(plan.rollout, base, styles, est, path, cameras, log)
    require(nominal["landed"] and not whole and json.loads(json.dumps(log)) == reference["samples"], "073 drift")
    row["whole_route"] = dict(nominal_landed=True, copies=len(log), rejected_by=log[-1]["reason"])

    # B. Cutting the nominal route after lift changes nothing.
    task, model, data, phases = setup(base, styles, est, path)
    full_report, full_trace = segment(model, data, task, phases, "full")
    task, model, data, phases = setup(base, styles, est, path)
    lift_report, lift_trace = segment(model, data, task, phases, "lift")
    lifted = copy(data)
    rest_report, rest_trace = segment(model, data, task, phases, "place")
    require(full_report["reason"] == rest_report["reason"] == "pick_place_completed" and lift_report["reason"] == "held"
            and full_trace.keys() == rest_trace.keys()
            and all(np.array_equal(full_trace[k], np.concatenate([lift_trace[k], rest_trace[k]])) for k in full_trace),
            "Split differs from the whole route")
    row["split_identical"] = True

    # C. First half against the same eight cup-centre copies.
    row["first_half_copies"] = []
    for probe in offsets(cameras, est["center_xy_m"], 2 * base["cylinder"]["half_height_m"]):
        center = np.add(est["center_xy_m"], probe["delta_m"]).tolist()
        t, m, d, ph = setup(base, styles, est, path, (center, est["heading_deg"], est["tray"]["center_xy_m"]))
        report, _ = segment(m, d, t, ph, "lift")
        row["first_half_copies"].append(dict(probe, center=center, **first_half(report)))
    passed = len(row["first_half_copies"]) == 8 and all(c["held"] for c in row["first_half_copies"])

    # D. A way back from the nominal lifted state (recorded, not a gate).
    _, row["put_back_preview"] = put_back(lifted, base, mug_fixture, est, est["tray"]["center_xy_m"])
    row["first_half_passed"] = passed
    if not passed:
        row["decision"] = "refused_before_motion"
        return

    # E. Commit the first half in the true scene, then plan the rest from the actual lifted state.
    t, m, d, ph = setup(base, styles, est, path, (xy, yaw, tray_xy))
    executed, _ = segment(m, d, t, ph, "lift")
    row["first_half_execution"] = first_half(executed)
    row["first_half_execution"]["stepped_contact"] = executed["reason"].startswith("forbidden_actual_penetration")
    if executed["reason"] != "held":
        row["decision"] = "first_half_failed"
        return
    preview_report, preview_trace = segment(m, copy(d), t, ph, "place")
    row["second_half_preview"] = second_half(preview_report, preview_trace)
    if row["second_half_preview"]["landed"]:
        done_report, done_trace = segment(m, d, t, ph, "place")
        row["second_half_execution"] = result = second_half(done_report, done_trace)
        tray_center = np.asarray(tray_xy)
        result["center_error_mm"] = float(1000 * np.linalg.norm(np.subtract(result["final_xy_m"], tray_center)))
        row["decision"] = "landed" if result["landed"] else "execution_failed"
        return
    _, back = put_back(d, base, mug_fixture, est, tray_xy)
    row["put_back_preview_actual"] = back
    if back["placed"]:
        _, row["put_back_execution"] = put_back(d, base, mug_fixture, est, tray_xy)
        row["decision"] = "put_back" if row["put_back_execution"]["placed"] else "holding"
    else:
        row["decision"] = "holding"


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, prior = verified_result(exp["predecessor"], files)
    params = manifest["execution"]["parameters"]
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
    _, reference = verified_result(exp["reference"], files)
    earlier = failed_rows(exp["failed_attempt"], files)
    cases = p075["experiment"]["cases"]
    require([c[0] for c in cases] == exp["tags"], "Case set changed")
    summary = dict(unfinished=list(exp["tags"]), rows={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for case in cases:
                tag = case[0]
                require(reference[tag]["decision"] == "false_rejection", "Not a false rejection")
                row = summary["rows"][tag] = dict(grasp_z_m=grasp_height(recovered[tag], reference[tag]["path"]))
                assess(prev, case, reference[tag], row, row["grasp_z_m"])
                if tag in earlier:
                    require({k: v for k, v in json.loads(json.dumps(row)).items() if k != "grasp_z_m"} == earlier[tag],
                            f"{tag} differs from 077")
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, row["decision"], sum(c["held"] for c in row["first_half_copies"]), flush=True)
            rows = summary["rows"].values()
            summary["totals"] = dict(
                landed=sum(r["decision"] == "landed" for r in rows),
                refused_before_motion=sum(r["decision"] == "refused_before_motion" for r in rows),
                put_back=sum(r["decision"] == "put_back" for r in rows),
                holding=sum(r["decision"] == "holding" for r in rows),
                stepped_contacts=sum(bool(r.get(k, {}).get("stepped_contact")) for r in rows
                                     for k in ("first_half_execution", "second_half_execution", "put_back_execution")))
            rec.add_metric("landed", summary["totals"]["landed"], "count")
            rec.add_metric("stepped_contacts", summary["totals"]["stepped_contacts"], "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Whole-route rejections reproduced, split verified, staged commitment assessed.",
                   note="Deterministic simulation, null seed. Exact lifted state assumed (upper bound). Pending review.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
