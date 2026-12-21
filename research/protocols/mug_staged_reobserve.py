"""080. Staged commitment with a nominal way back and re-observation error on the second half.

079 showed the reverse-entry put-back works from the nominal lifted state in all four scenes but not in
every copy, so requiring it under all copies refused everything before motion. Here the commitment needs
the eight grasp-half copies and the nominal way back; after lifting, the way back is re-checked from the
actual state, and the rest of the route must pass from the actual state and from eight copies with its
targets shifted by the half-pixel error at the lifted cup. Otherwise the mug goes back, if that is still
verified; else the arm stops holding it. Everything 078 and 079 computed must reproduce.
"""
from copy import copy, deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np

from first_robots.mug_vision import capture_mug_depth, estimate_handle_heading
from research.protocols import mug_approach as plan
from research.protocols import mug_staged_backout as way
from research.protocols import mug_staged_commit as staged
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_pixel_recovery import check_path, offsets
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def back(model, state, task, phases):
    """079's put-back result plus the predicted contact, which 079 did not record."""
    result = way.back(model, state, task, phases)
    report, _ = staged.segment(model, copy(state), task, phases, "return")
    prediction = (report["phase_checkpoints"] or [{}])[-1].get("held_prediction")
    result["held_prediction"] = None if prediction is None else dict(
        friction=prediction["friction"], mass=prediction["mass"], event=prediction["event"],
        phase=report["reason"].split(":")[-1], pairs=[c[:2] for c in prediction["blocking_contacts"]])
    return result


def assess(prev, case, reference, old78, old79, row, height):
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
    plain = lambda value: json.loads(json.dumps(value))

    log = []
    require(not check_path(plan.rollout, base, styles, est, path, cameras, log)
            and plain(log) == reference["samples"], "073 drift")
    task, model, data, phases = staged.setup(base, styles, est, path)
    require(staged.segment(model, data, task, phases, "lift")[0]["reason"] == "held", "Nominal lift")
    nominal = (model, copy(data))
    copies, lifted = [], []
    for probe in offsets(cameras, est["center_xy_m"], 2 * base["cylinder"]["half_height_m"]):
        center = np.add(est["center_xy_m"], probe["delta_m"]).tolist()
        t, m, d, ph = staged.setup(base, styles, est, path, (center, est["heading_deg"], est["tray"]["center_xy_m"]))
        report, _ = staged.segment(m, d, t, ph, "lift")
        copies.append(dict(probe, center=center, **staged.first_half(report)))
        lifted.append((m, copy(d)))
    require(plain(copies) == old78["first_half_copies"], "078 copies differ")
    row["first_half_copies_held"] = sum(c["held"] for c in copies)

    btask, bphases = way.backout_task(base, styles, est, path)
    row["way_back"] = dict(nominal=back(*nominal, btask, bphases), copies=[back(m, d, btask, bphases) for m, d in lifted])
    strip = lambda r: {k: v for k, v in r.items() if k != "held_prediction"}
    require(plain(strip(row["way_back"]["nominal"])) == old79["way_back"]["nominal"]
            and [plain(strip(r)) for r in row["way_back"]["copies"]] == old79["way_back"]["copies"], "079 way back differs")
    row["commit"] = bool(row["first_half_copies_held"] == 8 and row["way_back"]["nominal"]["placed"])
    if not row["commit"]:
        row["decision"] = "refused_before_motion"
        return

    t, m, d, ph = staged.setup(base, styles, est, path, (xy, yaw, tray_xy))
    executed, _ = staged.segment(m, d, t, ph, "lift")
    row["first_half_execution"] = dict(staged.first_half(executed),
                                       stepped_contact=executed["reason"].startswith("forbidden_actual_penetration"))
    require(plain(row["first_half_execution"]) == old78["first_half_execution"], "078 execution differs")
    if executed["reason"] != "held":
        row["decision"] = "first_half_failed"
        return
    btask, bphases = way.backout_task(base, styles, est, path, (xy, yaw, tray_xy))
    row["way_back_actual"] = back(m, d, btask, bphases)

    report, trace = staged.segment(m, copy(d), t, ph, "place")
    row["second_half_nominal"] = staged.second_half(report, trace)
    require(plain(row["second_half_nominal"]) == old78["second_half_preview"], "078 preview differs")
    row["second_half_shifted"] = []
    for probe in way.lifted_offsets(cameras, d, base["cylinder"]["half_height_m"]):
        report, trace = staged.segment(m, copy(d), way.shifted(t, probe["delta_m"]), ph, "place")
        result = staged.second_half(report, trace)
        row["second_half_shifted"].append(dict(probe, reason=result["reason"], landed=result["landed"],
                                               blocking=result["blocking"], held_prediction=result["held_prediction"]))
    if row["second_half_nominal"]["landed"] and all(s["landed"] for s in row["second_half_shifted"]):
        done, trace = staged.segment(m, d, t, ph, "place")
        row["second_half_execution"] = result = staged.second_half(done, trace)
        result["center_error_mm"] = float(1000 * np.linalg.norm(np.subtract(result["final_xy_m"], tray_xy)))
        require(plain(result) == old78["second_half_execution"], "078 execution differs")
        row["decision"] = "landed" if result["landed"] else "execution_failed"
    elif row["way_back_actual"]["placed"]:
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
    manifest, prior79 = verified_result(exp["predecessor"], files)
    _, prior78 = verified_result(exp["upper_bound"], files)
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
    files += [ROOT / "research/protocols/mug_staged_commit.py", ROOT / "research/protocols/mug_staged_backout.py"]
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
                row = summary["rows"][tag] = dict(grasp_z_m=staged.grasp_height(recovered[tag], reference[tag]["path"]))
                assess(prev, case, reference[tag], prior78["rows"][tag], prior79["rows"][tag], row, row["grasp_z_m"])
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, row["decision"], sum(s["landed"] for s in row.get("second_half_shifted", [])), flush=True)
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
        finish_run(rec, summary, passed, "078 and 079 reproduced; nominal way back gate; re-observation copies after lift.",
                   note="Deterministic simulation, null seed. Pending review.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
