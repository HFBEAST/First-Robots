"""Require an observed whole delivery and matching reverse retreat before lifting."""
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

from research.protocols import mug_pixel_recovery as guard
from research.protocols import mug_staged_backout as way
from research.protocols import mug_staged_commit as staged
from research.protocols import mug_staged_controls as controls
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_constraints import investigate
from research.protocols.mug_exit_recovery import change_exit, needs_exit
from research.protocols.mug_resume_entries import resume
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


class Selected(Exception):
    """Exit the preview-only search before its legacy execution branch."""


def qualified(check):
    return (len(check["delivery"]) == 8 and all(p["landed"] for p in check["delivery"])
            and len(check["return"]) == 9 and all(p["placed"] for p in check["return"]))


def refusal(checks, strict):
    constraint = "只考虑盘心，未改落点。" if strict else ""
    if any(p["return"] for p in checks):
        reason = "有路线通过了搬运预检，但没能同时确认可放回桌面。"
    elif checks:
        reason = "杯心位置稍有变化时，已试路线未通过完整搬运预检。"
    else:
        reason = "已试的路线都未通过搬运预演。"
    return constraint + reason + "未启动搬运。请调整杯把朝向或托盘位置，再重新观察。"


def retreat(base, styles, est, path, pose, lift_frames=None):
    task, model, data, phases = staged.setup(base, styles, est, path, pose)
    lift, first = staged.segment(model, data, task, phases, "lift")
    require(lift["reason"] == "held", "Whole preview and lift disagree")
    if lift_frames is not None:
        require(controls.frames(first) == lift_frames, "Lift drift")
    home, reverse = way.backout_task(base, styles, est, path, pose)
    report, trace = staged.segment(model, data, home, reverse, "return")
    forces = {k: float(v[-1]) for k, v in trace.items() if k.endswith("_force_n")} if trace else {}
    return dict(reason=report["reason"], placed=controls.returned(report, forces), forces_n=forces,
                blocking=(report["phase_checkpoints"] or [{}])[-1].get("blocking_contacts", [])[:2],
                final_xy_m=report.get("final_cylinder_center_world_m", [None, None])[:2],
                reached=[c["phase"] for c in report["phase_checkpoints"]]), trace


def choose(prev, case, reference, row):
    strict = case[-1]
    checks, attempts = row["checks"], row["attempts"]
    original, direct = guard.plan.rollout, guard.transfer.trial

    def default(base, styles, est, part, physical=None, **kwargs):
        require(physical is None and part == "body", "Unexpected direct execution")
        result = direct(base, styles, est, part, **kwargs)
        require(not result["landed"], "Unexpected direct route outside the side-entry study")
        return result

    def preview(base, styles, est, path, physical=None):
        require(physical is None and (not strict or "destination" not in path), "Unexpected execution or offset")
        result = original(base, styles, est, path)
        require(result["part"] == "body" and result["site_m"][2] == .075, "Grasp changed")
        attempts.append(dict(path=path, reason=result["reason"], blocking=result["blocking"][:1]))
        return result

    def both(_, base, styles, est, path, cameras, log):
        record = {"path": path, "delivery": [], "return": []}
        checks.append(record)
        passed = guard_check(original, base, styles, est, path, cameras, log)
        record["delivery"] = [{k: v for k, v in p.items() if k != "checkpoints"} for p in log]
        if len(checks) == 1 and not strict:
            require(not passed and path == reference["path"] and controls.plain(log) == reference["samples"],
                    "081 negative control changed")
        if passed:
            poses = [None] + [(p["center"], est["heading_deg"], est["tray"]["center_xy_m"]) for p in log]
            for pose in poses:
                test, _ = retreat(base, styles, est, path, pose)
                record["return"].append(test)
                if not test["placed"]:
                    break
        print(case[0], len(checks), "delivery", len(log), passed, "return", len(record["return"]), flush=True)
        if qualified(record):
            raise Selected(base, styles, est, path, list(cameras))
        return False

    guard_check = guard.check_path
    result = dict(control=dict(before=dict(control={})))
    control = result["control"]
    before = control["before"]
    with patch.object(guard.transfer, "trial", default), patch.object(guard.plan, "rollout", preview), \
            patch.object(guard, "check_path", both):
        with patch.object(guard, "recover", investigate):
            guard.guarded(prev, case, before["control"], None)
        baseline = before["control"]["rows"]["baseline"]
        require(baseline["observation"] == reference["observation"], "Observation drift")
        row.update(observation=baseline["observation"], xy=baseline["xy"], tray=baseline["tray"], yaw=baseline["yaw"])
        guard.guarded(prev, case, before, None)
        row["selection"] = before["selection"]
        control.update(decision=before["decision"], feedback=before["feedback"])
        if needs_exit(before):
            with patch.object(guard, "recover", change_exit):
                guard.guarded(prev, case, control, None)
        resume(prev, case, result)
    require(result["decision"] == "refused" and not any(qualified(p) for p in checks), "Missed qualified path")


def assess(prev, case, reference, row):
    require(guard.transfer.intent(case[6]) == ("body", case[-1]), "Command changed")
    row.update(text=case[6], checks=[], attempts=[])
    try:
        choose(prev, case, reference, row)
    except Selected as selected:
        base, styles, est, path, cameras = selected.args
    else:
        require(case[-1] or row["checks"], "Missing negative control")
        row.update(decision="refused", feedback=refusal(row["checks"], case[-1]))
        return
    checks = row["checks"]
    require(qualified(checks[-1]) and path == checks[-1]["path"] and not any(qualified(c) for c in checks[:-1]),
            "Selection order changed")
    require(path != reference["path"] and all(est[k] == v for k, v in row["observation"].items()),
            "Original path or new observation")
    row["path"] = path
    row["entry_number"] = row["selection"]["selected"]["sites"].index(path["entry"]) + 1
    physical = (row["xy"], row["yaw"], row["tray"])
    print(case[0], "selected", row["entry_number"], flush=True)
    actual = row["actual"] = {}
    controls.split(base, styles, est, path, cameras, physical, actual)
    row.update(decision=actual["decision"], feedback=actual["feedback"])
    require(actual["decision"] in ("landed", "put_back"), "Unexpected execution outcome")
    if actual["decision"] == "landed":
        final = actual["execution"]["final_xy_m"]
        row["center_error_mm"] = 1000 * math.dist(final, row["tray"])
        require(not case[-1] or row["center_error_mm"] == 0, "Strict center missed")
        # Independent counterfactual run from a fresh initial scene. Require an identical lift.
        cancel, trace = retreat(base, styles, est, path, physical, actual["lift_frames"])
        row["cancel"] = cancel
        require(cancel["placed"] and cancel["final_xy_m"] == actual["actual_back"]["final_xy_m"], "Return drift")
        cancel.update(frames=controls.frames(trace), error_mm=1000 * math.dist(cancel["final_xy_m"], row["xy"]))


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, _ = verified_result(exp["predecessor"], files)
    search, _ = verified_result(exp["search"], files)
    _, old = verified_result(exp["reference"], files)
    params = search["execution"]["parameters"]
    prev = dict(params, experiment=params["frozen_strategy"])
    cases = exp["cases"]
    require(cases == params["experiment"]["cases"][:2], "Command or scene drift")
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    summary = dict(unfinished=[c[0] for c in cases], rows={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for case in cases:
                tag = case[0]
                row = summary["rows"][tag] = {}
                assess(prev, case, old["combined"], row)
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, row["decision"], flush=True)
            rec.add_metric("landed_with_return", int(summary["rows"]["combined"]["decision"] == "landed"), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Reject stalled route, verify both outcomes or explicitly refuse.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
