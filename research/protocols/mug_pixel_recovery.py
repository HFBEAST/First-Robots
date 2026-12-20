"""Sensitivity checks for nominally successful lateral paths in the 069 recovery study."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research.protocols import mug_approach as plan, mug_transfer_check as transfer
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_constraints import investigate
from research.protocols.mug_revision import require
from research.protocols.mug_route_recovery import recover
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def offsets(calibrations, center, height):
    """Project half-pixel optical offsets at rim depth, using only their world XY components."""
    for cal in calibrations:
        cal.validate()
        basis = cal.world_from_optical
        depth = float((np.r_[center, height] - cal.position_world_m) @ basis[:, 2])
        require(depth > 0, "Rim behind camera")
        for axis, focal in enumerate((cal.fx, cal.fy)):
            for sign in (-1, 1):
                delta = sign * .5 * depth / focal * basis[:2, axis]
                yield dict(camera=cal.frame_id, axis=axis, sign=sign, delta_m=delta.tolist())


def check_path(rollout, base, styles, est, path, calibrations, log):
    for probe in offsets(calibrations, est["center_xy_m"], 2 * base["cylinder"]["half_height_m"]):
        xy = np.add(est["center_xy_m"], probe["delta_m"]).tolist()
        test = rollout(base, styles, est, path, (xy, est["heading_deg"], est["tray"]["center_xy_m"]))
        probe.update(center=xy, reason=test["reason"], blocking=test["blocking"], landed=test["landed"],
                     checkpoints=test["checkpoints"])
        log.append(probe)
        if not test["landed"]:
            return False
    require(len(log) == 8, "Missing camera samples")
    return True


def guarded(prev, case, result, known):
    cameras = []
    original, capture = plan.rollout, transfer.capture_mug_depth
    checks = result["probes"] = []

    def paired(*args, **kwargs):
        pairs = capture(*args, **kwargs)
        cameras[:] = [c for _, _, c in pairs]
        require(len(cameras) == 2 and cameras[0].frame_id != cameras[1].frame_id, "Missing view")
        return pairs

    def screen(base, styles, est, path, physical=None):
        if physical is not None:
            require(checks and checks[-1]["passed"] and path == checks[-1]["nominal"]["path"],
                    "Execution without matching probe")
            return original(base, styles, est, path, physical)
        nominal = original(base, styles, est, path)
        if not nominal["landed"]:
            return nominal
        record = dict(nominal=nominal, samples=[])
        checks.append(record)
        passed = record["passed"] = check_path(original, base, styles, est, path, cameras, record["samples"])
        if known is not None and len(checks) == 1:
            require(json.loads(json.dumps(nominal)) == known and not passed, "Known mismatch not intercepted")
        if passed:
            return nominal
        return dict(nominal, accepted=False, landed=False, reason="position_probe_rejected")

    with patch.object(transfer, "capture_mug_depth", paired), patch.object(plan, "rollout", screen):
        recover(prev, case, result)
    if known is not None:
        require(checks and not checks[0]["passed"], "No known rejection")
    if checks and result["decision"] == "refused":
        result["feedback"] = failure_feedback(checks, case[-1])


def failure_feedback(checks, center):
    last = [c["samples"][-1] for c in checks if not c["passed"]]
    detail = "未通过全程检查"
    if any(s["reason"].endswith(":withdraw") and s["blocking"] for s in last):
        detail = "有路线在夹爪退出时会发生干涉"
    prefix = "只考虑盘心，未改落点。" if center else ""
    return (prefix + "已缩短入口距离。预演中能放下杯子，但杯心位置稍有变化时" + detail +
            "。未启动搬运，请重新观察杯子和托盘后再规划。")


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    replay, evidence = verified_result(exp["predecessor"], files)
    manifest, old = verified_result(exp["reference"], files)
    params = manifest["execution"]["parameters"]
    prev = dict(params, experiment=params["frozen_strategy"])
    frozen = ROOT / "research/configs" / (exp["failure"] + ".json")
    module = ROOT / "research/protocols/mug_route_recovery.py"
    failed = ROOT / "research/runs" / (exp["failure"] + ".json")
    require(exp["failure"] in state["failed_runs"] and
            replay["execution"]["parameters"]["experiment"]["failure"] == exp["failure"], "Failure drift")
    for path in (module, frozen):
        item, = [i for i in read_json(failed)["inputs"] if ROOT / i["path"] == path]
        require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], "Recovery drift")
    files.extend([failed, frozen, module])
    require(exp["cases"] == read_json(frozen)["cases"], "Cases changed")
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    cases = exp["cases"]
    summary = dict(unfinished=[c[0] for c in cases])
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for case in cases:
                tag = case[0]
                result = summary[tag] = dict(control={})
                control = result["control"]
                investigate(prev, case, control)
                if tag in old:
                    require(json.loads(json.dumps(control)) == old[tag], "068 control mismatch")
                else:
                    require(control["rows"]["baseline"]["observation"] ==
                            old["combined"]["rows"]["baseline"]["observation"], "Command scene drift")
                guarded(prev, case, result, evidence["000"] if tag == "combined" else None)
                require(result["cause"] == read_json(frozen)["expected"][tag], "Unexpected failure class")
                require(("selection" in result) == (result["cause"] == "no_joint_solution"), "Routing mismatch")
                if tag == "center":
                    require(result["selection"] == summary["combined"]["selection"], "Center distance drift")
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=result), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, result["cause"], result["decision"], flush=True)
            rec.add_metric("combined_landed", int(summary["combined"]["decision"] == "landed"), "count")
            rec.add_metric("distance_searches", sum("selection" in summary[c[0]] for c in cases), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Frozen controls, recovery dispatch and constraint audits completed.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
