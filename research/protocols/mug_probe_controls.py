"""Retrospective route-level checks. Never send a rejected candidate to execution."""
import hashlib
import json
from pathlib import Path

from first_robots.mug_vision import capture_mug_depth, estimate_handle_heading
from research.protocols import mug_approach as plan
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_pixel_recovery import check_path
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def verdict(allowed, executed):
    if executed:
        return "retained" if allowed else "false_rejection"
    return "false_acceptance" if allowed else "intercepted"


def measure(prev, row, selected, actual, result):
    base = prev["task"]
    styles = {k: prev["mug"]["fixture"][k] for k in ("body", "handle")}
    styles["body"] = dict(styles["body"], z_m=selected["site_m"][2])
    pairs = capture_mug_depth(dict(base, tray_xy_m=row["tray"]), row["xy"], row["yaw"])
    est = estimate_handle_heading(pairs, with_tray=True)
    require(est == row["observation"], "Observation changed")
    result["observation"] = est
    check = plan.rollout(base, styles, est, selected["path"])
    require(check["landed"] and json.loads(json.dumps(check)) == selected, "Preview not reproduced")
    samples = result["samples"] = []
    allowed = check_path(plan.rollout, base, styles, est, selected["path"], [p[2] for p in pairs], samples)
    require(actual["path"] == selected["path"] and actual["sites"] == selected["sites"], "Route mismatch")
    result.update(path=selected["path"], allowed=allowed, archived_reason=actual["reason"],
                  archived_landed=actual["landed"], decision=verdict(allowed, actual["landed"]))


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, old = verified_result(exp["predecessor"], files)
    params = manifest["execution"]["parameters"]
    prev = dict(params, experiment=params["frozen_strategy"])
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    _, previous = verified_result(exp["transfer"], files)
    _, near = verified_result(exp["near"], files)
    _, replay = verified_result(exp["replay"], files)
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
                result = summary[tag] = {}
                if tag == "combined":
                    control = old[tag]["before"]
                    row = control["control"]["rows"]["baseline"]
                    measure(prev, row, replay["000"], replay["111"], result)
                    require(result["decision"] == "intercepted" and json.loads(json.dumps(result["samples"]))
                            == control["probes"][0]["samples"], "072 first veto changed")
                else:
                    if tag == "near":
                        row = near["adaptive"]
                    else:
                        sample = previous[tag]
                        row = sample["rows"][sample["last"]]
                    require(row["decision"] == "landed" and row["execution"]["landed"], "Invalid reference")
                    measure(prev, row, row["attempts"][-1], row["execution"], result)
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=result), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, result["decision"], flush=True)
            for name in ("retained", "false_rejection", "intercepted", "false_acceptance"):
                rec.add_metric(name, sum(summary[c[0]]["decision"] == name for c in cases), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Nominal controls and archived execution labels checked.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
