"""Audit the frozen 074 continuation on the four routes rejected in 073."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from research.protocols import mug_pixel_recovery as guard
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_constraints import investigate
from research.protocols.mug_exit_recovery import change_exit, needs_exit
from research.protocols.mug_resume_entries import resume
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def authorize(reference, checks, path, executions):
    require(checks and checks[0]["path"] == reference["path"] and not checks[0]["passed"],
            "Original veto missing")
    require(not executions and path != reference["path"], "Repeated attempt or original path")
    require(checks[-1]["path"] == path and checks[-1]["passed"] and checks[-1]["count"] == 8,
            "Alternative not fully screened")


def evaluate_case(prev, case, reference, result):
    # Count external previews separately from internal position copies and independent executions.
    checks, executions = [], []
    counters = dict(previews=0, after_veto=0, copies=0)
    result.update(checks=checks, executions=executions, counts=counters)
    trial, rollout, probe = guard.transfer.trial, guard.plan.rollout, guard.check_path

    def count():
        counters["previews"] += 1
        counters["after_veto"] += int(bool(checks))

    def direct(base, styles, est, part, physical=None, **kwargs):
        require(physical is None, "Unexpected direct execution")
        count()
        return trial(base, styles, est, part, physical, **kwargs)

    def observed(base, styles, est, path, physical=None):
        if physical is None:
            count()
        else:
            authorize(reference, checks, path, executions)
            executions.append(path)
        return rollout(base, styles, est, path, physical)

    def measured(_rollout, base, styles, est, path, calibrations, log):
        # Invoke the original copy simulator, so diagnostic copies cannot count as executions.
        passed = probe(rollout, base, styles, est, path, calibrations, log)
        if not checks:
            require(not passed and path == reference["path"] and
                    json.loads(json.dumps(log)) == reference["samples"], "073 veto drift")
        counters["copies"] += len(log)
        checks.append(dict(path=path, passed=passed, count=len(log), reason=log[-1]["reason"]))
        print(case[0], "screen", len(checks), passed, len(log), log[-1]["reason"], flush=True)
        return passed

    with patch.object(guard.transfer, "trial", direct), patch.object(guard.plan, "rollout", observed), \
            patch.object(guard, "check_path", measured):
        control = result["control"] = dict(before=dict(control={}))
        before = control["before"]
        # 074 wrapped recovery only. Apply the same position gate during initial route generation too.
        with patch.object(guard, "recover", investigate):
            guard.guarded(prev, case, before["control"], None)
        guard.guarded(prev, case, before, None)
        control.update(decision=before["decision"], feedback=before["feedback"])
        if needs_exit(before):
            with patch.object(guard, "recover", change_exit):
                guard.guarded(prev, case, control, None)
        resume(prev, case, result)

    require(checks and before["control"]["rows"]["baseline"]["observation"] == reference["observation"],
            "Original observation or route missing")
    require(len(executions) == int(result["decision"] == "landed"), "Execution count mismatch")
    if not executions:
        require("未启动" in result["feedback"], "Missing refusal")
    result["cause"] = before["cause"]


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, _ = verified_result(exp["predecessor"], files)
    params = manifest["execution"]["parameters"]
    prev = dict(params, experiment=params["frozen_strategy"])
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    _, reference = verified_result(exp["reference"], files)
    cases = exp["cases"]
    require([c[0] for c in cases] == ["near", "yaw105", "tray_x", "angle_a"], "Wrong reference set")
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
                require(reference[tag]["decision"] == "false_rejection", "Wrong original label")
                evaluate_case(prev, case, reference[tag], result)
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=result), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, result["decision"], flush=True)
            rec.add_metric("landed", sum(summary[c[0]]["decision"] == "landed" for c in cases), "count")
            rec.add_metric("additional_previews", sum(summary[c[0]]["counts"]["after_veto"] for c in cases), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Frozen controls, recovery dispatch and constraint audits completed.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
