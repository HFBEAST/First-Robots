"""076. Continue the original-spacing entries at 98 degrees after the frozen branch stops at entry 2.

The frozen candidate loop leaves the entry list as soon as one entry reaches release, then only varies
the withdrawal and tray landing of that entry. In 075 the 98 degree task stopped there with entries 3-9
untried. Each remaining entry is run on its own through the unchanged baseline flow (same spacing,
withdrawal and landing rules, position probe and execution gate), as 074 did for shortened distances.
Feedback is rebuilt only from recorded attempts and the frozen wording is audited against the records.
"""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from research.protocols import mug_pixel_recovery as guard
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_constraints import audit
from research.protocols.mug_rejected_routes import evaluate_case
from research.protocols.mug_revision import require
from research.protocols.mug_transfer_check import evaluate
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

STAGES = {"via": "靠近杯子", "pregrasp": "到达入口", "descend": "进入抓点", "close": "夹紧", "lift": "抬起",
          "transfer": "转运", "lower": "放下", "withdraw": "侧向退出", "clear": "抬高夹爪", "release": "松爪",
          "retreat": "撤回夹爪", "final_settle": "静置验收"}


def piece(geom):
    name = str(geom)
    if name.startswith("handle_"):
        return "杯把"
    if name == "body_base":
        return "杯底"
    if name.startswith("body_"):
        return "杯壁"
    if name == "tray_base":
        return "盘底"
    if name.startswith("tray_"):
        return "盘壁"
    if name == "floor":
        return "桌面"
    return "夹爪"


def roundtrip(value):
    return json.loads(json.dumps(value))


@contextmanager
def counted(counters, checks, executions):
    """Count previews, position copies and executions separately, as 075 did."""
    trial, rollout, probe = guard.transfer.trial, guard.plan.rollout, guard.check_path

    def direct(base, styles, est, part, physical=None, **kwargs):
        require(physical is None, "Unexpected direct execution")
        counters["previews"] += 1
        return trial(base, styles, est, part, physical, **kwargs)

    def observed(base, styles, est, path, physical=None):
        if physical is None:
            counters["previews"] += 1
        else:
            require(not executions and checks and checks[-1]["passed"] and checks[-1]["count"] == 8
                    and checks[-1]["path"] == path, "Execution without a fully screened new path")
            executions.append(path)
        return rollout(base, styles, est, path, physical)

    def measured(_rollout, base, styles, est, path, calibrations, log):
        passed = probe(rollout, base, styles, est, path, calibrations, log)  # copies never count as previews
        counters["copies"] += len(log)
        checks.append(dict(path=path, passed=passed, count=len(log), reason=log[-1]["reason"]))
        return passed

    with patch.object(guard.transfer, "trial", direct), patch.object(guard.plan, "rollout", observed), \
            patch.object(guard, "check_path", measured):
        yield


def baseline_only(prev, case, record):
    """The original-spacing branch alone: the frozen evaluate, no height or distance strategies."""
    styles = {k: prev["mug"]["fixture"][k] for k in ("body", "handle")}
    row = record["row"] = {}
    evaluate(prev["task"], styles, prev["grid"], prev["frozen"], case, row)
    audit(row, case)
    record.update(decision=row["decision"], feedback=row["feedback"])


def single_entry(prev, case, index, executions):
    planner = prev["frozen"]["planner"]
    one = dict(planner, axis_radii=[planner["axis_radii"][index]])
    variant = dict(prev, frozen=dict(prev["frozen"], planner=one))
    slot = dict(index=index, axis_radius=planner["axis_radii"][index], counts=dict(previews=0, copies=0), checks=[])
    with counted(slot["counts"], slot["checks"], executions), patch.object(guard, "recover", baseline_only):
        guard.guarded(variant, case, slot, None)
    return slot


def first_stop(test):
    """Stage, the two parts in the first recorded blocking pair, and whether it is a prediction."""
    stage = test["reason"].split(":")[-1]
    predicted = test["reason"].startswith("held_contact_predicted")
    pairs = ((test.get("checkpoints") or [{}])[-1].get("held_prediction") or {}).get("blocking_contacts") \
        if predicted else test.get("blocking")
    pair = tuple(sorted({piece(g) for g in pairs[0][:2]})) if pairs else ()
    return stage, pair, predicted


def describe(stage, pair, predicted, probe=False):
    where = STAGES.get(stage, stage)
    what = "与".join(pair) + ("可能相碰" if predicted else "相碰") if pair else "未通过检查"
    source = "杯心稍有偏差的副本中，" if probe else ("持物预测显示" if predicted else "预演中")
    return f"{source}{where}时{what}"


def grounded(runs, executions, spacing, original):
    """Feedback built only from recorded attempts. Every clause maps to a field of the runs."""
    paths, landings, stops = [], set(), {}
    for slot in runs:
        row = slot["row"]
        for test in row["attempts"][1:]:
            path = test.get("path", {})
            paths.append(path)
            if "destination" in path:
                landings.add(int(round(1000 * (path["destination"][1] - row["observation"]["tray"]["center_xy_m"][1]))))
            if test["reason"] == "position_probe_rejected":
                continue  # Described once below, from the copy that failed.
            text = describe(*first_stop(test))
            stops[text] = stops.get(text, 0) + 1
        for check_ in slot["checks"]:
            if not check_["passed"]:
                sample = next(c for c in slot["probes"] if c["nominal"]["path"] == check_["path"])["samples"][-1]
                text = describe(*first_stop(dict(sample, checkpoints=sample["checkpoints"])), probe=True)
                stops[text] = stops.get(text, 0) + 1
    entries = sorted({slot["index"] + 1 for slot in runs if any("path" in t for t in slot["row"]["attempts"][1:])})
    head = ("缩短了入口距离，" if spacing < original else "保持原入口距离，")
    head += f"试了第 {'、'.join(map(str, entries))} 个入口" if entries else "没有入口通过静态检查"
    if landings:
        head += "，并把盘内落点改为离盘心 " + "、".join(f"{v:+d}" for v in sorted(landings)) + " mm"
    if executions:
        return head + "。找到一条在杯心偏差副本中全部通过的路线，已按它执行。"
    worst = "；".join(f"{k}（{v} 次）" for k, v in sorted(stops.items(), key=lambda kv: -kv[1])[:3])
    return head + f"。主要阻挡：{worst}。未启动搬运。可以重新观察后换抓高或接近方向再规划。"


def audit_feedback(text, spacing, original, executed):
    """Check the clauses that records can falsify."""
    issues = []
    if "缩短" in text and not spacing < original:
        issues.append("claims_shortened_distance")
    if ("未启动" in text) == bool(executed):
        issues.append("start_claim_mismatch")
    return issues


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, prior = verified_result(exp["predecessor"], files)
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
    case = exp["case"]
    require(case in params["experiment"]["cases"] and case[0] == "angle_a", "Wrong case")
    planner = prev["frozen"]["planner"]
    require(len(planner["axis_radii"]) == planner["budget"] == 9 and len(planner["tangent_radii"]) == 1
            and planner["dz_mm"] == [0], "Planner changed")
    original = planner["tangent_radii"][0]
    tag = case[0]
    old = prior[tag]
    summary = dict(unfinished=["control", "decomposition", "continuation", "feedback"])
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)

        def save(kind, payload):
            with progress.open("a", encoding="utf8", newline="\n") as stream:
                print(json.dumps(dict(kind=kind, row=payload), ensure_ascii=False, allow_nan=False), file=stream)

        try:
            # A. The frozen 075 process for this case reproduces exactly.
            control = {}
            evaluate_case(prev, case, reference[tag], control)
            require(roundtrip(control) == old, "075 not reproduced")
            base_row = control["control"]["before"]["control"]["rows"]["baseline"]
            require(list(control["control"]["before"]["control"]["rows"]) == ["baseline"]
                    and len(base_row["screen"]["entries"]) == 2, "Unexpected 075 branch")
            summary["control"] = dict(decision=control["decision"], feedback=control["feedback"],
                                      counts=control["counts"])
            save("control", summary["control"])
            summary["unfinished"].remove("control")

            # B. Single entries 1 and 2 reproduce the attempts and probes of the frozen branch.
            executions = []
            attempts = roundtrip(base_row["attempts"])
            expected = {0: [attempts[0], attempts[1]], 1: [attempts[0], *attempts[2:]]}
            runs = []
            for index in (0, 1):
                slot = single_entry(prev, case, index, executions)
                require(roundtrip(slot["row"]["attempts"]) == expected[index], f"Entry {index + 1} replay")
                require(roundtrip(slot["row"]["observation"]) == base_row["observation"], "Observation drift")
                if index == 1:
                    require([c["path"] for c in roundtrip(slot["checks"])] == [c["path"] for c in old["checks"]]
                            and roundtrip(slot["probes"]) == roundtrip(control["control"]["before"]["control"]["probes"]),
                            "Probe replay")
                require(not executions, "Replay executed")
                runs.append(slot)
                save("decomposition", slot)
            summary["decomposition"] = [dict(index=s["index"] + 1, decision=s["decision"],
                                             attempts=len(s["row"]["attempts"]), counts=s["counts"]) for s in runs]
            summary["unfinished"].remove("decomposition")

            # C. Entries 3-9 in the original order, first fully screened landing executes once.
            summary["continuation"] = []
            for index in range(2, len(planner["axis_radii"])):
                slot = single_entry(prev, case, index, executions)
                require(roundtrip(slot["row"]["observation"]) == base_row["observation"], "Observation drift")
                require(roundtrip(slot["row"]["attempts"][0]) == attempts[0], "Default preview changed")
                nodes = slot["row"].get("screen", {}).get("entries", [])
                tried = [t for t in slot["row"]["attempts"][1:] if "path" in t]
                require(all(t["path"]["entry"] == nodes[0]["site"] for t in tried), "Entry changed")
                runs.append(slot)
                save("continuation", slot)
                entry = dict(index=index + 1, axis_radius=slot["axis_radius"], decision=slot["decision"],
                             statically_clear=bool(tried), attempts=len(tried), counts=slot["counts"],
                             checks=[dict(passed=c["passed"], count=c["count"], reason=c["reason"]) for c in slot["checks"]],
                             stops=[describe(*first_stop(t)) for t in tried if t["reason"] != "position_probe_rejected"],
                             frozen_feedback=slot["feedback"])
                if "execution" in slot["row"]:
                    x = slot["row"]["execution"]
                    entry.update(execution_landed=x["landed"], center_error_mm=slot["row"].get("center_error_mm"),
                                 withdrawal_mm=slot["row"].get("withdrawal_mm"))
                summary["continuation"].append(entry)
                print(tag, "entry", index + 1, slot["decision"], len(tried), slot["counts"], flush=True)
                if slot["decision"] != "refused":
                    break
            require(len(executions) <= 1, "More than one execution")
            summary["unfinished"].remove("continuation")

            # D. Feedback from records, and the frozen wording audited against the same records.
            continued = runs[2:]
            final = continued[-1]
            text = grounded(runs, executions, original, original)
            executed = bool(executions)
            summary["feedback"] = dict(
                grounded=text, grounded_issues=audit_feedback(text, original, original, executed),
                frozen_075=old["feedback"], frozen_075_issues=audit_feedback(old["feedback"], original, original, False),
                frozen_last=final["feedback"], frozen_last_issues=audit_feedback(final["feedback"], original, original, executed))
            summary["decision"] = final["decision"]
            summary["counts"] = {k: sum(s["counts"][k] for s in continued) for k in ("previews", "copies")}
            summary["counts"]["executions"] = len(executions)
            save("feedback", summary["feedback"])
            summary["unfinished"].remove("feedback")
            rec.add_metric("landed", int(summary["decision"] == "landed"), "count")
            rec.add_metric("entries_continued", len(continued), "count")
            passed = True
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
            passed = False
        if progress.exists():
            rec.add_artifact(progress)
        passed = passed and not summary["unfinished"]
        finish_run(rec, summary, passed, "075 reproduced, single-entry decomposition verified, entries 3-9 continued.",
                   note="Deterministic simulation, null seed. Research only, frozen planner and gates. Pending review.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
