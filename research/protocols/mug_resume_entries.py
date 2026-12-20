"""Resume the unused suffix of a selected entry set after a blocked withdrawal."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from research.protocols import mug_pixel_recovery as guard
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_constraints import audit, investigate
from research.protocols.mug_exit_recovery import change_exit, needs_exit
from research.protocols.mug_revision import require
from research.protocols.mug_transfer_check import evaluate
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def remaining(control, planner):
    before = control["before"]
    if control["decision"] != "refused" or "reverse" not in control or not needs_exit(before):
        return []
    final = control["reverse"]["base_exit"]
    if final["decision"] != "refused" or "execution" in final:
        return []
    selected = before["selection"]["selected"]
    sites = selected["sites"]
    nodes = before["adaptive"]["screen"]["entries"]
    require([v["site"] for v in nodes] == sites[:len(nodes)] and len(sites) == len(planner["axis_radii"])
            and len(sites) <= planner["budget"], "Unverified entry prefix")
    return list(range(len(nodes), len(sites)))


def single(prev, case, record):
    styles = {k: prev["mug"]["fixture"][k] for k in ("body", "handle")}
    row = record["adaptive"] = {}
    evaluate(prev["task"], styles, prev["grid"], prev["frozen"], case, row)
    audit(row, case)
    record.update(decision=row["decision"], feedback=row["feedback"])


def resume(prev, case, result):
    control = result["control"]
    result.update(decision=control["decision"], feedback=control["feedback"], extra=[])
    planner = prev["frozen"]["planner"]
    indices = remaining(control, planner)
    if not indices:
        return
    before = control["before"]
    selected = before["selection"]["selected"]
    reference = before["adaptive"]
    for j in indices:
        site = selected["sites"][j]
        one = dict(planner, tangent_radii=[selected["radii"]], axis_radii=[planner["axis_radii"][j]])
        variant = dict(prev, frozen=dict(prev["frozen"], planner=one))
        slot = dict(index=j, strategy="choose_distance",
                    selection=dict(selected=dict(sites=[site], radii=selected["radii"])))
        result["extra"].append(slot)
        with patch.object(guard, "recover", single):
            guard.guarded(variant, case, slot, None)
        row = slot["adaptive"]
        require(row["observation"] == reference["observation"] and row["attempts"][0] == reference["attempts"][0]
                and [n["site"] for n in row["screen"]["entries"]] == [site], "Entry or scene changed")
        require(all(t["site_m"] == reference["attempts"][0]["site_m"] and
                    t["path"]["entry"] == site for t in row["attempts"][1:]), "Grasp changed")
        chosen = slot
        if needs_exit(slot):
            alternate = dict(before=slot)
            with patch.object(guard, "recover", change_exit):
                guard.guarded(variant, case, alternate, None)
            del alternate["before"]
            slot["alternative"] = alternate
            chosen = alternate
        print(case[0], j+1, chosen["decision"], flush=True)
        if chosen["decision"] != "refused":
            result.update(decision=chosen["decision"], feedback=chosen["feedback"], selected_index=j)
            return
    prefix = "只考虑盘心，未改落点。" if case[-1] else ""
    result["feedback"] = (prefix + "缩短入口距离后，预演能把杯子放下，但撤爪时有碰撞风险。"
                          "其余入口也没有通过全程检查。未启动搬运，请调整杯把朝向后重新观察。")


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
    source, old = verified_result(exp["control"], files)
    cases = exp["cases"]
    require(cases == source["execution"]["parameters"]["experiment"]["cases"][:4], "Changed commands")
    summary = dict(unfinished=[c[0] for c in cases])
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for case in cases:
                tag = case[0]
                result = summary[tag] = dict(control=dict(before=dict(control={})))
                control = result["control"]
                before = control["before"]
                investigate(prev, case, before["control"])
                known = old[tag]["before"]["probes"][0]["nominal"] if tag == "combined" else None
                guard.guarded(prev, case, before, known)
                control.update(decision=before["decision"], feedback=before["feedback"])
                if needs_exit(before):
                    with patch.object(guard, "recover", change_exit):
                        guard.guarded(prev, case, control, None)
                require(json.loads(json.dumps(control)) == old[tag], "072 changed")
                resume(prev, case, result)
                require(bool(result["extra"]) == (case[-2] == "body"), "Unexpected search")
                if result["decision"] == "refused":
                    require("未启动" in result["feedback"], "Unclear stop")
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=result), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, result["decision"], flush=True)
            rec.add_metric("combined_landed", int(summary["combined"]["decision"] == "landed"), "count")
            rec.add_metric("additional_entries", sum(len(summary[c[0]]["extra"]) for c in cases), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Frozen controls, recovery dispatch and constraint audits completed.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
