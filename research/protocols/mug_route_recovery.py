"""Select an existing entry-distance search from a measured failure, with frozen 068 controls."""
import hashlib
import json
from pathlib import Path

from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_constraints import audit, investigate
from research.protocols.mug_entry_limits import adaptive
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def diagnose(row, count):
    """Only a complete set of unreachable entries authorizes another distance."""
    if row["decision"] != "refused" or "execution" in row:
        return "terminal"
    if row["part"] != "body":
        return "handle_only"
    nodes = row["screen"]["entries"]
    legal = [n for n in nodes if n["reachable"]]
    if not legal:
        require(count > 0 and len(nodes) == count and len(row["attempts"]) == 1, "Incomplete entry scan")
        return "no_joint_solution"
    if all(n["to_grasp"] is not None for n in legal):
        return "ingress_blocked"
    attempts = row["attempts"][1:]
    if attempts and all(t["reason"] == "no_opposed_jaw_contact:close" for t in attempts):
        return "no_opposed_contact"
    return "other"


def explain(row, cause):
    if cause != "ingress_blocked":
        return row["feedback"]
    pairs = [n["to_grasp"]["pair"] for n in row["screen"]["entries"] if n["reachable"]]
    if not all(any(str(g).startswith("handle_") for g in p[:2]) for p in pairs):
        return row["feedback"]
    prefix = "只考虑盘心，未改落点。" if row["center"] else ""
    return prefix + "夹爪能到达杯旁，但预演中从这些入口接近杯身都会碰杯把。未启动搬运，请调整杯把朝向后重试。"


def recover(prev, case, result):
    original = result["control"]
    first = original["rows"]["baseline"]
    planner = prev["frozen"]["planner"]
    count = len(planner["axis_radii"]) * len(planner["tangent_radii"]) * len(planner["dz_mm"])
    cause = diagnose(first, count) if original["last"] == "baseline" else "other"
    result.update(cause=cause, strategy="none", decision=original["decision"], feedback=original["feedback"])
    if cause != "no_joint_solution":
        if cause == "ingress_blocked":
            result["feedback"] = explain(first, cause)
        return
    result["strategy"] = "choose_distance"
    styles = {k: prev["mug"]["fixture"][k] for k in ("body", "handle")}
    adaptive(prev["task"], styles, prev, prev["frozen"], case, prev["experiment"], first, result,
             lambda key: print(case[0], key, flush=True))
    selection = result["selection"]
    row = result["adaptive"]
    best = selection["selected"]
    scans = selection["scans"]
    require(best == max((v for v in scans if v["count"]), key=lambda v: v["count"], default=None),
            "Wrong distance or tie break")
    if best:
        audit(row, case)
        require(best["radii"] < scans[0]["radii"], "Original distance reused")
        why = diagnose(row, count)
        result["feedback"] = explain(row, why)
    else:
        require(row["decision"] == "refused" and "execution" not in row and "未启动" in row["feedback"],
                "No solution must stop")
        result["feedback"] = row["feedback"]
    result["decision"] = row["decision"]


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
                recover(prev, case, result)
                require(result["cause"] == exp["expected"][tag], "Unexpected failure class")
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
