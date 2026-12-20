"""Diagnostic copies of one frozen withdrawal. Never select or authorize a new movement."""
import hashlib
import json
from pathlib import Path

from research.protocols import mug_approach as plan
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def failed_route(rid, state, files):
    require(rid in state["failed_runs"], "Expected archived mismatch")
    source = ROOT / f"research/runs/{rid}.json"
    result = ROOT / f"research/reports/{rid}.result.json"
    manifest = read_json(source)
    item, = [i for i in manifest["artifacts"] if ROOT / i["path"] == result]
    require(not manifest["results"]["passed"] and manifest["code"]["dirty_at_start"] is False
            and "sha256:" + hashlib.sha256(result.read_bytes()).hexdigest() == item["sha256"], "Failure drift")
    files.extend([source, result])
    row = read_json(result)["observations"]["combined"]["adaptive"]
    require(row["decision"] == "execution_failed" and row["attempts"][-1]["landed"]
            and row["execution"]["reason"] == "forbidden_actual_penetration:withdraw", "Wrong mismatch")
    return row


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, old = verified_result(exp["predecessor"], files)
    params = manifest["execution"]["parameters"]
    row = failed_route(exp["failure"], state, files)
    require(row["observation"] == old["combined"]["rows"]["baseline"]["observation"], "Scene drift")
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    styles = {k: params["mug"]["fixture"][k] for k in ("body", "handle")}
    est = row["observation"]
    measured = (est["center_xy_m"], est["heading_deg"], est["tray"]["center_xy_m"])
    actual = (row["xy"], row["yaw"], row["tray"])
    accepted = row["attempts"][-1]
    summary = dict(unfinished=list(exp["masks"]))
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for tag in exp["masks"]:
                pose = tuple(actual[i] if bit == "1" else measured[i] for i, bit in enumerate(tag))
                test = plan.rollout(params["task"], styles, est, accepted["path"], None if tag == "000" else pose)
                summary[tag] = test
                require(test["sites"] == accepted["sites"], "Commands changed")
                if tag in ("000", "111"):
                    target = accepted if tag == "000" else row["execution"]
                    require(json.loads(json.dumps(test)) == target, f"Failed reproduction {tag}")
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=test), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, test["reason"], flush=True)
            rec.add_metric("diagnostic_landed", sum(summary[t]["landed"] for t in exp["masks"]), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Fixed-path controls and three-factor diagnostic copies complete.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
