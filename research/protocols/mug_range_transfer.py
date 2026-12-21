"""Test the unchanged 090 continuation on the other three 088 retreat refusals."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from research.protocols import mug_entry_range as frozen
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def check_decision(row, baseline, expected):
    added = row["groups"][len(baseline["groups"]):]
    radii = [g["radii"] for g in added]
    require(radii and radii == expected[:len(radii)], "Unexpected tier order")
    if row["decision"] == "ready":
        require(row["distance_radii"] == radii[-1], "Unexpected selection")
    else:
        require(row["decision"] == "refused" and radii == expected, "Search stopped early")
        require(row["feedback"] == baseline["feedback"] and "放回" in row["feedback"]
                and "未启动" in row["feedback"] and "重新观察" in row["feedback"], "Refusal mismatch")


def measure(params, key, physical, rule, baseline):
    planner = frozen.planner
    row, boundaries = {}, []
    result = dict(plan=row, boundaries=boundaries)

    def checkpoint(index):
        if index == 0:
            frozen.verify_prefix(row, baseline)
        boundaries.append(dict(groups=len(row["groups"]), attempts=len(row["attempts"]), checks=len(row["checks"])))
        print(key, "extension", index+1, boundaries[-1], flush=True)

    def expanded(settings, selection, est):
        yield from frozen.extend(settings, selection, est, rule["extra_tiers"], checkpoint)

    try:
        with patch.object(planner, "groups", expanded):
            cameras = planner.plan_once(params, physical, rule["command"], row)
        require(boundaries, "Missing prefix verification")
        check_decision(row, baseline, rule["expected_radii"])
        if row["decision"] == "ready":
            planner.execute(params, physical, cameras, row)
        frozen.validate_execution(row)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def isolated(*args):
    worker = """from contextlib import redirect_stdout
import json, sys
from research.protocols.mug_range_transfer import measure
with redirect_stdout(sys.stderr):
    result = measure(*json.load(sys.stdin))
print(json.dumps(result, ensure_ascii=False, allow_nan=False))
"""
    child = subprocess.run([sys.executable, "-B", "-X", "utf8", "-X", "faulthandler", "-c", worker],
                           input=json.dumps(args), stdout=subprocess.PIPE, encoding="utf8", timeout=3600, check=True)
    return json.loads(child.stdout)


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, golden = verified_result(exp["predecessor"], files)
    params = manifest["execution"]["parameters"].copy()
    rule = params.pop("experiment")
    frozen.validate_execution(golden["rows"][rule["case"]])
    require(golden["rows"][rule["case"]]["decision"] == "landed", "090 not recovered")
    audit, comparison = verified_result(rule["predecessor"], files)
    old, original = verified_result(audit["execution"]["parameters"]["experiment"]["predecessor"], files)
    source = old["execution"]["parameters"]["experiment"]
    settings = read_json(ROOT / source["settings"])
    settings["grid"] = source["grid"]
    require(settings == params and not comparison["unfinished"], "Settings or control drift")
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py" and path not in files:
                files.append(path)
    cases = exp["cases"]
    require(set(cases) == {"cup_plus", "tray_minus", "tray_plus"}, "Scope changed")
    policy = {k: rule[k] for k in ("extra_tiers", "expected_radii", "command")}
    for key, pose in cases.items():
        old_case = original["rows"][key]
        require(old_case["physical"] == pose and old_case["integrated"]["text"] == policy["command"]
                and not comparison["rows"][key]["differences"], "Unmatched case")
    summary = dict(unfinished=list(cases), rows={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(settings, experiment=exp, policy=policy), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {pool.submit(isolated, settings, k, v, policy, original["rows"][k]["integrated"]): k
                    for k, v in cases.items()}
            for job in as_completed(jobs):
                key = jobs[job]
                try:
                    result = job.result()
                except Exception as exc:
                    result = dict(error=f"{type(exc).__name__}: {exc}")
                summary["rows"][key] = result
                if "error" not in result:
                    summary["unfinished"].remove(key)
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=key, row=result), ensure_ascii=False, allow_nan=False), file=stream)
                print(key, result.get("error") or result["plan"]["decision"], flush=True)
        rec.add_artifact(progress)
        completed = sum("error" not in v and v["plan"]["decision"] == "landed" for v in summary["rows"].values())
        rec.add_metric("both_executed", completed, "count")
        rec.add_metric("verified", len(cases)-len(summary["unfinished"]), "count")
        passed = not summary["unfinished"]
        finish_run(rec, summary, passed, "All 088 prefixes match, frozen 090 extension, both branches or reasoned refusal.")
    if not passed:
        raise SystemExit("Keep partial evidence. Do not repeat this ID.")
