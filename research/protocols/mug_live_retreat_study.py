"""Paired live timings. Only the parent compares against historical evidence."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from research.protocols import mug_live_retreat as live
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_dual_route import qualified
from research.protocols.mug_retreat_replay_cost import first_block
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def measure(params, physical, text, tiers, early):
    row = {}
    try:
        cameras = live.plan_once(params, physical, text, row, tiers, early=early)
        print("early", early, row["decision"], row["timing"], flush=True)
        live.search.planner.execute(params, physical, cameras, row)
        live.search.validate_execution(row)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def isolated(*args):
    worker = """from contextlib import redirect_stdout
import json, sys
from research.protocols.mug_live_retreat_study import measure
with redirect_stdout(sys.stderr):
    row = measure(*json.load(sys.stdin))
print(json.dumps(row, ensure_ascii=False, allow_nan=False))
"""
    child = subprocess.run([sys.executable, "-B", "-X", "utf8", "-X", "faulthandler", "-c", worker],
                           input=json.dumps(args), stdout=subprocess.PIPE, encoding="utf8", timeout=3600, check=True)
    return json.loads(child.stdout)


def verify(row, golden, prediction, early):
    require("error" not in row, row.get("error", "Run failed"))
    require(row["decision"] == "landed" and row["timing"]["wall_s"] > 0, "Incomplete execution")
    live.search.validate_execution(row)
    expected = deepcopy(golden)
    expected.pop("timing")
    counts = prediction["after" if early else "before"]
    expected.update(calls=counts["requests"], hits=counts["hits"])
    if early:
        events = expected["early"] = []
        witnesses = {w["index"]: w for w in prediction["witnesses"]}
        for skip in prediction["skipped"]:
            i, j = skip["index"], skip["source"]
            old, new = golden["checks"][i-1], row["checks"][i-1]
            source = row["checks"][j-1]
            require(j < i and source == golden["checks"][j-1] and source["return"]
                    and not source["return"][-1]["placed"], "Invalid retreat source")
            require(not qualified(old) and not qualified(new) and first_block(old) == skip["diagnosis"],
                    "Diagnostic drift")
            events.append(dict(index=i, source=j, checked=skip["checked"], diagnosis=first_block(old),
                               inputs_sha256=witnesses[j]["inputs_sha256"]))
            expected["checks"][i-1] = dict(old, delivery=old["delivery"][:skip["checked"]], **{"return": []})
    actual = {k: v for k, v in row.items() if k != "timing"}
    drift = [k for k in set(expected) | set(actual) if k not in expected or k not in actual or expected[k] != actual[k]]
    require(not drift, f"Changed evidence: {sorted(drift)}")
    require([i for i, c in enumerate(row["checks"], 1) if qualified(c)] == prediction["qualified"],
            "Changed eligible set")


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), Path(live.__file__), ROOT / "research/handoff.json"]
    require(exp["interrupted"] in state["failed_runs"], "Missing 095 interruption")
    files.append(ROOT / "research/runs" / (exp["interrupted"] + ".json"))
    audit, predictions = verified_result(exp["predecessor"], files)
    baseline, control = verified_result(exp["baseline"], files)
    params = baseline["execution"]["parameters"].copy()
    source = params.pop("experiment")
    golden = control["rows"][source["case"]]
    prediction = predictions["rows"][source["case"]]["extended"]
    require(golden["decision"] == "landed" and prediction["path"] == golden["path"] and
            not predictions["unfinished"] and all(params[k] == audit["execution"]["parameters"][k]
                                                  for k in params), "Unverified configuration")
    for item in audit["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    trial = {k: source[k] for k in ("physical", "command", "extra_tiers")}
    pairs = [{"base1": False, "early1": True}, {"early2": True, "base2": False}]
    jobs = {tag: flag for pair in pairs for tag, flag in pair.items()}
    summary = dict(unfinished=list(jobs), rows={}, pairs=[])
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, trial=trial, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for pair in pairs:
                pending = {pool.submit(isolated, params, trial["physical"], trial["command"], trial["extra_tiers"],
                                       early): tag for tag, early in pair.items()}
                for job in as_completed(pending):
                    tag = pending[job]
                    row = {}
                    try:
                        row = job.result()
                        verify(row, golden, prediction, jobs[tag])
                        summary["unfinished"].remove(tag)
                    except subprocess.CalledProcessError as exc:
                        row["error"] = f"Worker exit {exc.returncode}"
                    except subprocess.TimeoutExpired:
                        row["error"] = "Worker timeout"
                    except Exception as exc:
                        row["error"] = f"{type(exc).__name__}: {exc}"
                    summary["rows"][tag] = row
                    with progress.open("a", encoding="utf8", newline="\n") as stream:
                        print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                    print(tag, row.get("error", "verified"), row.get("timing"), flush=True)
                if any(tag in summary["unfinished"] for tag in pair):
                    break
        rec.add_artifact(progress)
        passed = not summary["unfinished"]
        rec.add_metric("verified", len(jobs)-len(summary["unfinished"]), "count")
        if passed:
            for i in ("1", "2"):
                a, b = [summary["rows"][name+i]["timing"]["wall_s"] for name in ("base", "early")]
                summary["pairs"].append(dict(base_s=a, early_s=b, saved_s=a-b))
                rec.add_metric("saved_"+i, a-b, "s")
            summary["both_faster"] = all(p["saved_s"] > 0 for p in summary["pairs"])
        finish_run(rec, summary, passed, "Exact reference decisions, preserved diagnostics and both execution branches.")
    if not passed:
        raise SystemExit("Preserve incomplete evidence and inspect before any further work.")
