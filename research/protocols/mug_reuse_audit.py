"""Hold the six observed cases fixed, disable preview reuse, and compare before execution."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def expected_plan(previous):
    # Execution replaces "ready" with the terminal decision and feedback in 088.
    plan = {k: v for k, v in previous.items() if k not in ("hits", "timing")}
    if previous["decision"] == "landed":
        require(previous["actual"]["execution"]["landed"] and previous["cancel"]["placed"], "Invalid 088 outcome")
        for key in ("actual", "cancel", "feedback", "center_error_mm"):
            del plan[key]
        plan["decision"] = "ready"
    else:
        require(previous["decision"] == "refused" and "actual" not in plan, "Unexpected 088 outcome")
    return plan


def compare(previous, new):
    require(not new["hits"] and "actual" not in new and "cancel" not in new, "Unexpected reuse or dispatch")
    expected = expected_plan(previous)
    observed = {k: v for k, v in new.items() if k not in ("hits", "timing")}
    return sorted(k for k in set(expected) | set(observed)
                  if k not in expected or k not in observed or expected[k] != observed[k])


def isolated(params, case, command):
    tag, dx, tx, yaw = case
    grid = params["grid"]
    xy = [grid["source_xy_m"][0] + dx/1000, grid["source_xy_m"][1]]
    tray = [grid["trays"]["opposite"][0] + tx/1000, grid["trays"]["opposite"][1]]
    worker = """import json,sys
from research.protocols.mug_plan_comparison import measure
print(json.dumps(measure(*json.load(sys.stdin), False), ensure_ascii=False, allow_nan=False))
"""
    process = subprocess.run([sys.executable, "-B", "-X", "utf8", "-X", "faulthandler", "-c", worker],
                             input=json.dumps([params, [tag, xy, yaw, tray, command]]), text=True,
                             encoding="utf8", errors="replace", capture_output=True, timeout=3600)
    if process.returncode:
        print(tag, process.stderr[-900:], flush=True)
        raise RuntimeError(f"Child exit {process.returncode}")
    return json.loads(process.stdout.splitlines()[-1])


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, validated = verified_result(exp["predecessor"], files)
    params = manifest["execution"]["parameters"]
    source = params["experiment"]
    cases = source["cases"]
    original = read_json(ROOT / source["source"])
    require(cases == original["cases"][2:] and len(cases) == 6, "081 variants changed")
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    settings = read_json(ROOT / source["settings"])
    settings["grid"] = source["grid"]
    summary = dict(unfinished=[case[0] for case in cases], rows={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(settings, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = {pool.submit(isolated, settings, case, original["command"]): case[0] for case in cases}
            for future in as_completed(jobs):
                tag = jobs[future]
                row = summary["rows"][tag] = {}
                try:
                    new = row["plan"] = future.result()
                    require("error" not in new, new.get("error", "Missing plan"))
                    previous = validated["rows"][tag]["integrated"]
                    row["differences"] = compare(previous, new)
                    require(not row["differences"], "Changed planning evidence")
                    summary["unfinished"].remove(tag)
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                print(tag, row.get("error", "matched"), row.get("plan", {}).get("timing"), flush=True)
        rec.add_artifact(progress)
        rec.add_metric("matched", len(cases)-len(summary["unfinished"]), "count")
        passed = not summary["unfinished"]
        finish_run(rec, summary, passed, "Six uncached plans identical to 088 before execution; no dispatch.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
