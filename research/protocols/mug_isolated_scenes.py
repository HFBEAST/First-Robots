"""Independent validation harness. The six original 081 variants."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import traceback

from research.protocols import mug_single_plan as planner
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def compare_case(params, case, command):
    name, dx, tx, yaw = case
    grid = params["grid"]
    physical = ([grid["source_xy_m"][0] + dx/1000, grid["source_xy_m"][1]], yaw,
                [grid["trays"]["opposite"][0] + tx/1000, grid["trays"]["opposite"][1]])
    row = dict(case=case, physical=physical, integrated={}, original={})
    current, old = row["integrated"], row["original"]
    try:
        cameras = planner.plan_once(params, physical, command, current)
        print(name, "plan", current["decision"], current["timing"], flush=True)
        planner.execute(params, physical, cameras, current)
        require(current["decision"] in ("refused", "landed", "put_back"), "Unresolved current outcome")
        # Isolated reproduction of the two historical policies. Never supplies an action to the planner.
        planner.controls.assess(dict(params, experiment=dict(command=command)), case, None, old)
        require(old["observation"] == current["observation"] and
                (old["xy"], old["yaw"], old["tray"]) == physical, "Observation mismatch")
        if old["whole"] != "no_route":
            require(old["path"] == old["selection"]["attempts"][-1]["path"], "Old policy changed route")
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    return row


def isolated(params, case, command):
    import subprocess
    import sys
    worker = """import json,sys
from research.protocols.mug_isolated_scenes import compare_case
row=compare_case(*json.load(sys.stdin))
print(json.dumps(row,ensure_ascii=False,allow_nan=False))
"""
    process = subprocess.run([sys.executable, "-B", "-X", "utf8", "-X", "faulthandler", "-c", worker],
                             input=json.dumps([params, case, command]), text=True,
                             encoding="utf8", errors="replace", capture_output=True, timeout=3600)
    if process.returncode:
        print(case[0], process.returncode, process.stderr[-900:], flush=True)
        return dict(case=case, integrated={}, error=f"Child exit {process.returncode}")
    return json.loads(process.stdout.splitlines()[-1])


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    old_plan = ROOT / exp["source"]
    files = [Path(__file__), ROOT / "research/handoff.json", old_plan]
    require(exp["interrupted"] in state["failed_runs"], "Missing 087")
    files.append(ROOT / f"research/runs/{exp['interrupted']}.json")
    manifest, validated = verified_result(exp["predecessor"], files)
    require(validated["rows"]["combined_reuse"]["decision"] == "landed", "Missing paired validation")
    original = read_json(old_plan)
    cases = original["cases"][2:]
    require(cases == exp["cases"] and len(cases) == 6, "081 variants changed")
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    params = read_json(ROOT / exp["settings"])
    params["grid"] = exp["grid"]
    keys = [case[0] for case in cases]
    summary = dict(unfinished=keys.copy(), rows={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = {pool.submit(isolated, params, case, original["command"]): case[0] for case in cases}
                for future in as_completed(futures):
                    key = futures[future]
                    row = summary["rows"][key] = future.result()
                    with progress.open("a", encoding="utf8", newline="\n") as stream:
                        print(json.dumps(dict(tag=key, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                    if "error" not in row:
                        summary["unfinished"].remove(key)
                    print(key, row.get("error", row["integrated"].get("decision")), flush=True)
            require(not summary["unfinished"], "Missing or blocked comparisons")
            for key in ("landed", "refused", "put_back"):
                rec.add_metric(key, sum(r["integrated"]["decision"] == key for r in summary["rows"].values()), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            traceback.print_exc()
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Six fixed cases with independent planning and original same-route controls.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
