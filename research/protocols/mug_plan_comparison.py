"""Independent validation harness. Historical results are only available to the parent auditor."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import traceback

from research.protocols import mug_single_plan as planner
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def measure(params, case, reuse):
    tag, xy, yaw, tray, text = case
    physical = (xy, yaw, tray)
    row = {}
    try:
        cameras = planner.plan_once(params, physical, text, row, reuse)
        print(tag, reuse, "plan", row["decision"], row["timing"], flush=True)
        if reuse:
            planner.execute(params, physical, cameras, row)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    return row


def compare(rows, tag, first, last, restricted):
    slow, fast = rows[tag + "_base"], rows[tag + "_reuse"]
    for key in ("attempts", "checks", "calls", "groups", "selection", "part", "center",
                "direct", "observation", "path", "entry_number", "distance_radii", "reverse"):
        require(slow.get(key) == fast.get(key), f"{tag} {key} changed")
    if tag == "no_body":
        require(fast["part"] == "handle" and not fast["attempts"] and not fast["checks"]
                and fast["direct"]["reason"] == restricted["reason"], "Forbidden fallback")
    else:
        a, b = first["rows"][tag], last["rows"][tag]
        require(a["observation"] == b["observation"] == fast["observation"], "Camera drift")
        for key in ("attempts", "checks"):
            common = 0
            while common < min(len(a[key]), len(b[key])) and a[key][common] == b[key][common]:
                common += 1
            expected = a[key] + b[key][common:]
            require(fast[key] == expected, f"{tag} historical {key} drift at prefix {common}")
        require(fast["decision"] == b["decision"] and fast.get("path") == b.get("path"), "Route drift")
        if tag == "combined":
            require(slow["decision"] == "ready" and fast["decision"] == "landed"
                    and fast["actual"] == b["actual"] and fast["cancel"] == b["cancel"], "Execution drift")
            require(fast["checks"][0]["path"] != fast["path"] and not fast["checks"][0]["delivery"][-1]["landed"],
                    "Holding hazard missed")
        else:
            require(all("destination" not in p["path"] for p in fast["attempts"]), "Center relaxed")
    if tag != "combined":
        require(slow["decision"] == fast["decision"] == "refused" and "未启动" in fast["feedback"]
                and "actual" not in fast and slow["feedback"] == fast["feedback"], "Refusal drift")
    return {name: dict(row["timing"], simulations=sum(row["calls"].values())-sum(row["hits"].values()))
            for name, row in (("base", slow), ("reuse", fast))}


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), Path(planner.__file__), ROOT / "research/handoff.json", ROOT / exp["settings"]]
    manifest, last = verified_result(exp["predecessor"], files)
    _, first = verified_result(exp["initial"], files)
    _, old = verified_result(exp["constraint"], files)
    restricted = old["no_body"]["control"]["before"]["control"]["rows"]["baseline"]["attempts"][0]
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    params = read_json(ROOT / exp["settings"])
    cases = exp["cases"]
    tags = [case[0] for case in cases]
    require(tags == ["combined", "center", "no_body"], "Control order")
    jobs = {case[0] + ("_reuse" if reuse else "_base"): (case, reuse) for case in cases for reuse in (False, True)}
    summary = dict(unfinished=list(jobs), rows={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
                futures = {pool.submit(measure, params, *job): key for key, job in jobs.items()}
                for future in as_completed(futures):
                    key = futures[future]
                    row = summary["rows"][key] = future.result()
                    with progress.open("a", encoding="utf8", newline="\n") as stream:
                        print(json.dumps(dict(tag=key, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                    if "error" not in row:
                        summary["unfinished"].remove(key)
                    print(key, row.get("error", row.get("decision")), flush=True)
            require(not summary["unfinished"], "Worker failure")
            timings = summary["timings"] = {}
            for tag in tags:
                timings[tag] = compare(summary["rows"], tag, first, last, restricted)
            for mode in ("base", "reuse"):
                rec.add_metric(mode + "_previews", sum(t[mode]["simulations"] for t in timings.values()), "count")
                rec.add_metric(mode + "_wall_sum", sum(t[mode]["wall_s"] for t in timings.values()), "s")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            traceback.print_exc()
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Reproduce merged old search, constraints and both executions with local memoization.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
