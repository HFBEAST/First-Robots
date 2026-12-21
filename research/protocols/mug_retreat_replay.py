"""Isolate 081's missing retreat. No route selection or independent motion."""
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from research.protocols import mug_staged_backout as way
from research.protocols import mug_staged_commit as staged
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def cases(row, masks):
    est = row["observation"]
    nominal = (est["center_xy_m"], est["heading_deg"], est["tray"]["center_xy_m"])
    actual = (row["xy"], row["yaw"], row["tray"])
    require(masks[:2] == ["000", "111"] and sorted(masks) == ["".join(x) for x in product("01", repeat=3)],
            "Missing factorial controls")
    for mask in masks:
        yield mask, tuple(actual[i] if bit == "1" else nominal[i] for i, bit in enumerate(mask))
    seen = set()
    for i, probe in enumerate(row["lift_copies"]):
        seen.add((probe["camera"], probe["axis"], probe["sign"]))
        yield f"probe{i+1}", (np.add(nominal[0], probe["delta_m"]).tolist(), *nominal[1:])
    require(len(seen) == 8, "Missing camera copies")


def replay(params, source, tag, pose, result):
    base = params["task"]
    styles = {k: params["mug"]["fixture"][k] for k in ("body", "handle")}
    est, path = source["observation"], source["path"]
    physical = None if tag == "000" else pose
    task, model, data, phases = staged.setup(base, styles, est, path, physical)
    home, reverse = way.backout_task(base, styles, est, path, physical)
    sites = lambda t: {k: v for k, v in t.items() if k.endswith("_site_world_m")}
    result.update(pose=pose, approach=sites(task), retreat=sites(home),
                  initial_xy=task["cylinder"]["initial_center_world_m"][:2],
                  tray=task["tray_xy_m"], geom36=model.body(model.geom(36).bodyid[0]).name)
    require(result["initial_xy"] == pose[0] and result["tray"] == pose[2], "Scene drift")
    report, _ = staged.segment(model, data, task, phases, "lift")
    result.update(lift=staged.first_half(report), lifted_qpos=data.qpos.tolist())
    if tag in ("000", "111"):
        name = "nominal" if tag == "000" else "lift"
        require(result["lift"] == source[name], "Lift changed")
    if tag.startswith("probe"):
        old = source["lift_copies"][int(tag[5:])-1]
        require(all(v == old[k] for k, v in result["lift"].items()), "Camera copy drift")
    if result["lift"]["held"]:
        result["back"] = way.back(model, data, home, reverse)
        require(data.qpos.tolist() == result["lifted_qpos"], "Preview changed the source state")
    if tag in ("000", "111"):
        ref = source["nominal_back" if tag == "000" else "actual_back"]
        require(json.loads(json.dumps(result["back"])) == ref, "Way back changed")


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, _ = verified_result(exp["predecessor"], files)
    failure = exp["failure"]
    require(failure in state["failed_runs"], "Expected preserved stop")
    runfile = ROOT / f"research/runs/{failure}.json"
    report = ROOT / f"research/reports/{failure}.result.json"
    files.extend([runfile, report])
    failed = read_json(runfile)
    require(not failed["results"]["passed"] and not failed["code"]["dirty_at_start"], "Expected failed control")
    source = read_json(report)["observations"]["rows"]["combined"]
    require(source["decision"] == "holding" and len(source["lift_copies"]) == 8, "Wrong failure")
    for item in failed["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    params = dict(manifest["execution"]["parameters"], experiment=exp)
    inputs = list(cases(source, exp["masks"]))
    summary = dict(unfinished=[k for k, _ in inputs], rows={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, params, files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for tag, pose in inputs:
                row = summary["rows"][tag] = {}
                replay(params, source, tag, pose, row)
                gold = summary["rows"]["000"]
                require(all(row[key] == gold[key] for key in ("approach", "retreat", "geom36")), "Command drift")
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, row.get("back", row["lift"])["reason"], flush=True)
            rec.add_metric("probe_returns", sum(summary["rows"][k].get("back", {}).get("placed", False)
                                               for k, _ in inputs[8:]), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Reproduce both 081 controls and replay all fixed-input combinations.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
