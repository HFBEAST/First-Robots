"""Freeze the 061 selector. Change only the physical cup X used to acquire the snapshot."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from first_robots.mug_vision import capture_mug_depth, estimate_handle_heading
from research.protocols import mug_approach as plan
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_entry_limits import choose_distance
from research.protocols.mug_revision import require
from research.protocols.mug_transfer_check import evaluate
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def select(base, styles, est, previous):
    task, model, _ = plan.scene(base, est, "body", plan.fixture_for(styles, est, "body"),
                                est["tray"]["center_xy_m"])
    return choose_distance(model, task, est["heading_deg"], previous["frozen"]["planner"],
                           previous["experiment"]["tiers"])


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, reference = verified_result(exp["predecessor"], files)
    prev = manifest["execution"]["parameters"]
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    base, grid = prev["task"], prev["grid"]
    styles = {k: prev["mug"]["fixture"][k] for k in ("body", "handle")}
    summary = dict(rows={}, unfinished=list(exp["dx_mm"]))
    require(summary["unfinished"][0] == prev["case"][1], "Reference must be first")
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    params = dict(prev, selector=prev["experiment"], experiment=exp)
    with start_run(script, config, params, files, "Does the frozen 061 selector respond to neighboring cup positions?") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for i, dx in enumerate(exp["dx_mm"]):
                key = f"dx_{dx}"
                case = list(prev["case"])
                case[:2] = [key, dx]
                xy = [grid["source_xy_m"][0] + dx / 1000, grid["source_xy_m"][1]]
                fixture = dict(deepcopy(base), tray_xy_m=grid["trays"]["opposite"])
                est = estimate_handle_heading(capture_mug_depth(fixture, xy, case[5]), with_tray=True)
                choice = select(base, styles, est, prev)
                row = summary["rows"][key] = dict(selection=choice, result={})
                result = row["result"]
                if choice["selected"] is None:
                    result.update(decision="refused", observation=est, feedback="未找到合法水平入口，未启动搬运。")
                else:
                    cfg = deepcopy(prev["frozen"])
                    cfg["planner"]["tangent_radii"] = [choice["selected"]["radii"]]
                    evaluate(base, styles, grid, cfg, case, result)
                    require(result["observation"] == est, "Snapshot drift")
                    for j, node in enumerate(result.get("screen", {}).get("entries", [])):
                        require(node["site"] == choice["selected"]["sites"][j]
                                and node["reachable"] == choice["selected"]["reachable"][j], "Selection ignored")
                if i == 0:
                    require(choice == reference["selection"] and result == reference["adaptive"], "061 not reproduced")
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=key, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(dx)
                print(key, [s["count"] for s in choice["scans"]], result["decision"], result["feedback"], flush=True)
                if result["decision"] == "execution_failed":
                    break
            rec.add_metric("neighbors_landed", sum(row["result"]["decision"] == "landed"
                           for row in list(summary["rows"].values())[1:]), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "061 reference reproduced, registered neighboring outcomes logged.")
    if not passed:
        raise SystemExit("Preserve partial evidence. Do not repeat this ID.")
