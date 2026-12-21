"""Paired end-state predictions on identical pre-lift uncertainty copies. Diagnostic only."""
from copy import copy
import hashlib
import json
from pathlib import Path

from research.protocols import mug_staged_backout as way
from research.protocols import mug_staged_commit as staged
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def category(forward, back):
    if forward["landed"]:
        return "both" if back["placed"] else "tray_only"
    return "table_only" if back["placed"] else "neither"


def paired(params, ref, height, pose, previous_lift, previous_back, row):
    base = params["task"]
    styles = {k: params["mug"]["fixture"][k] for k in ("body", "handle")}
    styles["body"] = dict(styles["body"], z_m=height)
    est, path = ref["observation"], ref["path"]
    t, m, d, ph = staged.setup(base, styles, est, path, pose)
    report, _ = staged.segment(m, d, t, ph, "lift")
    row.update(pose=pose, height=height, lift=staged.first_half(report))
    require(row["lift"]["held"] and all(previous_lift[k] == v for k, v in row["lift"].items()), "Lift drift")
    home, reverse = way.backout_task(base, styles, est, path, pose)
    state = (d.qpos.tolist(), d.qvel.tolist(), d.time)
    back = row["back"] = way.back(m, d, home, reverse)
    require(all(previous_back[k] == v for k, v in json.loads(json.dumps(back)).items()), "Return drift")
    report, trace = staged.segment(m, copy(d), t, ph, "place")
    row["forward"] = forward = staged.second_half(report, trace)
    require(state == (d.qpos.tolist(), d.qvel.tolist(), d.time), "State changed between previews")
    row["category"] = category(forward, back)


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, replay = verified_result(exp["predecessor"], files)
    _, controls = verified_result(exp["controls"], files)
    _, lifts = verified_result(exp["lifts"], files)
    _, references = verified_result(exp["reference"], files)
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    params = dict(manifest["execution"]["parameters"], experiment=exp)
    require(exp["tags"] == ["combined", "angle_a", "near", "yaw105", "tray_x"], "Case set")
    inputs = [(tag, i) for tag in exp["tags"] for i in range(8)]
    summary = dict(unfinished=[f"{tag}_{i+1}" for tag, i in inputs], rows={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, params, files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for name, i in inputs:
                tag = f"{name}_{i+1}"
                row = summary["rows"][tag] = {}
                ref = references[name]
                est = ref["observation"]
                if name == "combined":
                    old = replay["rows"][f"probe{i+1}"]
                    height = ref["path"]["entry"][2]
                    pose, lift, back = old["pose"], old["lift"], old["back"]
                else:
                    old = controls["rows"][name]
                    height = old["grasp_z_m"]
                    lift = lifts["rows"][name]["first_half_copies"][i]
                    pose = [lift["center"], est["heading_deg"], est["tray"]["center_xy_m"]]
                    back = old["way_back"]["copies"][i]
                paired(params, ref, height, pose, lift, back, row)
                if i < len(ref["samples"]):
                    check073 = ref["samples"][i]
                    require(check073["center"] == pose[0] and all(check073[k] == row["forward"][k]
                            for k in ("reason", "landed")), "073 forward drift")
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                summary["unfinished"].remove(tag)
                print(tag, row["category"], flush=True)
            for key in ("both", "tray_only", "table_only", "neither"):
                rec.add_metric(key, sum(v["category"] == key for v in summary["rows"].values()), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "All paired simulations and archived control checks completed.")
    if not passed:
        raise SystemExit("Preserve evidence and do not repeat this ID.")
