"""Why a horizontal pregrasp is rejected. No excluded branch is issued as a command."""
import hashlib
import json
from pathlib import Path

from first_robots.simulation import ALL_JOINTS
from research.protocols import mug_approach as plan
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.mug_transfer_check import evaluate
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def audit(model, task, site):
    result = plan.analyze_horizontal_side_pose(model, site, task["side_pose_ik"], task["initial_qpos_rad"][5])
    require(result["status"] != "unresolved" and result["geometry_supported"], result["reason"])
    limits = result["geometry"]["joint_actuator_limits_rad"]
    for branch in result["branches"]:
        if branch["outcome"] == "outside_two_link_annulus":
            continue
        require(branch["fk_verified"], "Forward check failed")
        violations = [name for name, angle, (lo, hi) in zip(ALL_JOINTS, branch["qpos_rad"], limits, strict=True)
                      if not lo <= angle <= hi]
        require(violations == [v["joint"] for v in branch["excluded_joints"]], "Limit mismatch")
    return dict(site=site, status=result["status"], branches=result["branches"])


def diagnose(base, styles, frozen, row):
    est = row["observation"]
    task, model, _ = plan.scene(base, est, "body", plan.fixture_for(styles, est, "body"),
                                est["tray"]["center_xy_m"])
    sites = list(plan.entries(task, est["heading_deg"], frozen["planner"]))
    require(sites == [node["site"] for node in row["screen"]["entries"]] and len(sites) == 9,
            "Different entries")
    info = dict(limits={name: dict(joint=model.joint(name).range.tolist(),
                                   actuator=model.actuator(name).ctrlrange.tolist()) for name in ALL_JOINTS},
                bridge=audit(model, task, row["screen"]["bridges"][0]["site"]),
                grasp=audit(model, task, task["grasp_site_world_m"]))
    require(all(info[name]["status"] == "endpoint_reachable" for name in ("bridge", "grasp")),
            "Bridge or grasp differs")
    # Counterfactuals are diagnostic only. No pose from these controls enters the planner.
    info["observed"] = [audit(model, task, site) for site in sites]
    require(all(x["status"] == "endpoint_unreachable" for x in info["observed"]), "Unexpected admission")
    info["plus_x"] = [audit(model, task, [x + .015, y, z]) for x, y, z in sites]
    truth = dict(est, center_xy_m=row["xy"], heading_deg=row["yaw"])
    exact, _, _ = plan.scene(base, truth, "body", plan.fixture_for(styles, truth, "body"),
                              truth["tray"]["center_xy_m"])
    info["exact"] = [audit(model, task, site) for site in plan.entries(exact, row["yaw"], frozen["planner"])]
    return info


def choose_distance(model, task, heading, planner, tiers):
    """Maximize legal entries, keeping the longest tangent on ties. Only read the model and estimate."""
    best = None
    scans = []
    for count in range(tiers, 0, -1):
        distance = planner["tangent_radii"][0] * count / tiers
        settings = dict(planner, tangent_radii=[distance])
        sites = list(plan.entries(task, heading, settings))
        mask = [plan.witness(model, task, site) is not None for site in sites]
        scan = dict(radii=distance, sites=sites, reachable=mask, count=sum(mask))
        scans.append(scan)
        if scan["count"] and (best is None or scan["count"] > best["count"]):
            best = scan
        if all(mask):
            break
    return dict(scans=scans, selected=best)


def adaptive(base, styles, prev, frozen, case, exp, row, summary, save):
    estimate = row["observation"]
    task, model, _ = plan.scene(base, estimate, "body", plan.fixture_for(styles, estimate, "body"),
                                estimate["tray"]["center_xy_m"])
    selection = summary["selection"] = choose_distance(model, task, estimate["heading_deg"],
                                                       frozen["planner"], exp["tiers"])
    require(selection["scans"][0]["sites"] == [node["site"] for node in row["screen"]["entries"]]
            and selection["scans"][0]["count"] == 0, "Original entry set differs")
    save("selection")
    new = summary["adaptive"] = {}
    best = selection["selected"]
    if not best:
        new.update(decision="refused", feedback="当前腕姿下未找到关节范围内的侧面入口，未启动搬运。")
        save("adaptive")
        return
    config = dict(frozen, planner=dict(frozen["planner"], tangent_radii=[best["radii"]]))
    evaluate(base, styles, prev["grid"], config, case, new)
    require(new["observation"] == estimate and new["attempts"][0] == row["attempts"][0], "Scene drift")
    nodes = new["screen"]["entries"]
    require(nodes and [n["site"] for n in nodes] == best["sites"][:len(nodes)] and
            [n["reachable"] for n in nodes] == best["reachable"][:len(nodes)], "Selection ignored")
    passed = [n["site"] for n in nodes if any(t["blocked"] is None for t in n.get("to_entry", []))]
    for attempt in new["attempts"][1:]:
        require(attempt["path"]["entry"] in passed and attempt["site_m"] == row["attempts"][0]["site_m"],
                "Unscreened entry or grasp changed")
    if "execution" in new:
        require(new["execution"]["path"] == new["attempts"][-1]["path"], "Execution plan drift")
    save("adaptive")


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, old = verified_result(exp["reference"], files)
    prev = manifest["execution"]["parameters"]
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    base, frozen = prev["task"], prev["frozen"]
    styles = {k: prev["mug"]["fixture"][k] for k in ("body", "handle")}
    case, = [c for c in prev["experiment"]["cases"] if c[0] == "cup_nearer"]
    summary = dict(unfinished=["baseline", "diagnosis"])
    if exp["stage"] == "adaptive":
        _, diagnosis = verified_result(exp["predecessor"], files)
        summary["unfinished"].extend(["selection", "adaptive"])
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"

    def save(key):
        with progress.open("a", encoding="utf8", newline="\n") as stream:
            print(json.dumps(dict(tag=key, row=summary[key]), ensure_ascii=False, allow_nan=False), file=stream)
        summary["unfinished"].remove(key)
        print(key, "verified", flush=True)

    with start_run(script, config, dict(prev, experiment=exp, case=case), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            row = summary["baseline"] = {}
            evaluate(base, styles, prev["grid"], frozen, case, row)
            require(json.loads(json.dumps(row)) == old["rows"]["cup_nearer"], "059 not reproduced")
            save("baseline")
            info = summary["diagnosis"] = diagnose(base, styles, frozen, row)
            save("diagnosis")
            for group in ("observed", "plus_x", "exact"):
                rec.add_metric(group, sum(v["status"] == "endpoint_reachable" for v in info[group]), "count")
            if exp["stage"] == "adaptive":
                require(info == diagnosis["diagnosis"], "060 changed")
                adaptive(base, styles, prev, frozen, case, exp, row, summary, save)
                rec.add_metric("landed", int(summary["adaptive"]["decision"] == "landed"), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Reproduced the 059 rejection and verified all registered checks.")
    if not passed:
        raise SystemExit("Preserve partial evidence. Do not repeat this ID.")
