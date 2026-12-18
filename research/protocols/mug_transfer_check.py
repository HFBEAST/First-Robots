"""059. Use the frozen 058 primitives without making its development outcomes preconditions."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re

from first_robots.mug_session import tray_contradiction, preview_explanation
from first_robots.mug_vision import capture_mug_depth, estimate_handle_heading
from research.protocols import mug_approach as plan
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_descent import trial
from research.protocols.mug_heading import settled_truth, wrap
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def intent(text):
    """Bounded literal commands only. Unknown or conflicting clauses never authorize a plan."""
    text = re.sub(r"[，,。\s]", "", text)
    match = re.fullmatch(r"(夹住杯身|禁止抓杯身|不要碰杯身)(放进托盘|必须放在盘心|必须放到托盘正中心)", text)
    if not match:
        return None
    part = "body" if match[1] == "夹住杯身" else "handle"
    if tray_contradiction(text, "杯身" if part == "body" else "杯把"):
        return None
    return part, match[2] != "放进托盘"


def candidates(base, styles, est, part, center, config, row):
    default = trial(base, styles, est, part)
    yield default
    if part != "body" or default["landed"]:
        return
    fixture = plan.fixture_for(styles, est, part)
    task, model, data = plan.scene(base, est, part, fixture, est["tray"]["center_xy_m"])
    row["screen"] = {}
    for path in plan.paths(task, model, data, est["heading_deg"], config["planner"], row["screen"]):
        entry = plan.rollout(base, styles, est, path)
        yield entry
        if entry["landed"]:
            return
        if "release" in entry["reached"]:
            break
        if len(row["attempts"]) - 1 >= config["planner"]["budget"]:
            return
    else:
        return
    # 058 has exactly one lateral withdrawal. Keep both original endpoints and ordering.
    sites = next(plan.exits(task, est["heading_deg"], config["exit"]))
    if any(plan.witness(model, task, s) is None for s in sites.values()):
        row["exit_unreachable"] = True
        return
    path = dict(path, **sites)
    lateral = plan.rollout(base, styles, est, path)
    require(lateral["checkpoints"][:len(entry["reached"][:9])] == entry["checkpoints"][:9],
            "Changed motion before withdrawal")
    yield lateral
    if center or lateral["landed"] or not lateral["blocking"] or lateral["blocking"][0][:2] != ["handle_grip", "tray_y1"]:
        return
    row["landing_checks"] = []
    for goal in plan.destinations(est, config["landing"], row["landing_checks"]):
        fixture["destination_xy_m"] = goal
        task, model, _ = plan.scene(base, est, part, fixture, est["tray"]["center_xy_m"])
        sites = next(plan.exits(task, est["heading_deg"], config["exit"]))
        missing = [k for k, s in sites.items() if plan.witness(model, task, s) is None]
        row["landing_checks"][-1]["unavailable"] = missing
        if missing:
            continue
        test = plan.rollout(base, styles, est, dict(path, destination=goal, **sites))
        require(test["checkpoints"][:6] == lateral["checkpoints"][:6], "Changed motion through lift")
        yield test
        if test["landed"]:
            return


def decide(base, styles, est, config, text, row):
    rule = intent(text)
    row.update(attempts=[], decision="refused", feedback="")
    if rule is None:
        row.update(decision="clarify", feedback="请明确抓取部位和是否必须放在盘心，未启动搬运。")
        return
    part, center = rule
    row.update(part=part, center=center)
    for test in candidates(base, styles, est, part, center, config, row):
        row["attempts"].append(test)
        require(test["part"] == part and not (center and "destination" in test.get("path", {})),
                "Disallowed preview")
        if test["landed"]:
            if center and test["error_mm"] != 0:
                row.update(decision="clarify", feedback=f"要求放在盘心。预演最终偏离盘心约 {test['error_mm']:.2f} 毫米，"
                           "未启动搬运。允许的最大偏差是多少毫米？")
            else:
                row["decision"] = "execute"
            return
    if part == "handle":
        why = preview_explanation(row["attempts"][0]["reason"])
        row["feedback"] = f"已禁止抓杯身。夹杯把时{why}，未启动搬运。请调整杯把朝向后重试。"
    elif len(row["attempts"]) == 1:
        row["feedback"] = "原夹身路线受阻，未找到通过两段检查的可达入口，未启动搬运。请调整杯子位置。"
    else:
        row["feedback"] = plan.feedback(dict(attempts=row["attempts"][1:]))
    if center:
        row["feedback"] = "只考虑盘心，未改落点。" + row["feedback"]


def evaluate(base, styles, grid, config, case, row):
    name, dx, dy, tx, ty, yaw, text, expected, strict = case
    xy = [grid["source_xy_m"][0] + dx / 1000, grid["source_xy_m"][1] + dy / 1000]
    tray = [grid["trays"]["opposite"][0] + tx / 1000, grid["trays"]["opposite"][1] + ty / 1000]
    fixture = dict(deepcopy(base), tray_xy_m=tray)
    row.update(text=text, xy=xy, tray=tray, yaw=yaw)
    pairs = capture_mug_depth(fixture, xy, yaw)
    est = estimate_handle_heading(pairs, with_tray=True)
    truth, _ = settled_truth(fixture, xy, yaw)
    require(abs(wrap(est["heading_deg"] - truth)) <= grid["perception_limit_deg"] and
            est["tray"]["landing_x_m"] == [est["tray"]["center_xy_m"][0]], "Perception drift")
    row["observation"] = deepcopy(est)
    est["bed_views"] = plan.observed_bed(pairs, est)
    decide(base, styles, est, config, text, row)
    tests = row["attempts"]
    require((row.get("part"), row.get("center")) == (expected, strict) and tests, "Command binding")
    require(all(t["part"] == expected and (not strict or "destination" not in t.get("path", {}))
                for t in tests), "Constraint violation")
    if row["decision"] != "execute":
        require("未启动" in row["feedback"], "Unclear refusal")
        return
    selected = tests[-1]
    require(selected["landed"] and not any(t["landed"] for t in tests[:-1]), "Selection order")
    physical = (xy, yaw, tray)
    result = (plan.rollout(base, styles, est, selected["path"], physical) if "path" in selected
              else trial(base, styles, est, expected, physical))
    row["execution"] = result
    require(result["part"] == expected and result["sites"] == selected["sites"], "Execution target drift")
    if not result["landed"]:
        row.update(decision="execution_failed", feedback="预演通过，但独立仿真执行未通过验收，已停止，请检查杯子和夹爪。")
        return
    phases = {p["phase"]: p for p in result["checkpoints"]}
    for stage in ("close", "lift", "transfer"):
        contacts = phases[stage]["contacts"]
        require(contacts["mug_contact"] and all(s.startswith(expected + "_") for s in contacts["mug_contact"])
                and min(contacts["fixed_jaw_force_n"], contacts["moving_jaw_force_n"]) > 0, "Grip mismatch")
    final = phases["final_settle"]["cylinder_center_world_m"][:2]
    row["withdrawal_mm"] = 1000 * math.dist(final, phases["release"]["cylinder_center_world_m"][:2])
    row["center_error_mm"] = 1000 * math.dist(final, tray)
    row.update(decision="landed", feedback=f"已夹住{'杯把' if expected == 'handle' else '杯身'}放入托盘，夹爪已撤回。")
    require(not strict or row["center_error_mm"] == 0, "Strict center missed")

def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, old = verified_result(exp["predecessor"], files)
    previous = manifest["execution"]["parameters"]
    frozen = previous["experiment"]
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    base = previous["task"]
    styles = {p: previous["mug"]["fixture"][p] for p in ("handle", "body")}
    names = [c[0] for c in exp["cases"]]
    require(names[0] == "reference" and len(set(names)) == len(names), "Missing reference")
    summary = dict(rows={}, unfinished=names.copy())
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    params = dict(previous, experiment=exp, frozen=frozen)
    with start_run(script, config, params, files, "Transfer the frozen 058 approach and guard literal constraints") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            for case in exp["cases"]:
                key = case[0]
                row = summary["rows"][key] = {}
                evaluate(base, styles, previous["grid"], frozen, case, row)
                if key == "reference":
                    reference = old["conditions"]["yaw_90"]
                    require(row["attempts"][1:] == reference["attempts"] and
                            row.get("execution") == reference["execution"], "058 not reproduced")
                with progress.open("a", encoding="utf8", newline="\n") as stream:
                    print(json.dumps(dict(tag=key, row=row), allow_nan=False, ensure_ascii=False), file=stream)
                summary["unfinished"].remove(key)
                print(key, row["decision"], len(row["attempts"]), row["feedback"], flush=True)
            for label in ("landed", "refused", "clarify", "execution_failed"):
                rec.add_metric(label, sum(row["decision"] == label for row in summary["rows"].values()), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "058 reference reproduced. Each independent case logged including refusals and execution failures.")
    if not passed:
        raise SystemExit("Incomplete run. Preserve this ID.")
