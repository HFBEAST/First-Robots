"""Read-only measurements for frozen 059 previews. Diagnostic copies never select a motion."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from first_robots import grasping, held_prediction as held
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.mug_transfer_check import evaluate
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def contact_history(trace):
    fixed = trace["fixed_jaw_force_n"]
    moving = trace["moving_jaw_force_n"]
    close = np.flatnonzero(trace["phase"] == "close")
    touched = np.flatnonzero((fixed > 0) | (moving > 0))
    require(len(close) and len(touched), "Missing grip trace")
    first = int(touched[0])
    center = trace["cylinder_center_m"]
    both = close[(fixed[close] > 0) & (moving[close] > 0)]
    return dict(first_phase=str(trace["phase"][first]), first_step=first,
                first_forces_n=[float(fixed[first]), float(moving[first])],
                before_close_mm=float(np.linalg.norm(center[close[0]-1, :2] - center[0, :2]) * 1000),
                close_steps=len(close), opposed_steps=len(both),
                end_forces_n=[float(fixed[close[-1]]), float(moving[close[-1]])])


def probes(model, data, goal, duration, hold, contact_check, rejected):
    f, m = rejected["friction"], rejected["mass"]
    results = {}
    for label, friction, mass in (("nominal", 1, 1), ("friction_only", f, 1),
                                  ("mass_only", 1, m), ("joint", f, m)):
        event = held.rollout(held.perturbed(model, friction, mass), data, goal, duration, hold, contact_check)
        if event:
            require(event["event"] == "forbidden_actual_penetration", "Unexpected copy failure")
        results[label] = dict(friction=friction, mass=mass, stop=event)
    joint = results["joint"]["stop"]
    require(joint and joint["step"] == rejected["step"] and joint["event"] == rejected["event"]
            and joint["blocking_contacts"][:3] == rejected["blocking_contacts"], "Rejection drift")
    return results


def observe(base, styles, prev, frozen, case, row, logs):
    original, predict = grasping._simulate_scene, held.predict

    def monitor(model, data, task, check_contacts, **kwargs):
        if "via_site_world_m" not in task:
            return original(model, data, task, check_contacts, **kwargs)
        record = dict(entry=task["pregrasp_site_world_m"])

        def inspect(*args):
            rejected = predict(*args)
            if rejected:
                require("copies" not in record, "Multiple stops")
                record["copies"] = probes(*args, rejected)
            return rejected

        with patch.object(held, "predict", inspect):
            report, trace = original(model, data, task, check_contacts, **kwargs)
        record.update(reason=report["reason"], grip=contact_history(trace))
        logs.append(record)
        return report, trace

    with patch.object(grasping, "_simulate_scene", monitor):
        evaluate(base, styles, prev["grid"], frozen, case, row)
    attempts = row["attempts"][1:]
    require(len(attempts) == len(logs) == 9 and "execution" not in row, "Unexpected search")
    for t, log in zip(attempts, logs):
        require(t["reason"] == log["reason"] and t["path"]["entry"] == log["entry"], "Wrong trace")
        blocked = log["reason"].startswith("held_contact_predicted:")
        require(blocked == ("copies" in log) == (min(log["grip"]["end_forces_n"]) > 0), "Gate mismatch")


def alternatives(base, styles, prev, frozen, case, baseline, logs, exp, summary, save):
    require(baseline["decision"] == "refused" and baseline["part"] == "body", "Wrong fallback")
    hits = [log["copies"]["joint"]["stop"]["blocking_contacts"][0] for log in logs if "copies" in log]
    require(hits and all(h[0] == "handle_link_1" for h in hits), "Missing upper interference")
    start = styles["body"]["z_m"]
    center = base["cylinder"]["half_height_m"]
    require(center < start, "No downward interval")
    keys = exp["fractions"]
    for key, fraction in keys:
        z = start + (center-start)*fraction
        variant = dict(styles, body=dict(styles["body"], z_m=z))
        row = summary[key] = {}
        evaluate(base, variant, prev["grid"], frozen, case, row)
        require(row["observation"] == baseline["observation"], "Observation drift")
        target = [*baseline["attempts"][0]["site_m"][:2], z]
        require(all(a["site_m"] == target for a in row["attempts"]), "Grasp drift")
        save(key)
        if "execution" in row:
            for rest, _ in keys:
                if rest not in summary:
                    summary[rest] = dict(decision="not_attempted_after_execution")
                    save(rest)
            require(row["decision"] == "landed", "Execution mismatch, stop")
            return True
    return False


def combine(base, styles, prev, frozen, case, exp, summary, save):
    from research.protocols.mug_entry_limits import adaptive

    for key, _ in exp["fractions"]:
        control = summary[key]
        variant = dict(styles, body=dict(styles["body"], z_m=control["attempts"][0]["site_m"][2]))
        result = summary[key + "_entry"] = {}
        adaptive(base, variant, prev, frozen, case, exp, control, result, lambda tag: None)
        save(key + "_entry")
        if "execution" in result["adaptive"]:
            for rest, _ in exp["fractions"]:
                if rest + "_entry" not in summary:
                    summary[rest + "_entry"] = dict(decision="not_attempted_after_execution")
                    save(rest + "_entry")
            require(result["adaptive"]["decision"] == "landed", "Execution mismatch, stop")
            return True
    return False


def reverse_exit(base, styles, prev, frozen, case, exp, summary, save):
    for key, _ in exp["fractions"]:
        control = summary[key + "_entry"]
        original = control["adaptive"]
        hits = original["attempts"]
        i = next(i for i, t in enumerate(hits) if "release" in t.get("reached", []))
        path = hits[i]["path"]
        selected = control["selection"]["selected"]
        j = selected["sites"].index(path["entry"])
        planner = dict(frozen["planner"], tangent_radii=[selected["radii"]])
        settings = dict(frozen["exit"], tangent_radii=planner["tangent_radii"],
                        axis_radii=[planner["axis_radii"][j]])
        config = dict(frozen, planner=planner, exit=settings)
        variant = dict(styles, body=dict(styles["body"], z_m=hits[i]["site_m"][2]))
        row = summary[key + "_exit"] = dict(exit_settings=settings)
        evaluate(base, variant, prev["grid"], config, case, row)
        require(row["observation"] == original["observation"] and row["attempts"][:i+1] == hits[:i+1],
                "Pre-withdrawal drift")
        require(row.get("exit_unreachable") or len(row["attempts"]) > i+1, "Missing exit")
        save(key + "_exit")
        if "execution" in row:
            for rest, _ in exp["fractions"]:
                if rest + "_exit" not in summary:
                    summary[rest + "_exit"] = dict(decision="not_attempted_after_execution")
                    save(rest + "_exit")
            require(row["decision"] == "landed", "Execution mismatch, stop")
            return True
    return False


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
    case, = [c for c in prev["experiment"]["cases"] if c[0] == "yaw105"]
    summary = dict(unfinished=["baseline", "diagnosis"])
    _, prior = verified_result(exp["predecessor"], files)
    if exp["stage"] == "combine":
        source, _ = verified_result(exp["selector"], files)
        module = ROOT / "research/protocols/mug_entry_limits.py"
        item, = [i for i in source["inputs"] if ROOT / i["path"] == module]
        require("sha256:" + hashlib.sha256(module.read_bytes()).hexdigest() == item["sha256"]
                and exp["tiers"] == source["execution"]["parameters"]["experiment"]["tiers"], "061 drift")
        files.append(module)
        summary["unfinished"].extend(k + "_entry" for k, _ in exp["fractions"])
    if exp.get("reverse_exit"):
        summary["unfinished"].extend(k + "_exit" for k, _ in exp["fractions"])
    if exp["stage"] in ("height", "combine"):
        summary["unfinished"].extend(k for k, _ in exp["fractions"])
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
            row, logs = {}, []
            summary.update(baseline=row, diagnosis=logs)
            observe(base, styles, prev, frozen, case, row, logs)
            require(json.loads(json.dumps(row)) == old["rows"]["yaw105"], "059 not reproduced")
            save("baseline")
            blocked = [log["copies"] for log in logs if "copies" in log]
            rec.add_metric("no_opposed_at_end", len(logs)-len(blocked), "count")
            for label in ("nominal", "friction_only", "mass_only", "joint"):
                rec.add_metric(label, sum(bool(c[label]["stop"]) for c in blocked), "count")
            save("diagnosis")
            if exp["stage"] in ("height", "combine"):
                require(json.loads(json.dumps(logs)) == prior["diagnosis"], "063 changed")
                landed = alternatives(base, styles, prev, frozen, case, row, logs, exp, summary, save)
                if exp["stage"] == "combine":
                    require(not landed and all(json.loads(json.dumps(summary[k])) == prior[k]
                                               for k, _ in exp["fractions"]), "064 drift")
                    landed = combine(base, styles, prev, frozen, case, exp, summary, save)
                if exp.get("reverse_exit"):
                    require(not landed and all(json.loads(json.dumps(summary[k + "_entry"])) == prior[k + "_entry"]
                                               for k, _ in exp["fractions"]), "065 drift")
                    landed = reverse_exit(base, styles, prev, frozen, case, exp, summary, save)
                rec.add_metric("landed", int(landed), "count")
        except Exception as exc:
            summary.update(error=f"{type(exc).__name__}: {exc}", line=exc.__traceback__.tb_lineno)
            print(summary["error"], summary["line"], summary["unfinished"], flush=True)
        if progress.exists():
            rec.add_artifact(progress)
        passed = not summary["unfinished"] and "error" not in summary
        finish_run(rec, summary, passed, "Reproduced the 059 rejection and verified all registered checks.")
    if not passed:
        raise SystemExit("Preserve partial evidence. Do not repeat this ID.")
