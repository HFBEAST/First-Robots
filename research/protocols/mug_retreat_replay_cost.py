"""Causal replay of a failed put-back witness, before delivery probes, after nominal planning."""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from research.protocols import mug_staged_backout as way
from research.protocols import mug_staged_commit as staged
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_dual_route import qualified
from research.protocols.mug_entry_range import validate_execution
from research.protocols.mug_revision import require
from research.protocols.mug_single_plan import Previews
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def canonical(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def witness_inputs(params, est, path, pose, *, diagnostic=False):
    """Build the exact starting state and segment inputs. Never advance the simulator."""
    base, styles = params["task"], params["mug"]["fixture"]
    task, model, data, phases = staged.setup(base, styles, est, path, pose)
    home, reverse = way.backout_task(base, styles, est, path, pose)
    lift = phases[:4]  # Split slices through lift, including the optional via.
    require(lift[-1][0] == "lift" and not any(site in way.SECOND_HALF_SITES for _, site, _ in lift),
            "Unexpected lift inputs")
    for site in way.SECOND_HALF_SITES:
        task.pop(site, None)
    # The delivery-region XY applies after lift. The put-back has its own complete region.
    task["placement_region"]["center_world_m"][:2] = [None, None]
    compensation = task.get("heading_compensation", {})
    if not diagnostic and compensation.get("applied"):
        for field in ("place_heading_deg", "place_xy_m", "iterations", "residual_m", "shift_m"):
            compensation.pop(field)
    fields = mujoco.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mujoco.mj_stateSize(model, fields))
    mujoco.mj_getState(model, data, state, fields)
    return canonical([pose, state.tolist(), task, lift, home, reverse[4:]])


def isolate(params, row):
    """Reproduce the first 092 disagreement before evaluating any savings."""
    est = row["observation"]
    first, second = row["checks"][9:11]
    require(len(first["return"]) == 3 and not first["return"][-1]["placed"]
            and first["return"] == second["return"], "Missing 092 rejection")
    pose = [first["delivery"][1]["center"], est["heading_deg"], est["tray"]["center_xy_m"]]
    left, right = first["path"], second["path"]
    raw = [json.loads(witness_inputs(params, est, p, pose, diagnostic=True)) for p in (left, right)]
    notes = [inputs[2].pop("heading_compensation") for inputs in raw]
    require(raw[0] == raw[1] and notes[0] != notes[1], "Unexpected 092 discrepancy")
    signature = witness_inputs(params, est, left, pose)
    require(signature == witness_inputs(params, est, right, pose), "Unresolved 092 discrepancy")
    require(signature != witness_inputs(params, est, dict(right, via=None), pose), "Lost via sensitivity")
    return dict(indices=[10, 11], delivery_notes=notes, matched=True, changed_via_matched=False)


def count(memo):
    return dict(requests=dict(memo.calls), hits=dict(memo.hits), computed=dict(memo.calls - memo.hits))


def probe(memo, est, check):
    """Account for each recorded request using the original cache and exact key."""
    path, delivery, back = check["path"], check["delivery"], check["return"]
    require(1 <= len(delivery) <= 8 and all(p["landed"] for p in delivery[:-1]), "Invalid delivery prefix")
    require(bool(back) == delivery[-1]["landed"], "Missing or premature retreat")
    poses = [None]
    for p in delivery:
        pose = [p["center"], est["heading_deg"], est["tray"]["center_xy_m"]]
        poses.append(pose)
        value = memo.get("delivery", [path, pose], lambda: p)
        require(value == p, "Conflicting delivery result")
    if not back:
        return None
    require(len(delivery) == 8 and len(back) <= 9 and all(p["placed"] for p in back[:-1]), "Invalid retreat")
    for pose, outcome in zip(poses, back):
        value = memo.get("return", [path["entry"], path["via"], pose], lambda: outcome)
        require(value == outcome, "Conflicting retreat result")
    require(not back[-1]["placed"] or qualified(check), "Incomplete success")
    return poses[len(back)-1]


def guarded_prefix(memo, est, path, samples, prior):
    """Only inspect offsets through the failed return copy, in the original order."""
    limit = len(prior["outcomes"]) - 1
    for i in range(limit):
        p = samples[i]
        pose = [p["center"], est["heading_deg"], est["tray"]["center_xy_m"]]
        require(memo.get("delivery", [path, pose], lambda: p) == p, "Conflicting prefix")
        if not p["landed"]:
            return ["delivery", i+1, p["reason"]]
    return ["return", limit, prior["outcomes"][-1]["reason"]]


def first_block(check):
    if check["return"]:
        return ["return", len(check["return"])-1, check["return"][-1]["reason"]]
    return ["delivery", len(check["delivery"]), check["delivery"][-1]["reason"]]


def replay(params, row, identify=witness_inputs, *, preserve=False):
    require(row["part"] == "body" and not row["center"] and not row["direct"]["landed"], "Scope drift")
    est = row["observation"]
    original, early = Previews(True), Previews(True)
    for memo in (original, early):
        for _ in range(row["calls"]["default"]):
            memo.get("default", row["part"], lambda: row["direct"])
        for a in row["attempts"]:
            require(memo.get("nominal", a["path"], lambda: a) == a, "Conflicting nominal result")
    require([a["path"] for a in row["attempts"] if a["reason"] == "pick_place_completed"]
            == [c["path"] for c in row["checks"]], "Nominal order changed")
    # Never share witnesses between commands, observations or rows.
    failed, skipped, winners = {}, [], []
    pattern, sources = [], []
    for index, check in enumerate(row["checks"], 1):
        path = check["path"]
        key = canonical([path["entry"], path["via"]])
        prior = failed.get(key)
        # Only the current path and an already witnessed failed offset inform this decision.
        prune = prior is not None and identify(params, est, path, prior["pose"]) == prior["inputs"]
        if prune and preserve:
            diagnosis = guarded_prefix(early, est, path, check["delivery"], prior)
            require(diagnosis == first_block(check), "Earliest failure changed")
        pose = probe(original, est, check)
        if check["return"]:
            mask = [(p["camera"], p["axis"], p["sign"], p["center"], p["delta_m"]) for p in check["delivery"]]
            if not pattern:
                pattern = mask
                require(len({tuple(p[:3]) for p in mask}) == 8, "Duplicate offsets")
            require(mask == pattern, "Offset set changed")
        if prune:
            require(not qualified(check), "Would discard a qualified path")
            if check["return"]:
                require(check["return"] == prior["outcomes"], "Retreat evidence changed")
            skipped.append(dict(index=index, source=prior["index"], delivery=len(check["delivery"]),
                                returns=len(check["return"]), original_reason=(check["return"] or check["delivery"])[-1]["reason"],
                                changed_destination=path.get("destination") != prior["path"].get("destination")))
            if preserve:
                skipped[-1]["diagnosis"] = diagnosis
                skipped[-1]["checked"] = diagnosis[1]
            continue
        hits = early.hits["return"]
        probe(early, est, check)
        if qualified(check):
            winners.append(index)
        elif check["return"]:
            require(early.hits["return"] == hits, "Failure not independently computed")
            inputs = identify(params, est, path, pose)
            failed[key] = dict(index=index, path=path, outcomes=check["return"], inputs=inputs, pose=pose)
            sources.append(dict(index=index, pose=pose, reason=check["return"][-1]["reason"],
                                inputs_sha256=hashlib.sha256(inputs.encode()).hexdigest()))
    require(original.calls == row["calls"] and original.hits == row["hits"], "Cache totals changed")
    require(winners == [i for i, c in enumerate(row["checks"], 1) if qualified(c)], "Changed qualification")
    if winners:
        chosen = row["checks"][winners[0]-1]
        require(winners == [len(row["checks"])] and chosen["path"] == row["path"] and row["decision"] == "landed"
                and row["feedback"] == row["actual"]["feedback"], "Selection or feedback changed")
    else:
        require(failed and row["decision"] == "refused" and row["feedback"] ==
                "有路线通过搬运检查，但放回桌面仍有受阻风险。未启动搬运。请调整杯把朝向后重新观察。", "Refusal changed")
    validate_execution(row)
    return dict(before=count(original), after=count(early), witnesses=sources, skipped=skipped,
                qualified=winners, decision=row["decision"], feedback=row["feedback"], path=row.get("path"))


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    require(exp["blocked"] in state["failed_runs"], "Missing 092 failure")
    files.append(ROOT / "research/runs" / (exp["blocked"] + ".json"))
    _, direct = verified_result(exp["predecessor"], files)
    later, transfer = verified_result(exp["transfer"], files)
    first, golden = verified_result(exp["golden"], files)
    earlier, controls = verified_result(exp["controls"], files)
    params = first["execution"]["parameters"]
    for manifest in (first, later, earlier):
        for key in ("task", "mug", "frozen", "frozen_strategy", "grid"):
            require(manifest["execution"]["parameters"][key] == params[key], "Planning settings changed")
        for item in manifest["inputs"]:
            name = item["path"]
            if name.startswith(("src/", "config/", "assets/", "research/protocols/")):
                path = ROOT / name
                require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
                if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py" and path not in files:
                    files.append(path)
    cases = {"cup_minus": golden["rows"]["cup_minus"]}
    cases.update({key: transfer["rows"][key]["plan"] for key in ("cup_plus", "tray_minus", "tray_plus")})
    summary = dict(unfinished=list(cases), rows={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        for key, row in cases.items():
            result = summary["rows"][key] = {}
            try:
                old = controls["rows"][key]["integrated"]
                if key == "cup_minus":
                    summary["isolation"] = isolate(params, old)
                for field in ("observation", "text", "direct", "part", "center", "selection"):
                    require(row[field] == old[field], f"Different {field}")
                for field in ("groups", "attempts", "checks"):
                    require(row[field][:len(old[field])] == old[field], f"Different {field} prefix")
                for label, data in (("refusal", old), ("extended", row)):
                    current = result[label] = replay(params, data, preserve=True)
                    prior = direct["rows"][key][label]
                    for field in ("before", "witnesses", "qualified", "decision", "path", "feedback"):
                        require(current[field] == prior[field], f"093 drift in {field}")
                    require([{k: v for k, v in item.items() if k not in ("diagnosis", "checked")}
                             for item in current["skipped"]] == prior["skipped"], "Changed witness matches")
                require(old["decision"] == "refused" and row["decision"] == "landed", "Control outcome")
                n = len(old["checks"])
                for field in ("witnesses", "skipped"):
                    require(result["refusal"][field] == [v for v in result["extended"][field] if v["index"] <= n],
                            "Prefix decisions depend on later outcomes")
                summary["unfinished"].remove(key)
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {exc}"
            with progress.open("a", encoding="utf8", newline="\n") as stream:
                print(json.dumps(dict(tag=key, row=result), ensure_ascii=False, allow_nan=False), file=stream)
            print(key, result.get("error", "verified"), flush=True)
            if "error" in result:
                break
        rec.add_artifact(progress)
        passed = not summary["unfinished"]
        rec.add_metric("verified_pairs", len(cases)-len(summary["unfinished"]), "count")
        if passed:
            for stage in ("before", "after"):
                total = sum(sum(v["extended"][stage]["computed"].values()) for v in summary["rows"].values())
                rec.add_metric(stage + "_uncached_previews", total, "count")
        finish_run(rec, summary, passed, "Preserve first failure branch, offset, reason, four selections and four refusal controls.")
    if not passed:
        raise SystemExit("Keep partial evidence and inspect the first contradiction.")
