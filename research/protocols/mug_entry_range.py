"""Bounded continuation of a single observation after exhausting the original planner."""
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from research.protocols import mug_single_plan as planner
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_more_distances import groups
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def extend(params, selection, est, limit, checkpoint):
    """Resume the existing spacing rule lazily. No target entry or fixture coordinates."""
    last = selection["selected"]
    for last in groups(params, selection, est):
        yield last
    for index in range(limit):
        checkpoint(index)
        # With only the last tier in the scan, groups generates exactly its successor.
        if last["radii"] <= params["frozen"]["planner"]["tangent_radii"][0] / params["experiment"]["tiers"]:
            return
        last, = groups(params, dict(selected=last, scans=[last]), est)
        yield last


def verify_prefix(row, baseline):
    expected = {k: v for k, v in baseline.items() if k not in ("feedback", "decision", "timing")}
    actual = json.loads(json.dumps(row, allow_nan=False))
    require(baseline["decision"] == "refused" and actual == expected, "088 planning prefix changed")
    require(any(c["return"] for c in row["checks"]) and not any(map(planner.dual.qualified, row["checks"])),
            "Original retreat rejection not reproduced")


def validate_execution(row):
    if row["decision"] == "refused":
        require("未启动" in row["feedback"] and not {"path", "actual", "cancel"}.intersection(row)
                and not any(map(planner.dual.qualified, row["checks"])), "Invalid refusal")
        return
    require(row["decision"] == "landed", "Did not complete both branches")
    actual, cancel = row["actual"], row["cancel"]
    placed = actual["execution"]
    require(actual["lift"]["held"] and actual["actual_back"]["placed"] and len(actual["shifted"]) == 8
            and all(p["landed"] for p in actual["shifted"]) and placed["landed"] and not placed["stepped_contact"]
            and placed["forces_n"]["tray_support_force_n"] > 0 and cancel["placed"]
            and cancel["forces_n"]["floor_support_force_n"] > 0, "Missing execution evidence")


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    manifest, audit = verified_result(exp["predecessor"], files)
    params = manifest["execution"]["parameters"].copy()
    old, original = verified_result(params.pop("experiment")["predecessor"], files)
    key = exp["case"]
    case = original["rows"][key]
    baseline = case["integrated"]
    require(not audit["unfinished"] and not audit["rows"][key]["differences"], "Unverified prefix")
    require(params == {k: v for k, v in old["execution"]["parameters"].items() if k != "experiment"}
            and case["physical"] == exp["physical"] and baseline["text"] == exp["command"], "Input drift")
    source = old["execution"]["parameters"]["experiment"]
    settings = read_json(ROOT / source["settings"])
    settings["grid"] = source["grid"]
    require(settings == params, "Settings changed")
    params = settings
    for item in manifest["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py":
                files.append(path)
    row = {}
    summary = dict(rows={key: row}, boundaries=[])
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"

    def save(stage):
        item = dict(stage=stage, groups=len(row.get("groups", [])), attempts=len(row.get("attempts", [])),
                    checks=len(row.get("checks", [])), decision=row.get("decision"))
        summary["boundaries"].append(item)
        with progress.open("a", encoding="utf8", newline="\n") as stream:
            print(json.dumps(item), file=stream)
        print(item, flush=True)

    def checkpoint(index):
        if index == 0:
            verify_prefix(row, baseline)
        save(f"before_extension_{index + 1}")

    def expanded(settings, selection, est):
        yield from extend(settings, selection, est, exp["extra_tiers"], checkpoint)

    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)
        try:
            with patch.object(planner, "groups", expanded):
                cameras = planner.plan_once(params, exp["physical"], exp["command"], row)
            save("planned")
            require(summary["boundaries"][0]["stage"] == "before_extension_1", "Missing baseline")
            radii = [g["radii"] for g in row["groups"][len(baseline["groups"]):]]
            expected = exp["expected_radii"]
            require(radii and radii == expected[:len(radii)] and
                    (row["decision"] == "ready" or radii == expected), "Incomplete search")
            if row["decision"] == "ready":
                require(row["distance_radii"] == radii[-1], "Unexpected tier")
                planner.execute(params, exp["physical"], cameras, row)
            validate_execution(row)
            passed = True
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            print(summary["error"], flush=True)
            passed = False
        save("verified" if passed else "blocked")
        rec.add_artifact(progress)
        rec.add_metric("both_executed", int(passed and row["decision"] == "landed"), "count")
        finish_run(rec, summary, passed, "Exact 088 prefix, bounded extension, both branches verified or no dispatch.")
    if not passed:
        raise SystemExit("Preserve evidence. Do not repeat this ID.")
