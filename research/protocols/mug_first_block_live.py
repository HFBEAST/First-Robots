"""097-098. Live counterexample: a candidate that shares a failed put-back but is itself blocked in delivery.

At mug X358 the 11th nominal pass fails its put-back at offset 2 and the 12th fails delivery at the same
offset with the same reason code. Excluding the 12th on the known put-back failure alone would blame the
wrong branch. The unchanged 096 planner runs live, once with and once without early exits. Workers receive
only the scene, command, tier limit and switch. The parent compares every field with 091 and 094, then,
outside the timing, replays the two failures to record which parts are predicted to touch.
097 dispatched nothing: its workers inherit PYTHONPATH and none was set. 098 sets it and imports the worker
before a run is registered, so a wrong launch environment no longer spends an ID.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from research.protocols import mug_dual_route as dual
from research.protocols import mug_live_retreat as live
from research.protocols import mug_live_retreat_study as study
from research.protocols import mug_staged_backout as way
from research.protocols import mug_staged_commit as staged
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_approach import rollout
from research.protocols.mug_retreat_replay_cost import first_block
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def counterexample(row, rule, early):
    """The source fails on return, the later candidate on delivery, at one offset with one reason code."""
    i, j, offset = rule["index"], rule["source"], rule["offset"]
    source, target = row["checks"][j-1], row["checks"][i-1]
    require(all(source["path"][k] == target["path"][k] for k in ("entry", "via"))
            and source["path"]["destination"] != target["path"]["destination"], "Not a shared retreat")
    known, own = first_block(source), first_block(target)
    require(known[:2] == ["return", offset] and own[:2] == ["delivery", offset] and known[2] == own[2]
            and target["return"] == [], "Counterexample missing")
    result = dict(source=known, target=own, checked=len(target["delivery"]))
    if early:
        event, = [e for e in row["early"] if e["index"] == i]
        require(event["source"] == j and event["diagnosis"] == own and event["checked"] == offset,
                "Wrong branch reported")
        # What excluding on the known put-back failure alone would have reported.
        result["direct_exclusion_would_report"] = known
    return result


def predicted_contact(report):
    stop = (report["phase_checkpoints"] or [{}])[-1].get("held_prediction")
    require(stop, "No held prediction")
    return dict(friction=stop["friction"], mass=stop["mass"], step=stop["step"],
                pairs=[list(c) for c in stop["blocking_contacts"]])


def attribute(params, row, index):
    """Replay one recorded failure from its own path and offset. Never fed back to a planner."""
    base, styles, est = params["task"], params["mug"]["fixture"], row["observation"]
    item = row["checks"][index-1]
    branch, offset, reason = first_block(item)
    pose = (None if not offset else
            (item["delivery"][offset-1]["center"], est["heading_deg"], est["tray"]["center_xy_m"]))
    if branch == "delivery":
        test = rollout(base, styles, est, item["path"], pose)
        require(test["reason"] == reason, "Delivery replay differs")
        report = dict(phase_checkpoints=test["checkpoints"])
    else:
        result, _ = dual.retreat(base, styles, est, item["path"], pose)
        require(json.loads(json.dumps(result)) == item["return"][-1], "Put-back replay differs")
        task, model, data, phases = staged.setup(base, styles, est, item["path"], pose)
        staged.segment(model, data, task, phases, "lift")
        home, reverse = way.backout_task(base, styles, est, item["path"], pose)
        report, _ = staged.segment(model, data, home, reverse, "return")
        require(report["reason"] == reason, "Put-back report differs")
    return dict(index=index, branch=branch, offset=offset, reason=reason, **predicted_contact(report))


def prepare_workers():
    """The frozen 096 worker inherits this environment. Fail here, before anything is registered."""
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", "import research.protocols.mug_live_retreat_study"],
                   check=True, cwd=ROOT)


def without(params, *names):
    return {k: v for k, v in params.items() if k not in names}


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    require(exp["failed_attempt"] in state["failed_runs"], "Missing 097 record")
    files.append(ROOT / "research/runs" / (exp["failed_attempt"] + ".json"))
    latest, paired = verified_result(exp["predecessor"], files)
    source, control = verified_result(exp["control"], files)
    audit, predictions = verified_result(exp["prediction"], files)
    params = without(source["execution"]["parameters"], "experiment", "policy")
    require(params == without(latest["execution"]["parameters"], "experiment", "trial")
            == without(audit["execution"]["parameters"], "experiment"), "Settings differ across 091, 094 and 096")
    require(not paired["unfinished"] and not control["unfinished"] and not predictions["unfinished"], "Open control")
    seen = set()
    for item in latest["inputs"] + source["inputs"] + audit["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")) and name not in seen:
            seen.add(name)
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py" and path not in files:
                files.append(path)
    require(Path(live.__file__) in files and Path(study.__file__) in files, "Planner is not the 096 version")
    key = exp["case"]
    policy = source["execution"]["parameters"]["policy"]
    trial = dict(physical=source["execution"]["parameters"]["experiment"]["cases"][key],
                 command=policy["command"], extra_tiers=policy["extra_tiers"])
    require(trial["extra_tiers"] == latest["execution"]["parameters"]["trial"]["extra_tiers"]
            and trial["command"] == latest["execution"]["parameters"]["trial"]["command"], "Planner limits changed")
    golden = control["rows"][key]["plan"]
    prediction = predictions["rows"][key]["extended"]
    rule = exp["counterexample"]
    require(golden["decision"] == "landed" and prediction["path"] == golden["path"], "Unmatched control")
    counterexample(golden, rule, False)
    jobs = dict(base=False, early=True)
    prepare_workers()
    summary = dict(unfinished=[*jobs, "attribution"], rows={}, counterexample={})
    progress = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, trial=trial, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        progress.parent.mkdir(parents=True)

        def save(tag, row):
            with progress.open("a", encoding="utf8", newline="\n") as stream:
                print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)

        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = {pool.submit(study.isolated, params, trial["physical"], trial["command"], trial["extra_tiers"],
                                   early): tag for tag, early in jobs.items()}
            for job in as_completed(pending):
                tag, row = pending[job], {}
                try:
                    row = job.result()
                    study.verify(row, golden, prediction, jobs[tag])
                    summary["counterexample"][tag] = counterexample(row, rule, jobs[tag])
                    summary["unfinished"].remove(tag)
                except subprocess.CalledProcessError as exc:
                    row["error"] = f"Worker exit {exc.returncode}"
                except subprocess.TimeoutExpired:
                    row["error"] = "Worker timeout"
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                summary["rows"][tag] = row
                save(tag, row)
                print(tag, row.get("error", "verified"), row.get("timing"), flush=True)
        if summary["unfinished"] == ["attribution"]:
            try:
                row = summary["rows"]["early"]
                summary["attribution"] = [attribute(params, row, rule[k]) for k in ("source", "index")]
                summary["unfinished"].remove("attribution")
            except Exception as exc:
                summary["error"] = f"{type(exc).__name__}: {exc}"
            save("attribution", summary.get("attribution", summary.get("error")))
            print(summary.get("attribution", summary.get("error")), flush=True)
        rec.add_artifact(progress)
        passed = not summary["unfinished"]
        if passed:
            summary["computed"] = {tag: sum(r["calls"].values()) - sum(r["hits"].values())
                                   for tag, r in summary["rows"].items()}
            for tag, count in summary["computed"].items():
                rec.add_metric("computed_" + tag, count, "count")
                rec.add_metric("wall_" + tag, summary["rows"][tag]["timing"]["wall_s"], "s")
        finish_run(rec, summary, passed, "Exact 091 decisions, 094 early exits, delivery branch kept for the counterexample.",
                   note="Deterministic simulation, null seed. One pair, timing is a single observation. Pending review.")
    if not passed:
        raise SystemExit("Preserve incomplete evidence. Do not repeat this ID.")
