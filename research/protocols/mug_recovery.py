"""Replay frozen proposals and late confirmations in serial, isolated mug sessions."""
import json
from pathlib import Path

import numpy as np
from experiment_management.run import sha256_bytes

from first_robots.mug_session import MugSession, TrayScene
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.mug_tray_dialogue import check_placement, inputs
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def archive(rid, files):
    manifest, observations = verified_result(rid, files)
    path = ROOT / f"research/artifacts/{rid}/progress.jsonl"
    hashes = {a["path"]: a["sha256"] for a in manifest["artifacts"]}
    require(sha256_bytes(path.read_bytes()) == hashes[path.relative_to(ROOT).as_posix()], "Journal mismatch")
    files.append(path)
    lines = [json.loads(line) for line in path.read_text("utf8").splitlines()]
    pairs = {}
    for request, response in zip(lines[::2], lines[1::2], strict=True):
        key = request["attempt"]
        require(key == response["response"] and key not in pairs and response["raw"]["eos"], "Broken reply")
        pairs[key] = (request, response["raw"])
    return manifest["execution"]["parameters"], observations, pairs


def prepare(config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = inputs(__file__) + [ROOT / "research/protocols/mug_tray_dialogue.py",
                               ROOT / "research/protocols/check_handoff.py", ROOT / "research/handoff.json"]
    prior, results, damaged = archive(exp["damaged"], files)
    _, _, original = archive(exp["original"], files)
    _, _, questions = archive(exp["predecessor"], files)
    require(set(exp["corrections"]) == set(results["classes"]["contrary_ready"])
            and len(exp["corrections"]) == 4, "Missing 035 counterexample")
    question, reply = questions[exp["question"]]
    answer, _ = original[exp["answer"]]
    require(reply["text"].startswith("追问|无|") and "改夹杯身" in reply["text"]
            and answer["text"] == "杯子搬进托盘，只能抓杯身。", "Check question and answer")
    for field in ("observation", "previews"):
        require(question["context"][field] == answer["context"][field]
                == damaged[exp["recovery_source"]][0]["context"][field], "Recovery scene differs")
    jobs = [(k, action) for k in exp["corrections"] for action in ("cancel", "correct")]
    jobs.extend((exp["recovery_source"], action) for action in exp["branches"])
    require(exp["branches"] == ["decline", "fresh", "bound_delay", "plain_delay"], "Incomplete comparison")
    params = dict(experiment=exp, task=prior["task"], scene=prior["scenes"][exp["scene"]],
                  question=reply["text"], question_input=question["text"], proposal_source="archived_no_inference")
    return params, files, jobs, damaged, original


def replay(params, key, branch, damaged, original, row):
    exp = params["experiment"]
    name, index = key.rsplit("-", 1)
    prefix = [f"{name}-{i}" for i in range(int(index) + 1)]
    queue = [(exp["damaged"], k, *damaged[k]) for k in prefix]
    if branch == "correct":
        queue.append((exp["original"], key, *original[key]))
    elif branch in ("fresh", "bound_delay", "plain_delay"):
        queue.append((exp["original"], exp["answer"], *original[exp["answer"]]))

    def infer(text, context):
        source, turn_id, request, raw = queue.pop(0)
        observed = json.loads(json.dumps(context, allow_nan=False))
        fields = ("observation", "previews", "previous") if source == exp["damaged"] else ("observation", "previews")
        require(text == request["text"] and all(observed[f] == request["context"][f] for f in fields),
                "Input diverged from replay source")
        row["calls"].append(dict(source=source, key=turn_id, checked=list(fields)))
        return raw

    yaw = damaged[key][0]["context"]["observation"]["yaw"]
    session = MugSession(infer, yaw, contextual=True, tray=TrayScene(params["scene"]))

    def record(result, status):
        row["turns"].append(result)
        require(result["status"] == status and not result["motion_started"] and not result["completed"]
                and not session.trace and not session.closed, f"Expected inert {status}")

    for k in prefix:
        request, raw = damaged[k]
        record(session.turn(request["text"]), "ready")
        require(session.plan and session.plan.part == raw["text"].split("|")[-1], "Wrong initial proposal")
    old = session.plan
    row["old_revision"] = old.revision
    status, restriction = exp["corrections"][key] if branch == "correct" else ("cancelled", "不限")
    record(session.turn(original[key][0]["text"] if branch == "correct" else "取消"), status)
    require(session.plan is None and session.revision > old.revision and session.restriction == restriction,
            "Old plan or wrong restriction after edit")
    if key == "n_withdraw-1" or status == "cancelled":
        require(session.zone is None, "Destination survived withdrawal")
    if branch in exp["branches"]:
        row["external_question"] = params["question"]
        if branch == "decline":
            record(session.turn("取消"), "cancelled")
    if branch in ("cancel", "correct", "decline"):
        record(session.confirm(old), "stale_confirmation")
        record(session.turn("确认执行"), "no_plan")
        require(not queue and session.plan is None, "Unexpected remaining plan or reply")
        return session

    record(session.turn(original[exp["answer"]][0]["text"]), "ready")
    current = session.plan
    require(not queue and current is not old and current.revision > old.revision and current.zone == "托盘"
            and current.part == session.restriction == "杯身", "Answer not bound to a new plan")
    row["new_revision"] = current.revision
    if branch == "bound_delay":
        late = row["late"] = session.confirm(old)
        require(late["status"] == "stale_confirmation" and session.plan is current and not session.trace
                and not late["motion_started"] and not session.closed, "Late event consumed replacement")
    row["confirmation_origin"] = old.revision if branch == "plain_delay" else current.revision
    final = session.turn("确认执行") if branch == "plain_delay" else session.confirm(current)
    row["turns"].append(final)
    if branch == "plain_delay" and not final["motion_started"]:
        require(not session.trace and not final["completed"], "Inconsistent dispatch record")
    else:
        require(final["motion_started"] and final["revision"] == current.revision, "Wrong execution revision")
        check_placement(session, row, params["scene"])
    return session


def run(script, config):
    params, files, jobs, damaged, original = prepare(config)
    out = ROOT / "research/artifacts" / params["experiment"]["experiment_id"]
    summary = dict(conditions={}, unfinished=[f"{key}/{branch}" for key, branch in jobs])
    with start_run(script, config, params, files, "Test edited plans, answered clarification and late consent.") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        passed = False
        try:
            out.mkdir(parents=True)
            for key, branch in jobs:
                label = f"{key}/{branch}"
                row = summary["conditions"][label] = dict(turns=[], calls=[])
                session = replay(params, key, branch, damaged, original, row)
                if session.trace:
                    path = out / f"{branch}.npz"
                    np.savez_compressed(path, **session.trace)
                    rec.add_artifact(path)
                    row["trace"] = path.relative_to(ROOT).as_posix()
                if branch == "plain_delay":
                    summary["plain_delay_prevented"] = not row["turns"][-1]["motion_started"]
                summary["unfinished"].remove(label)
                print(label, [r["status"] for r in row["turns"]], flush=True)
            passed = not summary["unfinished"] and len(summary["conditions"]) == 12
        except Exception as exc:
            summary["error"] = repr(exc)
            print(summary["error"], summary["unfinished"], flush=True)
        rec.add_metric("complete_branches", len(jobs) - len(summary["unfinished"]), "count")
        finish_run(rec, summary, passed, "All replay gates and bound confirmations checked. Bare text outcome separate.")
    if not passed:
        raise SystemExit("Inspect partial replay before continuing. No retries.")
