"""Replay 039 with its original responses and compare every event except one message."""
import json

from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_heading_session import session_case
from research.protocols.mug_revision import checked_trace, require
from research.protocols.mug_tray_dialogue import inputs
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = inputs(__file__) + [ROOT / "research/protocols" / f"{name}.py" for name in
                               ("check_handoff", "mug_heading_session", "mug_tray_dialogue", "mug_heading")]
    files.append(ROOT / "research/handoff.json")
    parent, observations = verified_result(exp["predecessor"], files)
    prior = observations["live"]
    original = prior["rotated"]
    reference = checked_trace(parent, original["trace"], files)
    base = parent["execution"]["parameters"]
    case = base["experiment"]["cases"][-1]
    require(case[0] == "rotated" and not observations["unfinished"]
            and base["task"] == read_json(ROOT / "config/sim_pick_place.json"), "Review 039")
    params = dict(experiment=exp, task=base["task"], archived_case=case, source="039 archived Astra replies")
    row = {}
    result = dict(replay=row, compared_arrays=sorted(reference), verified=False)

    def replay(text, context):
        turn = original["turns"][0]
        require(text == turn["input"] and context == turn["context"], "Different replan input")
        return turn["model"]

    with start_run(script, config, params, files, "Isolate the changed observation feedback from 039.") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        try:
            session_case(base, case, replay, row, reference, {}, prior)
            revised = row["rotation"]["changed"]["message"]
            previous = original["rotation"]["changed"]["message"]
            result["previous_message"] = previous
            require("托盘位置已改变" in previous and "已改变" not in revised
                    and all(word in revised for word in exp["required"]), "Incorrect attribution")
            comparison = json.loads(json.dumps(row, allow_nan=False))
            comparison["rotation"]["changed"]["message"] = previous
            require(comparison == {k: v for k, v in original.items() if k != "trace"}, "Other changes")
            result["verified"] = True
        except Exception as exc:
            result.update(error=type(exc).__name__, protocol_line=exc.__traceback__.tb_lineno)
        rec.add_metric("verified_replays", int(result["verified"]), "count")
        finish_run(rec, result, result["verified"], "Only revocation feedback differs. Identical trajectory.",
                   note="Deterministic simulation, null seed. Archived responses only. Pending review.")
    if not result["verified"]:
        raise SystemExit("Inspect the recorded feedback mismatch. Do not rerun.")
    print(previous, revised, len(reference), sep="\n")
