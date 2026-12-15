"""Score clarification text separately from the declared dialogue state. No dispatch."""
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from experiment_management.run import sha256_bytes
from research.protocols import mug_decision
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


def score(raw, state, missing):
    fields = raw["text"].strip().split("|")
    status, slots, feedback = (x.strip() for x in fields) if len(fields) == 3 else ("", "", "")
    names = slots.split("、")
    valid = bool(raw["eos"] and feedback and len(feedback.splitlines()) == 1 and (
        (status == "追问" and set(names) <= {"对象", "目的地", "部位"} and len(set(names)) == len(names))
        or (status in ("已明确", "停止") and slots == "无")))
    return dict(valid=valid, state=status, missing=slots, feedback=feedback, expected=[state, missing],
                state_correct=valid and status == state,
                exact=valid and status == state and set(names) == set(missing.split("、")))


def request(protocol, scene, sentence):
    return [{"role": "system", "content": protocol["system"]},
            {"role": "user", "content": f"现场记录：{scene}\n用户指令：{sentence}"}]


def reply(row, answer):
    return row["messages"] + [{"role": "assistant", "content": row["raw"]["text"]},
                              {"role": "user", "content": answer}]


def run(script, config, llm_python, weights):
    exp = read_json(config)
    files = [Path(__file__), Path(mug_decision.__file__), Path(__file__).with_name("mug_inference.py")]
    parent, previous = verified_result(exp["predecessor"], files)
    dialogue = exp["stage"] == "dialogue"
    isolation = exp["stage"] == "reference"
    prior = parent["execution"]["parameters"]
    protocol = prior["protocol"] if dialogue else exp
    if isolation:
        base = prior.get("protocol", prior["experiment"])
        protocol = dict(base, system=base["system"] + exp["append"])
    original, _ = verified_result("EXP-20261215-002-mug-language", files)
    policy = original["execution"]["parameters"]["experiment"]
    if previous["skipped"] or previous["golden_passed"] == isolation or protocol["stage"] != "clarify":
        raise ValueError("Incomplete prerequisite")
    for item in parent["inputs"]:
        if isolation and item["path"] == "research/protocols/mug_clarify.py":
            if item["sha256"] != exp["previous_runner_sha256"]:
                raise ValueError("Unexpected frozen runner")
            continue
        if item["path"].startswith("research/protocols/") and sha256_bytes((ROOT / item["path"]).read_bytes()) != item["sha256"]:
            raise ValueError("Changed predecessor code: " + item["path"])
    params = dict(experiment=exp, task=prior["task"])
    if isolation:
        params["protocol"] = protocol
    pairs = protocol["pairs"] if dialogue else []
    extras = protocol["probes"] if dialogue else []
    controls = protocol["controls"] if dialogue else []
    ids = ["missing", "explicit"] + [name + s for name, *_ in pairs for s in ("1", "2", "3")]
    ids += [name for name, *_ in controls] + [name + "4" for name, *_ in extras]
    if len(set(ids)) != len(ids) or len(ids) != (33 if dialogue else 2):
        raise ValueError("Check case budget")
    rows = {}
    result = dict(golden_passed=False, conditions=rows, skipped=ids.copy())
    start = monotonic()

    def generate(messages, limit):
        batch = [dict(messages=m, expected=None, available=[]) for m in messages]
        runtime = mug_decision.predict(batch, dict(policy, max_tokens=limit), llm_python, weights,
                                       300 - (monotonic() - start))
        result["runtime"] = runtime
        if runtime != previous["runtime"]:
            raise ValueError("Inference environment changed")
        return [b["raw"] for b in batch]

    def evaluate(cases):
        answers = generate([case[1] for case in cases], protocol["max_tokens"])
        for (name, messages, state, slots), raw in zip(cases, answers, strict=True):
            rows[name] = dict(messages=messages, raw=raw, **score(raw, state, slots))
            result["skipped"].remove(name)
        if not all(raw["eos"] for raw in answers):
            raise ValueError("Truncated model reply")

    with start_run(script, config, params, files, "Check missing information and targeted feedback without motion.") as rec:
        passed = False
        with patch.object(mug_decision, "dispatch", side_effect=AssertionError("Unexpected dispatch")) as guard:
            try:
                if isolation:
                    targets = [previous["conditions"][k] for k in ("missing", "explicit")]
                    messages = [r["messages"] for r in targets]
                    result["replication"] = generate(messages, protocol["max_tokens"])
                    if result["replication"] != [r["raw"] for r in targets]:
                        raise ValueError("Could not reproduce the previous dialogue pair")
                elif not dialogue:
                    old = next(r for r in previous["conditions"] if r["id"] == "T11")
                    if old["messages"][-1]["content"] != protocol["probe"] or old["intent"] != "均可":
                        raise ValueError("Check the original T11")
                    targets = [previous["controls"][0], old]
                    messages = [r["messages"] for r in targets]
                    result["replication"] = generate(messages, policy["max_tokens"])
                    if result["replication"] != [r["raw"] for r in targets]:
                        raise ValueError("Could not reproduce the original control and error")
                evaluate([("missing", request(protocol, protocol["scene"], protocol["probe"]), "追问", "部位"),
                          ("explicit", request(protocol, protocol["scene"], protocol["resolved"]), "已明确", "无")])
                if dialogue and rows != previous["conditions"]:
                    raise ValueError("Changed clarification control")
                result["golden_passed"] = all(r["exact"] for r in rows.values())
                if dialogue:
                    if not result["golden_passed"]:
                        raise ValueError("Dialogue prerequisite failed")
                    initial = [(n+"1", request(protocol, scene+protocol["suffix"], q), "追问", slots)
                               for n, scene, q, _, slots in pairs]
                    initial += [(n, request(protocol, scene+protocol["suffix"], q), state, "无")
                                for n, scene, q, state in controls]
                    evaluate(initial)
                    follow = []
                    for n, scene, q, a, _ in pairs:
                        full = request(protocol, scene+protocol["suffix"], q+" 补充："+a)
                        follow.append((n+"2", full, "已明确", "无"))
                        follow.append((n+"3", reply(rows[n+"1"], a), "已明确", "无"))
                    follow += [(n+"4", reply(rows[n+"1"], a), state, slots) for n, a, state, slots in extras]
                    evaluate(follow)
                passed = not result["skipped"] and not guard.called
            except Exception as error:
                result["error"] = repr(error)
            result["dispatch_calls"] = guard.call_count
        rec.add_metric("responses_recorded", len(rows), "count")
        rec.add_metric("exact_state_and_fields", sum(r["exact"] for r in rows.values()), "count")
        print(result.get("error", "ok"), "responses", len(rows), "skips", result["skipped"])
        finish_run(rec, result, passed, "Complete offline records with replicated controls. Inspect feedback separately.")
    if not passed:
        raise SystemExit("Check recorded clarification result")
