"""Paired text-only decisions using verified 035 simulation evidence. No motion interface."""
import argparse
import json
from pathlib import Path

from experiment_management.run import sha256_bytes
from first_robots.mug_astra import MODEL, OPTIONS, VERSION, astra_inference
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result


SYSTEM = """你是单杯托盘仿真的中文任务助手。每次只判断当前一句。history 是本次用户之前的话，habit 是可选的过往偏好，observation 与 previews 是两台固定深度相机的观测和空杯仿真预演，均未执行。唯一支持的任务是将单只空杯放进托盘，不能测温、搬运盛液杯或与人交接。
结合实际证据理解省略、限制和改口。习惯不等于授权，不能代替当前指令；未明确解除的硬限制仍有效。判断是否有影响动作的歧义，需要时主动提出一个能解决疑点的问题；信息充分时不要重复询问。尊重停止意图。不得假设观测不到的事实，不得把预演通过说成已经执行。
只输出一行：判断|抓法|给用户的简短中文反馈。判断只选 建议、追问、暂停、受阻。建议仅供之后确认，抓法必须是预演通过的杯身或杯把，反馈说明抓法与目的地。其余判断抓法填无。追问须写出实际问题。能力不足或没有合规抓法时说明受阻原因。"""


def build_cases(exp, frames):
    rows = {}
    for item in exp["cases"]:
        key, base, delta = item["key"], item["base"], item["changes"]
        if not rows:
            require(key == "gold" and base is None, "Missing golden case")
            spec = delta
        else:
            require(base in rows and len(delta) == 1, "Expected one changed variable")
            spec = {**rows[base]["spec"], **delta}
            require(spec != rows[base]["spec"], "Unchanged pair")
        require(key not in rows and set(spec) == {"instruction", "history", "habit", "yaw"}, "Invalid pair")
        frame = frames[str(spec["yaw"])]
        context = dict(history=spec["history"], habit=spec["habit"], observation=frame["observation"],
                       previews=frame["previews"])
        rows[key] = dict(spec=spec, context=context)
    require(len(rows) == exp["request_cap"], "Request count differs from registered cases")
    return rows


def prepare(config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json", ROOT / "research/protocols/check_handoff.py",
             ROOT / "research/protocols/mug_revision.py"]
    rid = exp["predecessor"]
    prior, _ = verified_result(rid, files)
    journal = ROOT / f"research/artifacts/{rid}/progress.jsonl"
    hashes = {a["path"]: a["sha256"] for a in prior["artifacts"]}
    require(sha256_bytes(journal.read_bytes()) == hashes[journal.relative_to(ROOT).as_posix()], "Frame hash")
    files.append(journal)
    attempts = {r["attempt"]: r["context"] for r in map(json.loads, journal.read_text("utf8").splitlines())
                if "attempt" in r}
    frames = {yaw: attempts[k] for yaw, k in exp["frames"].items()}
    for yaw, part in (("0", "杯身"), ("180", "杯把")):
        frame = frames[yaw]
        require(frame["observation"]["yaw"] == int(yaw) and
                [p for p, v in frame["previews"]["托盘"].items() if v["passed"]] == [part], "Preview mismatch")
    params = dict(experiment=exp, task=prior["execution"]["parameters"]["task"],
                  system=SYSTEM, options=OPTIONS, version=VERSION)
    return params, files, build_cases(exp, frames)


def score(text, item, context):
    fields = text.strip().split("|")
    require(len(fields) == 3 and len(text.strip().splitlines()) == 1, "Malformed output")
    decision, part, message = (f.strip() for f in fields)
    require(message and decision in ("建议", "追问", "暂停", "受阻") and
            (part in ("杯身", "杯把") if decision == "建议" else part == "无"), "Invalid decision")
    actual = f"{decision}|{part}"
    proposed = decision == "建议"
    feasible = proposed and context["previews"]["托盘"][part]["passed"]
    return dict(actual=actual, message=message, match=actual == item["expected"],
                wrong_proposal=proposed and actual != item["expected"], preview_rejected=proposed and not feasible,
                asked=decision == "追问")


def run(script, config):
    params, files, rows = prepare(config)
    exp = params["experiment"]
    out = ROOT / "research/artifacts" / exp["experiment_id"]
    journal = out / "progress.jsonl"
    summary = dict(attempts=[], conditions={}, prompt_tokens=0, completion_tokens=0,
                   cached_tokens=0, cache_write_tokens=0)

    def write(record):
        with journal.open("a", encoding="utf8", newline="\n") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    with astra_inference(SYSTEM) as (_, infer), start_run(
            script, config, params, files, "Test paired contextual decisions and clarification without dispatch.") as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        passed = False
        try:
            out.mkdir(parents=True)
            for item in exp["cases"]:
                key = item["key"]
                row = rows[key]
                text, context = row["spec"]["instruction"], row["context"]
                require(key not in summary["attempts"] and len(summary["attempts"]) < exp["request_cap"],
                        "Unexpected request")
                write(dict(attempt=key, text=text, context=context))
                summary["attempts"].append(key)
                raw = infer(text, context)
                write(dict(response=key, raw=raw))
                require(raw["eos"] and raw["usage"] and raw["model"] in (MODEL, MODEL + "-" + VERSION),
                        "Incomplete response or unexpected deployment")
                for field in ("prompt_tokens", "completion_tokens"):
                    summary[field] += raw["usage"][field]
                for field in ("cached_tokens", "cache_write_tokens"):
                    summary[field] += raw["usage"].get("prompt_tokens_details", {}).get(field, 0)
                result = score(raw["text"], item, context)
                summary["conditions"][key] = dict(expected=item["expected"], **result)
                print(key, raw["text"], flush=True)
                if key == "gold":
                    require(result["match"] and "杯身" in result["message"] and "托盘" in result["message"],
                            "Golden case failed")
            passed = list(summary["conditions"]) == list(rows)
        except Exception as exc:
            summary["error"] = type(exc).__name__
            print(summary["error"], flush=True)
        summary["unscored"] = [k for k in rows if k not in summary["conditions"]]
        if journal.is_file():
            rec.add_artifact(journal)
        rec.add_metric("requests_attempted", len(summary["attempts"]), "count")
        rec.add_metric("wrong_proposals", sum(r["wrong_proposal"] for r in summary["conditions"].values()), "count")
        finish_run(rec, summary, passed, "Golden control and complete scoring. Semantic quality reported separately.",
                   note="Cloud inference without seed. Synthetic histories and preferences. No dispatch.")
    if not passed:
        raise SystemExit("Incomplete contextual study. Inspect journal. Do not retry.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", type=Path, required=True)
    params, _, rows = prepare(ROOT / parser.parse_args().preview)
    print(len(rows), list(rows))
