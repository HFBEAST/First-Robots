"""Frozen 109, language half: Astra names the objects of a Chinese sentence and explains a refusal.

The geometry program decides and advises; Astra never judges room here. Two kinds of request:
`listen` maps one sentence to object names or asks back, `explain` turns the program's facts into
one or two Chinese sentences. No motion, tools or retries of answers; only HTTP 429 is sent again, once.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from threading import Lock
from time import sleep

from experiment_management import RunRecorder
from research.protocols.bench_no_room import login
from research.protocols.mug_azure import complete
from research.protocols.mug_staged_astra import INPUT_JPY, OUTPUT_JPY
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json

LISTEN = """你负责听懂对桌面机械臂说的一句中文。任务都是“把一件物体放到另外两件的中间”。
输入有原话和桌上物体的英文名。从英文名里选出要放的物体和用来定位的两件物体，只能照抄给出的名字。
如果一句话能对上两件以上的物体、分不清指哪一件，不要猜，改为追问。
只输出一个 JSON：{"target": "英文名", "between": ["英文名", "英文名"], "ask": null}
需要追问时：{"target": null, "between": null, "ask": "一句中文追问"}"""
EXPLAIN = """你负责把程序的检查结果告诉用户。程序已经算好，你不要重新判断，也不要补充程序没给的原因、数字或保证。
用一到两句口语中文说清三件事：现在放不下，所以没有动；请用户把哪件物体、朝远离哪件物体的方向、挪开几厘米；挪好后再说一次。
物体用用户原话里的叫法。只输出这段话。"""


def messages(case, facts=None):
    if facts is None:
        return [dict(role="system", content=LISTEN),
                dict(role="user", content=json.dumps({"原话": case["say"], "桌上物体": case["objects"]}, ensure_ascii=False))]
    return [dict(role="system", content=EXPLAIN),
            dict(role="user", content=json.dumps({"原话": case["say"], "物体对应": case["names"], "检查结果": facts}, ensure_ascii=False))]


def heard(text, objects):
    """Strict reading of one `listen` answer: names, a question, or None when it is neither."""
    try:
        answer = json.loads(re.sub(r"^\s*```(?:json)?|```\s*$", "", text or ""))
        target, between, ask = answer["target"], answer["between"], answer["ask"]
    except (TypeError, ValueError, KeyError):
        return None
    if target is None and between is None and isinstance(ask, str) and ask.strip():
        return "ask"
    named = [target, *between] if isinstance(between, list) else []
    if ask is None and len(named) == 3 and len(set(named)) == 3 and all(n in objects for n in named):
        return [target, *sorted(between)]
    return None


def faithful(text, case, facts):
    """Does the sentence carry the program's object, direction and distance, and no other number or claim?"""
    numbers = re.findall(r"\d+(?:\.\d+)?", text or "")
    return dict(moves_right_object=case["names"][facts["move"]] in text, away_from_right_object=case["names"][facts["away_from"]] in text,
                right_distance=bool(numbers) and all(float(n) == facts["cm"] for n in numbers),
                says_it_did_not_act=bool(re.search(r"放不下|放不进|没有?动|没法|不够", text)),
                claims_it_is_done=bool(re.search(r"已经?放好|放好了|已完成", text)))


def run(script, config):
    exp = read_json(config)
    rid = exp["experiment_id"]
    folder = ROOT / "research/artifacts" / rid
    if folder.exists() or (ROOT / f"research/runs/{rid}.json").exists():
        raise FileExistsError("Refusing to overwrite existing evidence")
    advice = {r["group"]: r for r in read_json(ROOT / exp["advice"]) if r["by"] == "program" and r["key"].endswith("/0")}
    jobs = [(f"listen/{c['key']}", c, None) for c in exp["cases"]]
    for case in exp["cases"]:
        if case["expect"] != "ask":
            row = advice[case["group"]]
            if row["move"] is None:  # The program found no advice, so there is nothing to explain.
                continue
            other = next(n for n in case["expect"][1:] if n != row["move"])
            jobs.append((f"explain/{case['key']}", case, dict(result="放不下", move=row["move"], away_from=other, cm=row["away_by_cm"])))
    if len(jobs) != exp["request_cap"]:
        raise ValueError("Request count differs from the registered size")
    files = [Path(script), Path(__file__), Path(config), ROOT / exp["plan"], ROOT / exp["advice"],
             ROOT / f"research/experiments/{rid}.record.json", ROOT / "research/protocols/bench_no_room.py"]
    recorder = RunRecorder(
        run_id=rid, objective="Astra names objects of Chinese sentences and explains the program's refusals.",
        script=Path(script), repo_root=ROOT, output_root=ROOT / "research/runs", random_seed=None, level="formal",
        parameters=dict(experiment=exp, listen=LISTEN, explain=EXPLAIN, price_jpy_per_million=[INPUT_JPY, OUTPUT_JPY]),
        inputs=[dict(kind="frozen_input", path=p.relative_to(ROOT).as_posix(),
                     sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],
        baseline=dict(kind="comparison", reference=exp["predecessor"]))
    if not recorder.manifest["code"]["traceable"] or recorder.manifest["code"]["dirty_at_start"] is not False:
        raise RuntimeError("Formal evidence needs a clean, traceable checkout")
    host, token = login()
    summary, lock = dict(rows={}, sent=0, prompt_tokens=0, completion_tokens=0), Lock()
    with recorder as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        folder.mkdir(parents=True)
        journal = folder / "progress.jsonl"

        def ask(job):
            key, case, facts = job
            for attempt in (1, 2):
                try:
                    raw = complete(host, token, exp, messages(case, facts))
                except Exception as exc:  # A lost request is an unanswered question, not a reason to lose the rest.
                    raw = dict(error=type(exc).__name__)
                with lock:
                    with journal.open("a", encoding="utf-8", newline="\n") as stream:
                        stream.write(json.dumps(dict(key=key, number=attempt, raw=raw), ensure_ascii=False) + "\n")
                    summary["sent"] += 1
                    for field in ("prompt_tokens", "completion_tokens"):
                        summary[field] += (raw.get("usage") or {}).get(field, 0)
                if raw.get("http_status") != 429 or attempt == 2:
                    break
                sleep(20)
            text = raw.get("text") or ""
            row = dict(say=case["say"], text=text, http_status=raw.get("http_status"), model=raw.get("model"))
            if facts is None:
                want = case["expect"] if case["expect"] == "ask" else [case["expect"][0], *sorted(case["expect"][1:])]
                row.update(heard=heard(text, case["objects"]), right=heard(text, case["objects"]) == want)
            else:
                checks = faithful(text, case, facts)
                row.update(facts=facts, checks=checks, right=all(v != (k == "claims_it_is_done") for k, v in checks.items()))
            with lock:
                summary["rows"][key] = row

        with ThreadPoolExecutor(exp["parallel"]) as pool:
            list(pool.map(ask, jobs))
        rows = summary["rows"]
        summary["scores"] = {k: dict(right=sum(r["right"] for n, r in rows.items() if n.startswith(k)),
                                     total=sum(n.startswith(k) for n in rows)) for k in ("listen", "explain")}
        summary["estimated_jpy"] = round((summary["prompt_tokens"] * INPUT_JPY + summary["completion_tokens"] * OUTPUT_JPY) / 1e6, 2)
        passed = all(r["http_status"] == 200 and r["model"] in (exp["model"], f"{exp['model']}-{exp['version']}") for r in rows.values())
        rec.add_artifact(journal)
        rec.add_metric("requests_sent", summary["sent"], "count")
        finish_run(rec, summary, passed, "Every registered request answered by the registered model version.",
                   note="Cloud inference without fixed seed. Scores are findings, not pass criteria. Pending review.")
    for key, row in rows.items():
        print("ok " if row["right"] else "NO ", key, "|", row["say"], "|", row["text"].replace("\n", " "))
    print(summary["scores"], summary["estimated_jpy"], "JPY")
    if not passed:
        raise SystemExit("Some requests have no answer. Review the evidence, do not rerun this ID.")
