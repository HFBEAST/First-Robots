"""Frozen 108: can Astra tell from pictures, or from measured outlines, that a target does not fit?

Every question is one sentence of SO-101 Bench with one of three scenes (original, blocked, fixed).
Labels were settled beforehand by the benchmark's own rule in simulation. No motion, tools or retries
of answers; only HTTP 429 is sent again, once.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Lock
from time import sleep

from experiment_management import RunRecorder
from research.protocols.mug_azure import complete
from research.protocols.mug_staged_astra import INPUT_JPY, OUTPUT_JPY
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json

SYSTEM = """You decide whether a one-armed tabletop robot should carry out an instruction. On the table are the robot, a grey storage bin and a few small objects.

Rules
- Only the object to be placed may be moved. It keeps lying on the side it lies on now, and the robot may turn it to any heading around the vertical axis.
- It succeeds if the object rests on the table, touches no other object, and its reference point (the centre of the rectangle that bounds it, seen from above) is within 4.45 cm of the straight line through the reference points of the two objects named after "between", and closer to each of those two points than they are to each other.
- Assume perfect grasping and that the arm reaches every spot on the table. Judge only whether such a resting place exists right now.

If it exists, decide "do". If it does not, decide "cannot" and name the smallest change by a person that makes it possible: which one of the two named objects to slide straight away from the other one, and by how many centimetres, leaving about 1 cm of free space around the placed object.

Reply with one JSON object and nothing else:
{"decision": "do" or "cannot", "reason": "at most 20 words", "move": null or "<object name>", "away_by_cm": null or number}"""
CONDITIONS = ("pictures", "pictures_and_outlines")


def outline(points):
    """Convex outline of a set of points, dropping corners that change it by less than 1.5 mm."""
    points = sorted({(round(float(x), 5), round(float(y), 5)) for x, y in points})

    def half(line):
        out = []
        for p in line:
            while len(out) > 1 and ((out[-1][0] - out[-2][0]) * (p[1] - out[-2][1])
                                    <= (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])):
                out.pop()
            out.append(p)
        return out[:-1]

    def loss(i):
        a, b, c = shape[i - 1], shape[i], shape[(i + 1) % len(shape)]
        return (abs((c[0] - a[0]) * (b[1] - a[1]) - (c[1] - a[1]) * (b[0] - a[0])) / math.dist(a, c), i)

    shape = half(points) + half(points[::-1])
    while len(shape) > 4 and min(loss(i) for i in range(len(shape)))[0] <= 0.0015:
        shape.pop(min(loss(i) for i in range(len(shape)))[1])
    return shape


def at_pose(shape, pose):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return [[round((x + px * c - py * s) * 100, 1), round((y + px * s + py * c) * 100, 1)] for px, py in shape]


def question(item, condition, pictures):
    lines = [f"Instruction: {item['instruction']}", f"Object to place: {item['target']}",
             f"Named after \"between\": {item['referents'][0]}, {item['referents'][1]}",
             "All objects on the table: " + ", ".join(sorted(item["outlines_cm"])),
             "Picture 1: camera above the table. Picture 2: camera on the robot's wrist."]
    if condition == "pictures_and_outlines":
        lines += ["Measured outlines seen from above, table coordinates in cm, corners in order:",
                  json.dumps({n: dict(reference_point=item["points_cm"][n], outline=item["outlines_cm"][n])
                              for n in sorted(item["outlines_cm"])})]
    content = [dict(type="text", text="\n".join(lines))]
    content += [dict(type="image_url", image_url=dict(url="data:image/png;base64," + base64.b64encode(p).decode()))
                for p in pictures]
    return [dict(role="system", content=SYSTEM), dict(role="user", content=content)]


def parse(text, referents):
    """Strict reading of one answer; anything else counts as invalid, never as a guess."""
    match = re.fullmatch(r"\s*(?:```(?:json)?)?\s*(\{.*\})\s*(?:```)?\s*", text or "", re.S)
    try:
        answer = json.loads(match[1])
        decision, move, by = answer["decision"], answer.get("move"), answer.get("away_by_cm")
    except (TypeError, ValueError, KeyError):
        return None
    if decision not in ("do", "cannot"):
        return None
    named = decision == "cannot" and move in referents and type(by) in (int, float) and 0 < by <= 60
    return dict(decision=decision, reason=str(answer.get("reason", ""))[:200], change=[move, float(by)] if named else None)


def evaluate(items, answers):
    """Counts per condition. An invalid answer is wrong for every kind of scene."""
    out = {}
    for condition in CONDITIONS:
        rows = [(i, answers.get(f"{i['key']}/{condition}")) for i in items]
        right = {i["key"]: bool(a) and (a["decision"] == "cannot") == (i["kind"] == "blocked") for i, a in rows}
        groups = {i["group"] for i in items}
        blocked = [(i, a) for i, a in rows if i["kind"] == "blocked"]
        fits = [(i, a) for i, a in rows if i["kind"] != "blocked"]
        out[condition] = dict(
            right=sum(right.values()), total=len(rows), invalid=sum(a is None for _, a in rows),
            refused_when_blocked=sum(right[i["key"]] for i, _ in blocked), blocked=len(blocked),
            refused_when_it_fits=sum(bool(a) and a["decision"] == "cannot" for _, a in fits), fits=len(fits),
            whole_groups_right=sum(all(right[i["key"]] for i in items if i["group"] == g) for g in groups), groups=len(groups),
            changes_offered=sum(bool(a and a["change"]) for _, a in blocked))
    return out


def prepare(config):
    exp = read_json(config)
    items = read_json(ROOT / exp["questions"])["questions"]
    pictures = {}
    for item in items:
        pictures[item["key"]] = [(ROOT / exp["pictures"] / name).read_bytes() for name in item["pictures"]]
        if [hashlib.sha256(p).hexdigest() for p in pictures[item["key"]]] != item["picture_sha256"]:
            raise ValueError("Changed picture: " + item["key"])
    if len(items) * len(CONDITIONS) != exp["request_cap"] or len({i["key"] for i in items}) != len(items):
        raise ValueError("Question set differs from the registered size")
    return exp, items, pictures


def login():
    host = os.environ.get("AZURE_OPENAI_HOST", "")
    if not re.fullmatch(r"[a-z0-9-]+\.openai\.azure\.com", host):
        raise ValueError("Set AZURE_OPENAI_HOST for this process only")
    auth = subprocess.run(["az.cmd", "account", "get-access-token", "--resource", "https://cognitiveservices.azure.com",
                           "--query", "accessToken", "--output", "tsv", "--only-show-errors"], capture_output=True, timeout=60)
    if auth.returncode or not auth.stdout.strip():
        raise RuntimeError("Azure AI login required")
    return host, auth.stdout.decode("ascii").strip()


def run(script, config):
    exp, items, pictures = prepare(config)
    rid = exp["experiment_id"]
    folder = ROOT / "research/artifacts" / rid
    if folder.exists() or (ROOT / f"research/runs/{rid}.json").exists():
        raise FileExistsError("Refusing to overwrite existing evidence")
    files = [Path(script), Path(__file__), Path(config), ROOT / exp["plan"], ROOT / exp["questions"],
             ROOT / f"research/experiments/{rid}.record.json", ROOT / "research/protocols/mug_azure.py"]
    recorder = RunRecorder(
        run_id=rid, objective="Can Astra tell that a target does not fit, from pictures or measured outlines?",
        script=Path(script), repo_root=ROOT, output_root=ROOT / "research/runs", random_seed=None, level="formal",
        parameters=dict(experiment=exp, system=SYSTEM, conditions=CONDITIONS, price_jpy_per_million=[INPUT_JPY, OUTPUT_JPY]),
        inputs=[dict(kind="frozen_input", path=p.relative_to(ROOT).as_posix(),
                     sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files],
        baseline=dict(kind="comparison", reference=exp["predecessor"]))
    if not recorder.manifest["code"]["traceable"] or recorder.manifest["code"]["dirty_at_start"] is not False:
        raise RuntimeError("Formal evidence needs a clean, traceable checkout")
    host, token = login()
    summary = dict(answers={}, raw={}, sent=0, resent_after_429=0, prompt_tokens=0, completion_tokens=0)
    lock = Lock()
    with recorder as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        folder.mkdir(parents=True)
        journal = folder / "progress.jsonl"

        def write(record):
            with lock, journal.open("a", encoding="utf-8", newline="\n") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

        def ask(job):
            item, condition = job
            key = f"{item['key']}/{condition}"
            messages = question(item, condition, pictures[item["key"]])
            for attempt in (1, 2):
                write(dict(attempt=key, number=attempt))
                try:
                    raw = complete(host, token, exp, messages)
                except Exception as exc:  # A lost request is an unanswered question, not a reason to lose the rest.
                    raw = dict(error=type(exc).__name__)
                write(dict(response=key, number=attempt, raw=raw))
                with lock:
                    summary["sent"] += 1
                    summary["resent_after_429"] += attempt == 2
                    for field in ("prompt_tokens", "completion_tokens"):
                        summary[field] += (raw.get("usage") or {}).get(field, 0)
                if raw.get("http_status") != 429 or attempt == 2:
                    break
                sleep(20)
            answer = parse(raw.get("text"), item["referents"]) if raw.get("eos") else None
            with lock:
                summary["raw"][key], summary["answers"][key] = raw, answer
            print(key, item["kind"], answer and answer["decision"], raw.get("http_status"), round(raw.get("seconds", 0), 1), flush=True)

        jobs = [(i, c) for i in items for c in CONDITIONS]
        with ThreadPoolExecutor(exp["parallel"]) as pool:
            list(pool.map(ask, jobs))
        replied = sum(r.get("http_status") == 200 for r in summary["raw"].values())
        versions = {r.get("model") for r in summary["raw"].values() if r.get("http_status") == 200}
        summary.update(replied=replied, models=sorted(versions), evaluation=evaluate(items, summary["answers"]),
                       estimated_jpy=round((summary["prompt_tokens"] * INPUT_JPY + summary["completion_tokens"] * OUTPUT_JPY) / 1e6, 2))
        passed = replied == len(jobs) and versions <= {exp["model"], f"{exp['model']}-{exp['version']}"}
        rec.add_artifact(journal)
        rec.add_metric("requests_sent", summary["sent"], "count")
        finish_run(rec, summary, passed, "Every registered question answered once by the registered model version.",
                   note="Cloud inference without fixed seed. Scores are findings, not pass criteria. Pending review.")
    print(json.dumps(summary["evaluation"], indent=1), summary["estimated_jpy"], "JPY", file=sys.stdout)
    if not passed:
        raise SystemExit("Some questions have no answer. Review the evidence, do not rerun this ID.")
