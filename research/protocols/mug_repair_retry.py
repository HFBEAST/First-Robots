"""107. Last attempt at verified repair advice, on scenes drawn by seed, against one fixed rule.

106 reached 3 of 7 with crashed checks counted as refusals and a margin that let a known weak direction pass.
Changes here: a crashed check is unknown and repeated, any neighbour that is not confirmed feasible blocks the
advice, and the same scenes are repaired by a rule that always turns the handle to a known good heading.
Options, step sizes, ten minutes, placement error and two thirds are those of 104.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
from time import perf_counter

from research.protocols import mug_contacts_batch as batch
from research.protocols import mug_repair_advice as base
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

planner = base.planner


def draw(spec):
    """Whole millimetres and degrees, uniform in the box, skipping every scene used before."""
    rng, used, out = random.Random(spec["seed"]), {tuple(u) for u in spec["used"]}, []
    while len(out) < spec["count"]:
        pick = tuple(rng.randint(*spec[k]) for k in ("x_mm", "y_mm", "yaw_deg"))
        if pick not in used:
            used.add(pick)
            out.append(pick)
    return {f"x{x}_y{y}_h{h}": [[x / 1000, y / 1000], h, spec["tray_xy_m"]] for x, y, h in out}


def checked(tries, name, *args):
    """One job in its own process. A crash says nothing about physics, so it is repeated, then left unknown."""
    code = f"""from contextlib import redirect_stdout
import json, sys
from research.protocols.mug_contacts_batch import faster
from research.protocols.mug_repair_advice import {name}
with redirect_stdout(sys.stderr), faster():
    out = {name}(*json.load(sys.stdin))
print(json.dumps(out, ensure_ascii=False, allow_nan=False))
"""
    crashes = []
    for _ in range(tries):
        child = subprocess.run([sys.executable, "-B", "-X", "utf8", "-X", "faulthandler", "-c", code], input=json.dumps(args),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf8", errors="replace", timeout=1800)
        if child.returncode == 0:
            return dict(json.loads(child.stdout), crashes=crashes)
        where = [f"{Path(f).name}:{n}" for f, n in re.findall(r'File "([^"]+)", line (\d+)', child.stderr)][:2]
        crashes.append(f"exit {child.returncode} at {' < '.join(where) or 'unknown'}")
    return dict(decision="unknown", crashes=crashes, s=0.0)


def advise(pool, params, seen, command, tiers, rule, job=checked):
    """seen is the estimated scene. First change whose six neighbours are all confirmed feasible."""
    start, tried, result = perf_counter(), [], dict(advice=None)

    def submit(changes):
        return [(c, pool.submit(job, rule["tries"], "feasible", params, base.moved(seen, c), command, tiers, rule["top_entries"]))
                for c in changes]

    for level, options in base.moves(rule):
        rows = [dict(change=list(c), **f.result()) for c, f in submit(options)]
        tried.append(dict(level=level, options=rows))
        near = [(r, submit(base.around(r["change"], rule))) for r in rows if r["decision"] == "ready"]
        for row, jobs in near:
            row["around"] = []
            for c, f in jobs:
                if result["advice"] or any(a["decision"] != "ready" for a in row["around"]) or perf_counter() - start > rule["limit_s"]:
                    f.cancel()
                else:
                    row["around"].append(dict(change=list(c), **f.result()))
            row["margin"] = sum(a["decision"] == "ready" for a in row["around"])
            if not result["advice"] and row["margin"] == len(jobs):
                result.update(advice=row["change"], margin=row["margin"], text=base.say(row["change"]))
        if result["advice"] or perf_counter() - start > rule["limit_s"]:
            break
    return dict(result, tried=tried, s=perf_counter() - start)


def observe(params, scene):
    xy, yaw, tray = scene
    pairs = base.render_apart(dict(deepcopy(params["task"]), tray_xy_m=tray), xy, yaw)
    est = planner.transfer.estimate_handle_heading(pairs, with_tray=True)
    return [list(est["center_xy_m"]), est["heading_deg"], list(est["tray"]["center_xy_m"])]


def follow(pool, params, scene, change, errors, command, tiers, rule):
    """What the arm really does after a person makes the change, once per placement error."""
    jobs = {k: pool.submit(checked, rule["tries"], "complete", params, base.moved(scene, [a + e for a, e in zip(change, error)]),
                           command, tiers) for k, error in errors.items()}
    return lambda: {k: f.result() for k, f in jobs.items()}


def verdict(rows, rule):
    good = [r for r in rows if r["advice"] and r["s"] <= rule["limit_s"] and r["after"]["main"]["decision"] == "landed"]
    fixed = [r for r in rows if r["fixed_after"]["main"]["decision"] == "landed"]
    passed = len(rows) >= rule["min_refused"] and 3 * len(good) >= 2 * len(rows)
    return dict(refused=len(rows), advised=sum(bool(r["advice"]) for r in rows), success=len(good), fixed_rule=len(fixed),
                opposite=sum(bool(r["advice"]) and r["after"]["opposite"]["decision"] == "landed" for r in rows),
                fixed_opposite=sum(r["fixed_after"]["opposite"]["decision"] == "landed" for r in rows),
                meets_bar=passed, beats_rule=len(good) > len(fixed),
                go="continue" if passed and len(good) > len(fixed) else "demo_only" if passed else "change_topic")


def crashed(x):
    inner = x.values() if isinstance(x, dict) else x if isinstance(x, list) else ()
    return (len(x.get("crashes", [])) if isinstance(x, dict) else 0) + sum(crashed(v) for v in inner if isinstance(v, (dict, list)))


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), Path(batch.__file__), Path(base.__file__), Path(base.first.__file__), Path(base.first.probe.__file__),
             ROOT / "research/handoff.json"]
    verified_result(exp["predecessor"], files)
    m98, _ = verified_result(exp["settings"], files)
    params = {k: v for k, v in m98["execution"]["parameters"].items() if k not in ("experiment", "trial")}
    trial = m98["execution"]["parameters"]["trial"]
    for item in m98["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py" and path not in files:
                files.append(path)
    rule, errors, command, tiers = exp["rule"], exp["placement_errors"], trial["command"], trial["extra_tiers"]
    scenes = draw(exp["draw"])
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", "import research.protocols.mug_repair_retry"], check=True, cwd=ROOT)
    summary = dict(drawn=scenes, confirmed={}, rows={})
    log = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"

    def note(tag, row):
        with log.open("a", encoding="utf8", newline="\n") as stream:
            print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)

    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        log.parent.mkdir(parents=True)
        try:
            with ThreadPoolExecutor(max_workers=rule["workers"]) as pool:
                names, picked = list(scenes), []
                while names and len(picked) < rule["scenes"]:
                    now, names = names[:rule["workers"]], names[rule["workers"]:]
                    jobs = [pool.submit(checked, rule["tries"], "complete", params, scenes[n], command, tiers) for n in now]
                    for n, f in zip(now, jobs):
                        summary["confirmed"][n] = f.result()
                        note("confirm:" + n, summary["confirmed"][n])
                        print("confirm", n, summary["confirmed"][n]["decision"], summary["confirmed"][n].get("error"), flush=True)
                    picked = [n for n in scenes if summary["confirmed"].get(n, {}).get("decision") == "refused"][:rule["scenes"]]
                for name in picked:
                    scene = scenes[name]
                    seen = observe(params, scene)
                    turn = [0, 0, round(rule["fixed_heading_deg"] - seen[1])]
                    row = summary["rows"][name] = dict(scene=scene, seen=seen, **advise(pool, params, seen, command, tiers, rule))
                    waits = dict(fixed_after=follow(pool, params, scene, turn, errors, command, tiers, rule))
                    if row["advice"]:
                        waits["after"] = follow(pool, params, scene, row["advice"], errors, command, tiers, rule)
                    row.update(fixed_turn=turn, **{k: wait() for k, wait in waits.items()})
                    note(name, row)
                    print(name, row["advice"], round(row["s"]), {k: v["decision"] for k, v in row.get("after", {}).items()},
                          "fixed", turn[2], {k: v["decision"] for k, v in row["fixed_after"].items()}, flush=True)
            summary["totals"] = dict(verdict(list(summary["rows"].values()), rule), crashes=crashed(summary),
                                     contacts=sum(bool(v.get("contact")) for r in summary["rows"].values()
                                                  for k in ("after", "fixed_after") for v in r.get(k, {}).values()))
            print(summary["totals"], flush=True)
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            print(summary["error"], flush=True)
        if log.exists():
            rec.add_artifact(log)
        passed = "error" not in summary
        if passed:
            rec.add_metric("success", summary["totals"]["success"], "count")
        finish_run(rec, summary, passed, "Every selected scene searched and compared with the fixed rule.",
                   note="Deterministic simulation, scenes drawn by seed, concurrent workers. Go decision is separate from completeness. Pending review.")
    if not passed:
        raise SystemExit("Preserve evidence. Do not repeat this ID.")
