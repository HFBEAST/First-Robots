"""104-106. When the frozen planner refuses, find a small change a person can make that would let it succeed.

Basis: "good excuses" (Goebelbecker et al., ICAPS 2010) and minimum constraint removal (Hauser) look for the
smallest change that makes an unsolvable task solvable. Here feasibility is the existing contact-physics
planner with every gate unchanged, and a change only counts if it also holds around itself, because people
do not place things exactly. The search sees the depth estimate only, never the fixture pose.
104 stopped when a worker crashed natively (0xC0000409) before any advice was searched. 105 limits each
worker to one BLAS thread, keeps the fault line, and retries a crashed worker once, counting it. 105 then
showed 1.5 GB per worker, a third of it an OpenGL context kept after the depth render, and memory aborts.
106 renders in a throwaway process, checks one entry per imagined scene, and stops a margin test once lost.
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

from research.protocols import mug_push_first as first
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

planner = first.planner


def moves(rule):
    """Single changes, least effort first: (level, dx mm, dy mm, dyaw deg)."""
    for level in range(1, rule["levels"] + 1):
        a, d = level * rule["turn_deg"], level * rule["shift_mm"]
        yield level, [(0, 0, -a), (0, 0, a), (-d, 0, 0), (d, 0, 0), (0, -d, 0), (0, d, 0)]


def moved(scene, change):
    (x, y), yaw, tray = scene
    dx, dy, turn = change
    return [[x + dx / 1000, y + dy / 1000], (yaw + turn) % 360, list(tray)]


def around(change, rule):
    s, a = rule["margin_mm"], rule["margin_deg"]
    return [tuple(c + e for c, e in zip(change, step)) for step in
            ((s, 0, 0), (-s, 0, 0), (0, s, 0), (0, -s, 0), (0, 0, a), (0, 0, -a))]


def say(change):
    """Seen from above, a positive turn is counter-clockwise. +x points away from the arm, +y to its left."""
    dx, dy, turn = change
    if turn:
        act = f"把杯子{'逆' if turn > 0 else '顺'}时针转约 {abs(turn):g} 度"
    else:
        axis, value = ("前后", dx) if dx else ("左右", dy)
        side = {"前后": ("远离机械臂", "靠近机械臂"), "左右": ("往机械臂左侧", "往机械臂右侧")}[axis][value < 0]
        act = f"把杯子{side}挪约 {abs(value):g} 毫米"
    return f"现在这样我没有找到能稳妥放进托盘的办法，还没有启动搬运。请{act}，我就能放进去。这个改法已在仿真中检查过。"


def render_apart(*args):
    """The same depth capture in a process that exits, so its OpenGL context does."""
    code = ("import pickle, sys; from first_robots.mug_vision import capture_mug_depth as c; "
            "sys.stdout.buffer.write(pickle.dumps(c(*pickle.load(sys.stdin.buffer))))")
    child = subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code], input=pickle.dumps(args), capture_output=True, timeout=300)
    if child.returncode:
        raise ValueError(child.stderr.decode("utf8", "replace").strip().splitlines()[-1].split(": ", 1)[-1][:80])
    return pickle.loads(child.stdout)


def feasible(params, scene, command, extra_tiers, top):
    """The frozen planner on an imagined scene, full checks for the best few entries only. Nothing executes."""
    row, rank = {}, first.rank
    try:
        with patch.object(first, "rank", lambda *a: rank(*a)[:top]), \
                patch.object(planner.transfer, "capture_mug_depth", render_apart):
            first.plan_once(params, scene, command, row, extra_tiers, "push", [])
        return dict(ok=row["decision"] == "ready", decision=row["decision"], s=row["timing"]["wall_s"])
    except Exception as exc:  # Overlapping or unseen scenes are simply not usable changes.
        return dict(ok=False, decision="invalid", why=f"{type(exc).__name__}: {str(exc)[:80]}", s=0.0)


def complete(params, scene, command, extra_tiers):
    with patch.object(planner.transfer, "capture_mug_depth", render_apart):
        row = first.measure(params, scene, command, extra_tiers, "push", [])
    keep = {k: row.get(k) for k in ("decision", "feedback", "center_error_mm", "error")}
    if row.get("decision") == "landed":
        keep.update(tray_n=row["actual"]["execution"]["forces_n"]["tray_support_force_n"], put_back=row["cancel"]["placed"],
                    contact=row["actual"]["execution"]["stepped_contact"])
    return dict(keep, s=row.get("timing", {}).get("wall_s"))


def worker(name, *args):
    code = f"""from contextlib import redirect_stdout
import json, sys
from research.protocols.mug_repair_advice import {name}
with redirect_stdout(sys.stderr):
    out = {name}(*json.load(sys.stdin))
print(json.dumps(out, ensure_ascii=False, allow_nan=False))
"""
    crashes = []
    for _ in range(2):
        child = subprocess.run([sys.executable, "-B", "-X", "utf8", "-X", "faulthandler", "-c", code], input=json.dumps(args),
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf8", errors="replace", timeout=1800)
        if child.returncode == 0:
            return dict(json.loads(child.stdout), crashes=crashes)
        lines = [s for s in child.stderr.splitlines() if re.search("error|fatal|exception", s, re.I)] or ["no message"]
        crashes.append(f"exit {child.returncode}: " + re.sub(r"[A-Za-z]:[\\/][^\"']*", "<path>", lines[0])[:160])
    return dict(ok=False, decision="worker_error", error=crashes[-1], s=0.0, crashes=crashes)


def advise(pool, params, seen, command, extra_tiers, rule):
    """seen is the estimated scene. Returns the first change that works and keeps working around itself."""
    start, tried = perf_counter(), []

    def test(changes):
        out = list(pool.map(lambda c: worker("feasible", params, moved(seen, c), command, extra_tiers, rule["top_entries"]), changes))
        return [dict(change=list(c), **r) for c, r in zip(changes, out)]

    result = dict(advice=None, tried=tried)
    for level, options in moves(rule):
        batch = test(options)
        tried.append(dict(level=level, options=batch))
        for option in [b for b in batch if b["ok"]]:
            near, option["around"] = around(option["change"], rule), []
            while near and sum(not n["ok"] for n in option["around"]) <= len(near + option["around"]) - rule["margin_pass"]:
                option["around"] += test(near[:rule["workers"]])
                near = near[rule["workers"]:]
            option["margin"] = sum(n["ok"] for n in option["around"])
            if option["margin"] >= rule["margin_pass"]:
                result.update(advice=option["change"], margin=option["margin"], text=say(option["change"]))
                break
            if perf_counter() - start > rule["limit_s"]:
                break
        if result["advice"] or perf_counter() - start > rule["limit_s"]:
            break
    result["s"] = perf_counter() - start
    return result


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), Path(first.__file__), Path(first.probe.__file__), ROOT / "research/handoff.json"]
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
    rule, command, tiers = exp["rule"], trial["command"], trial["extra_tiers"]
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", "import research.protocols.mug_repair_advice"], check=True, cwd=ROOT)
    if "failed_attempt" in exp:
        require(exp["failed_attempt"] in state["failed_runs"], "Missing 104 record")
        files.append(ROOT / "research/runs" / (exp["failed_attempt"] + ".json"))
    summary = dict(unfinished=list(exp["scenes"]), rows={})
    log = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        log.parent.mkdir(parents=True)
        try:
            with ThreadPoolExecutor(max_workers=rule["workers"]) as pool:
                known = exp.get("known_refused", {})
                for name, (source, tag) in known.items():
                    old = verified_result(source, [])[1]["rows"][tag] if tag else verified_result(source, [])[1]["facts"][name + ":push"]
                    require(old["decision"] == "refused", f"{name} was not refused")
                now = list(pool.map(lambda n: dict(decision="refused", source=known[n][0]) if n in known else
                                    worker("complete", params, exp["scenes"][n], command, tiers), exp["scenes"]))
                for (name, scene), before in zip(exp["scenes"].items(), now):
                    row = summary["rows"][name] = dict(scene=scene, before=before)
                    require(not before.get("error"), f"{name}: {before.get('error')}")
                    if before["decision"] == "refused":
                        (xy, yaw, tray) = scene
                        pairs = planner.transfer.capture_mug_depth(dict(deepcopy(params["task"]), tray_xy_m=tray), xy, yaw)
                        est = planner.transfer.estimate_handle_heading(pairs, with_tray=True)
                        seen = [list(est["center_xy_m"]), est["heading_deg"], list(est["tray"]["center_xy_m"])]
                        row.update(seen=seen, **advise(pool, params, seen, command, tiers, rule))
                        if row["advice"]:
                            follow = tuple(a + e for a, e in zip(row["advice"], exp["placement_error"]))
                            row["after"] = pool.submit(worker, "complete", params, moved(scene, follow), command, tiers).result()
                    with log.open("a", encoding="utf8", newline="\n") as stream:
                        print(json.dumps(dict(tag=name, row=row), ensure_ascii=False, allow_nan=False), file=stream)
                    summary["unfinished"].remove(name)
                    print(name, before["decision"], row.get("advice"), row.get("margin"), row.get("s"),
                          (row.get("after") or {}).get("decision"), flush=True)
            refused = [r for r in summary["rows"].values() if r["before"]["decision"] == "refused"]
            good = [r for r in refused if r["advice"] and r["s"] <= rule["limit_s"] and r["after"]["decision"] == "landed"]
            def crashed(x):
                own = len(x.get("crashes", [])) if isinstance(x, dict) else 0
                inner = x.values() if isinstance(x, dict) else x if isinstance(x, list) else ()
                return own + sum(crashed(v) for v in inner if isinstance(v, (dict, list)))
            summary["totals"] = dict(crashes=crashed(summary["rows"]), refused=len(refused), advised=sum(bool(r["advice"]) for r in refused), success=len(good),
                                     go=len(refused) >= rule["min_refused"] and 3 * len(good) >= 2 * len(refused), contacts=sum(bool(r["after"].get("contact")) for r in refused if r.get("after")))
        except Exception as exc:
            summary["error"] = f"{type(exc).__name__}: {exc}"
            print(summary["error"], flush=True)
        if log.exists():
            rec.add_artifact(log)
        passed = not summary["unfinished"] and "error" not in summary
        if passed:
            rec.add_metric("success", summary["totals"]["success"], "count")
        finish_run(rec, summary, passed, "Every refused scene searched, advice re-checked with placement error.",
                   note="Deterministic simulation, null seed, concurrent workers. Go decision is separate from completeness. Pending review.")
    if not passed:
        raise SystemExit("Preserve evidence. Do not repeat this ID.")
