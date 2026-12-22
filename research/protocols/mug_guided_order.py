"""100. Live holdout of the progress-guided entry order on scenes never planned before.

The frozen planner asks a generator for further entry tiers. Handing it one entry at a time, chosen by how
far each axis got so far, changes the order and nothing else: same candidates, checks, gates, early exits
and tier limit. Workers receive the scene, command, limit and order name only.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time
from unittest.mock import patch

import mujoco
import numpy as np

from research.protocols import mug_live_retreat as live
from research.protocols import mug_order_replay as replay
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

search, planner, plan = live.search, live.search.planner, replay.plan
ORDERS = ("recorded", "progress")


def entry_score(row, site):
    return replay.progress([a for a in row["attempts"] if a["path"]["entry"] == site],
                           [c for c in row["checks"] if c["path"]["entry"] == site])


def one_by_one(row, tiers):
    """Tier 0 has been searched. Yield single-entry tiers, furthest-reaching axis first, shallow and early on ties."""
    axes = range(len(tiers[0]["sites"]))
    score = {a: entry_score(row, tiers[0]["sites"][a]) for a in axes}
    depth = {a: 1 for a in axes}
    while True:
        open_axes = [a for a in axes if depth[a] < len(tiers)]
        if not open_axes:
            return
        axis = max(open_axes, key=lambda a: (score[a], -depth[a], -a))
        scan = tiers[depth[axis]]
        depth[axis] += 1
        if scan["reachable"][axis]:
            yield dict(scan, reachable=[a == axis for a in axes], count=1)
            score[axis] = entry_score(row, scan["sites"][axis])


def plan_once(params, physical, command, row, extra_tiers, order):
    """live.plan_once with early exits, plus a choice of order."""
    require(order in ORDERS, "Unknown order")
    if order == "recorded":
        return live.plan_once(params, physical, command, row, extra_tiers, early=True)
    start, cpu = perf_counter(), process_time()
    screen = live.RetreatScreen(params, row)

    def guided(settings, selection, est):
        tiers = [selection["selected"], *search.extend(settings, selection, est, extra_tiers, lambda index: None)]
        yield from one_by_one(row, tiers)

    with patch.object(planner, "groups", guided), patch.object(planner, "check_path", screen):
        cameras = planner.plan_once(params, physical, command, row)
    row["timing"] = dict(wall_s=perf_counter() - start, cpu_s=process_time() - cpu, matching_s=screen.seconds)
    return cameras


def measure(params, physical, command, extra_tiers, order):
    row = {}
    try:
        cameras = plan_once(params, physical, command, row, extra_tiers, order)
        print(physical, order, row["decision"], row["timing"], flush=True)
        if row["decision"] == "ready":
            planner.execute(params, physical, cameras, row)
        search.validate_execution(row)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def isolated(*args):
    worker = """from contextlib import redirect_stdout
import json, sys
from research.protocols.mug_guided_order import measure
with redirect_stdout(sys.stderr):
    row = measure(*json.load(sys.stdin))
print(json.dumps(row, ensure_ascii=False, allow_nan=False))
"""
    child = subprocess.run([sys.executable, "-B", "-X", "utf8", "-X", "faulthandler", "-c", worker],
                           input=json.dumps(args), stdout=subprocess.PIPE, encoding="utf8", timeout=3600, check=True)
    return json.loads(child.stdout)


def prepare_workers():
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", "import research.protocols.mug_guided_order"],
                   check=True, cwd=ROOT)


def by_entry(row):
    """Everything recorded for each entry, in visiting order."""
    out = {}
    for a in row["attempts"]:
        out.setdefault(replay.key(a["path"]["entry"]), dict(attempts=[], checks=[]))["attempts"].append(a)
    for c in row["checks"]:
        out[replay.key(c["path"]["entry"])]["checks"].append(c)
    return out


def computed(row):
    return sum(row["calls"].values()) - sum(row["hits"].values())


def compare(recorded, guided):
    """Order must not change what any entry yields. Report which order did less work, whoever wins."""
    require(recorded["observation"] == guided["observation"] and recorded["direct"] == guided["direct"]
            and recorded["selection"] == guided["selection"], "Different observation or first tier")
    a, b = by_entry(recorded), by_entry(guided)
    shared = [k for k in b if k in a]
    require(all(a[k] == b[k] for k in shared), "An entry's outcome depends on the order")
    out = dict(shared_entries=len(shared), decisions=[recorded["decision"], guided["decision"]],
               entries=[len(a), len(b)], computed=[computed(recorded), computed(guided)],
               wall_s=[recorded["timing"]["wall_s"], guided["timing"]["wall_s"]],
               same_path=recorded.get("path") == guided.get("path"),
               lost=recorded["decision"] == "landed" and guided["decision"] != "landed")
    if recorded["decision"] == guided["decision"] == "refused":
        require(a == b and computed(recorded) == computed(guided) and recorded["feedback"] == guided["feedback"],
                "Exhausted searches differ")
    return out


def gap_profiles(params, est, sites):
    """Static gap at the entry and averaged on the way in. 099's path minimum was the shared grasp pose."""
    base, styles = params["task"], params["mug"]["fixture"]
    task, model, data = plan.scene(base, est, "body", plan.fixture_for(styles, est, "body"), est["tray"]["center_xy_m"])
    goal = plan.witness(model, task, task["grasp_site_world_m"])
    active = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
    mug = model.body("task_cylinder").id
    fixed = [g for g in active if model.body_weldid[model.geom_bodyid[g]] == 0]
    handle = [g for g in active if model.geom_bodyid[g] == mug and model.geom(g).name.startswith("handle_")]
    robot = [g for g in active if g not in fixed and model.geom_bodyid[g] != mug]
    out = []
    for site in sites:
        start = plan.witness(model, task, site)
        require(start is not None, "Unreachable entry")
        gaps = []
        for f in np.linspace(0, 1, 13):
            data.qpos[:6] = start + f * (goal - start)
            mujoco.mj_kinematics(model, data)
            gaps.append(min(mujoco.mj_geomDistance(model, data, r, o, .2, None) for r in robot for o in handle + fixed))
        out.append(dict(entry=float(gaps[0]), mean=float(np.mean(gaps))))
    return out


def static_orders(params, row, skipped):
    """Cost the two repaired gap orders on a recorded-order search that ended in an accepted entry."""
    grid, items = replay.catalogue(params, row, skipped)
    every = [(t, a) for t in range(len(grid)) for a in range(len(grid[0]))]
    profiles = gap_profiles(params, row["observation"], [grid[t][a] for t, a in every])
    out = dict(recorded=replay.replay(grid, items, lambda v: replay.in_order(every, v)))
    for name in ("entry", "mean"):
        order = [every[i] for i in sorted(range(len(every)), key=lambda i: -profiles[i][name])]
        out[name] = dict(replay.replay(grid, items, lambda v: replay.in_order(order, v)),
                         distinct=len({p[name] for p in profiles}))
    return {k: {f: v[f] for f in ("entries", "unknown", "full", "early", "last", "accepted", "distinct") if f in v}
            for k, v in out.items()}


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), ROOT / "research/handoff.json"]
    _, offline = verified_result(exp["predecessor"], files)
    m98, r98 = verified_result(exp["live_control"], files)
    _, r90 = verified_result(exp["cup_minus"], files)
    _, r91 = verified_result(exp["others"], files)
    _, r94 = verified_result(exp["prediction"], files)
    params = {k: v for k, v in m98["execution"]["parameters"].items() if k not in ("experiment", "trial")}
    trial = m98["execution"]["parameters"]["trial"]
    for item in m98["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py" and path not in files:
                files.append(path)
    files.append(Path(replay.__file__))
    require(Path(live.__file__) in files, "Planner is not the 098 version")
    scenes = exp["scenes"]
    past = [trial["physical"], *exp["seen"]]
    require(not any(s in past for s in scenes.values()), "Scene already planned")
    jobs = {"control:progress": (trial["physical"], "progress")}
    jobs.update({f"{name}:{order}": (physical, order) for name, physical in scenes.items() for order in ORDERS})
    prepare_workers()
    summary = dict(unfinished=[*jobs, "comparison"], rows={}, scenes={}, static={})
    log = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, trial=dict(trial, physical=scenes), experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        log.parent.mkdir(parents=True)

        def save(tag, row):
            with log.open("a", encoding="utf8", newline="\n") as stream:
                print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)

        with ThreadPoolExecutor(max_workers=3) as pool:
            pending = {pool.submit(isolated, params, physical, trial["command"], trial["extra_tiers"], order): tag
                       for tag, (physical, order) in jobs.items()}
            for job in as_completed(pending):
                tag, row = pending[job], {}
                try:
                    row = job.result()
                    if "error" not in row:
                        summary["unfinished"].remove(tag)
                except subprocess.CalledProcessError as exc:
                    row["error"] = f"Worker exit {exc.returncode}"
                except subprocess.TimeoutExpired:
                    row["error"] = "Worker timeout"
                summary["rows"][tag] = row
                save(tag, row)
                print(tag, row.get("error", row.get("decision")), row.get("timing", {}).get("wall_s"), flush=True)
        if summary["unfinished"] == ["comparison"]:
            try:
                rows = summary["rows"]
                known, guided = r98["rows"]["early"], rows["control:progress"]
                expected = offline["rows"]["cup_plus"]["orders"]["progress"]
                summary["control"] = compare(known, guided)
                require(computed(guided) == expected["early"] and len(by_entry(guided)) == expected["entries"]
                        and all(guided[k] == known[k] for k in ("path", "feedback", "actual", "cancel", "decision")),
                        "Live wiring differs from the 099 replay")
                for name in scenes:
                    summary["scenes"][name] = compare(rows[name + ":recorded"], rows[name + ":progress"])
                old = {"cup_minus": r90["rows"]["cup_minus"], **{k: v["plan"] for k, v in r91["rows"].items()}}
                for name, row in old.items():
                    summary["static"][name] = static_orders(params, row, r94["rows"][name]["extended"]["skipped"])
                for name in scenes:
                    row = rows[name + ":recorded"]
                    if row["decision"] == "landed" and len(row["groups"]) > 1:
                        summary["static"][name] = static_orders(params, row, [])
                summary["unfinished"].remove("comparison")
            except Exception as exc:
                summary["error"] = f"{type(exc).__name__}: {exc}"
            save("comparison", {k: summary.get(k) for k in ("control", "scenes", "static", "error")})
            print(json.dumps({k: summary.get(k) for k in ("control", "scenes", "error")}), flush=True)
        rec.add_artifact(log)
        passed = not summary["unfinished"]
        if passed:
            done = summary["scenes"].values()
            for i, order in enumerate(ORDERS):
                rec.add_metric("computed_" + order, sum(s["computed"][i] for s in done), "count")
                rec.add_metric("landed_" + order, sum(s["decisions"][i] == "landed" for s in done), "count")
        finish_run(rec, summary, passed, "Known scene matches the replay, entry outcomes independent of order, all scenes compared.",
                   note="Deterministic simulation, null seed. Three concurrent workers, timings are single observations. Pending review.")
    if not passed:
        raise SystemExit("Preserve incomplete evidence. Do not repeat this ID.")
