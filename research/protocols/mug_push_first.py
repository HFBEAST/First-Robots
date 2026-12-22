"""102. Live planning that probes insertion first, then checks the least disturbing entries in full.

Three arms share the frozen planner, every gate, the tier rule and the early exits:

- recorded: the original order over 36 entries.
- push: the same 36 entries, ordered by 101's insertion push.
- shifted: 36 entries again, with the four negative handle-axis offsets replaced by +0.625 to +1.0.

The planner is handed one entry at a time, so ranking cannot accept or reject anything.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, process_time
from unittest.mock import patch

from research.protocols import mug_guided_order as guided
from research.protocols import mug_live_retreat as live
from research.protocols import mug_push_probe as probe
from research.protocols.check_handoff import check, check_pending
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, finish_run, read_json, start_run, verified_result

planner, search = live.search.planner, live.search
ARMS = ("recorded", "push", "shifted")


def rank(params, est, radii, axes, row):
    """Probe every statically clear entry once. Least push first, then the planner's own order."""
    start = perf_counter()
    nodes = [n for n in probe.candidates(params, est, radii, axes) if n["path"]]
    for n in nodes:
        n.update(probe.push(params, est, n["path"]))
    nodes = [n for n in nodes if n["push_mm"] is not None]
    nodes.sort(key=lambda n: (n["push_mm"], n["tier"], n["axis"]))
    row["probe"] = dict(entries=len(nodes), s=perf_counter() - start,
                        order=[[radii[n["tier"]], axes[n["axis"]], n["push_mm"]] for n in nodes])
    return nodes


def plan_once(params, physical, command, row, extra_tiers, arm, shifted_axes):
    require(arm in ARMS, "Unknown arm")
    if arm == "recorded":
        return live.plan_once(params, physical, command, row, extra_tiers, early=True)
    params = deepcopy(params)
    settings = params["frozen"]["planner"]
    original, choose = list(settings["axis_radii"]), planner.choose_distance
    axes = original if arm == "push" else list(shifted_axes)
    queue = []
    start, cpu = perf_counter(), process_time()
    screen = live.RetreatScreen(params, row)

    def single(node, radii):
        # The planner reads the axis list whenever it opens an entry, so each one-entry tier brings its own.
        settings["axis_radii"] = [axes[node["axis"]]]
        return dict(radii=radii[node["tier"]], sites=[node["path"]["entry"]], reachable=[True], count=1)

    def ranked(model, task, heading, _, tiers):
        est = row["observation"]
        selection = choose(model, task, heading, dict(settings, axis_radii=original), tiers)
        if not selection["selected"]:
            return selection
        ladder = dict(params, experiment=params["frozen_strategy"])
        radii = [s["radii"] for s in [selection["selected"], *search.extend(ladder, selection, est, extra_tiers, lambda i: None)]]
        nodes = rank(params, est, radii, axes, row)
        queue.extend((n, radii) for n in nodes)
        return dict(scans=selection["scans"], selected=single(*queue.pop(0)) if queue else None)

    def rest(*_):
        while queue:
            yield single(*queue.pop(0))

    with patch.object(planner, "choose_distance", ranked), patch.object(planner, "groups", rest), \
            patch.object(planner, "check_path", screen):
        cameras = planner.plan_once(params, physical, command, row)
    row["timing"] = dict(wall_s=perf_counter() - start, cpu_s=process_time() - cpu, matching_s=screen.seconds)
    return cameras


def measure(params, physical, command, extra_tiers, arm, shifted_axes):
    row = {}
    try:
        cameras = plan_once(params, physical, command, row, extra_tiers, arm, shifted_axes)
        print(physical, arm, row["decision"], row["timing"], flush=True)
        if row["decision"] == "ready":
            planner.execute(params, physical, cameras, row)
        search.validate_execution(row)
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def isolated(*args):
    worker = """from contextlib import redirect_stdout
import json, sys
from research.protocols.mug_push_first import measure
with redirect_stdout(sys.stderr):
    row = measure(*json.load(sys.stdin))
print(json.dumps(row, ensure_ascii=False, allow_nan=False))
"""
    child = subprocess.run([sys.executable, "-B", "-X", "utf8", "-X", "faulthandler", "-c", worker],
                           input=json.dumps(args), stdout=subprocess.PIPE, encoding="utf8", timeout=3600, check=True)
    return json.loads(child.stdout)


def prepare_workers():
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", "import research.protocols.mug_push_first"], check=True, cwd=ROOT)


def facts(row):
    out = dict(decision=row["decision"], entries=len(guided.by_entry(row)), computed=guided.computed(row),
               wall_s=row["timing"]["wall_s"], probe_s=row.get("probe", {}).get("s", 0.0))
    if row["decision"] == "landed":
        out.update(entry=row["path"]["entry"], radii=row["distance_radii"], center_error_mm=row["center_error_mm"])
        if "probe" in row:
            # How deep in the ranking the accepted entry sat, and what the ranking put first.
            out.update(accepted_rank=len(guided.by_entry(row)), accepted_axis=row["probe"]["order"][len(guided.by_entry(row)) - 1][1])
    if "probe" in row:
        out["first"] = row["probe"]["order"][0]
    return out


def compare(a, b, same_set):
    """Entries tried in both arms must agree exactly. Two refusals over one set must have tried all of it."""
    require(a["observation"] == b["observation"] and a["direct"] == b["direct"], "Different observation")
    x, y = guided.by_entry(a), guided.by_entry(b)
    shared = [k for k in y if k in x]
    require(all(x[k] == y[k] for k in shared), "An entry's outcome depends on the order")
    if same_set and a["decision"] == b["decision"] == "refused":
        tried = lambda e: {k for k, v in e.items() if any(p not in ("via", "pregrasp", "descend")
                                                          for p in (t["reason"].split(":")[-1] for t in v["attempts"]))}
        require(tried(x) == tried(y), "Refusals tried different entries")
    return dict(shared=len(shared), lost=a["decision"] == "landed" and b["decision"] != "landed",
                gained=a["decision"] != "landed" and b["decision"] == "landed")


def run(script, config):
    exp = read_json(config)
    state = read_json(ROOT / "research/handoff.json")
    check_pending(state, exp)
    check(state)
    files = [Path(__file__), Path(probe.__file__), ROOT / "research/handoff.json"]
    _, offline = verified_result(exp["predecessor"], files)
    m100, r100 = verified_result(exp["refusals"], files)
    m98, r98 = verified_result(exp["live_control"], files)
    params = {k: v for k, v in m98["execution"]["parameters"].items() if k not in ("experiment", "trial")}
    trial = m98["execution"]["parameters"]["trial"]
    for item in m100["inputs"]:
        name = item["path"]
        if name.startswith(("src/", "config/", "assets/", "research/protocols/", "research/configs/")):
            path = ROOT / name
            require("sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], name)
            if name.startswith(("config/", "research/")) and path.name != "pick_place_evidence.py" and path not in files:
                files.append(path)
    require(Path(live.__file__) in files and Path(guided.__file__) in files, "Planner is not the 100 version")
    known = m100["execution"]["parameters"]["experiment"]
    past = [trial["physical"], *known["seen"], *known["scenes"].values()]
    require(not any(s in past for s in exp["scenes"].values()), "Scene already planned")
    axes = exp["shifted_axes"]
    require(len(axes) == len(params["frozen"]["planner"]["axis_radii"]) and min(axes) == 0, "Candidate budget changed")
    jobs = {"control:push": (trial["physical"], "push")}
    jobs.update({f"{n}:shifted": (known["scenes"][n], "shifted") for n in exp["refused"]})
    jobs.update({f"{n}:{arm}": (physical, arm) for n, physical in exp["scenes"].items() for arm in ARMS})
    prepare_workers()
    summary = dict(unfinished=[*jobs, "comparison"], rows={}, facts={}, pairs={})
    log = ROOT / "research/artifacts" / exp["experiment_id"] / "progress.jsonl"
    with start_run(script, config, dict(params, trial=trial, experiment=exp), files, exp["question"]) as rec:
        rec.manifest["code"]["repository"] = "."
        rec.manifest["execution"]["command"][0] = "python"
        log.parent.mkdir(parents=True)

        def save(tag, row):
            with log.open("a", encoding="utf8", newline="\n") as stream:
                print(json.dumps(dict(tag=tag, row=row), ensure_ascii=False, allow_nan=False), file=stream)

        with ThreadPoolExecutor(max_workers=3) as pool:
            pending = {pool.submit(isolated, params, physical, trial["command"], trial["extra_tiers"], arm, axes): tag
                       for tag, (physical, arm) in jobs.items()}
            for job in as_completed(pending):
                tag, row = pending[job], {}
                try:
                    row = job.result()
                    if "error" not in row:
                        summary["unfinished"].remove(tag)
                        summary["facts"][tag] = facts(row)
                except subprocess.CalledProcessError as exc:
                    row["error"] = f"Worker exit {exc.returncode}"
                except subprocess.TimeoutExpired:
                    row["error"] = "Worker timeout"
                summary["rows"][tag] = row
                save(tag, row)
                print(tag, row.get("error") or summary["facts"][tag], flush=True)
        if summary["unfinished"] == ["comparison"]:
            try:
                rows, old = summary["rows"], r98["rows"]["early"]
                control = rows["control:push"]
                expected = offline["rows"]["cup_plus"]["orders"]["push"]
                summary["pairs"]["control"] = compare(old, control, True)
                require(guided.computed(control) == expected["early"] and len(guided.by_entry(control)) == expected["entries"]
                        and all(control[k] == old[k] for k in ("path", "feedback", "actual", "cancel")), "Live wiring differs from 101")
                for n in exp["refused"]:
                    summary["pairs"][n + ":shifted"] = compare(r100["rows"][n + ":recorded"], rows[n + ":shifted"], False)
                for n in exp["scenes"]:
                    for arm in ("push", "shifted"):
                        summary["pairs"][f"{n}:{arm}"] = compare(rows[n + ":recorded"], rows[f"{n}:{arm}"], arm == "push")
                summary["unfinished"].remove("comparison")
            except Exception as exc:
                summary["error"] = f"{type(exc).__name__}: {exc}"
            save("comparison", dict(pairs=summary["pairs"], error=summary.get("error")))
            print(json.dumps(summary["pairs"]), summary.get("error"), flush=True)
        rec.add_artifact(log)
        passed = not summary["unfinished"]
        if passed:
            for arm in ARMS:
                rec.add_metric("computed_" + arm, sum(summary["facts"][f"{n}:{arm}"]["computed"] for n in exp["scenes"]), "count")
                rec.add_metric("landed_" + arm, sum(summary["facts"][f"{n}:{arm}"]["decision"] == "landed" for n in exp["scenes"]), "count")
        finish_run(rec, summary, passed, "Known scene matches 101, shared entries identical in every arm, all scenes compared.",
                   note="Deterministic simulation, null seed. Three concurrent workers, timings are single observations. Pending review.")
    if not passed:
        raise SystemExit("Preserve incomplete evidence. Do not repeat this ID.")
