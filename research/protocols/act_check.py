"""Does "preview first, else say what to change" work when a learned policy moves the arm (PD-20261225-30)?

The policy is LeRobot's ACT, trained on act_demos: it saw only empty tables. Everybody sees the same noisy pictures of the same
table, and the same policy moves the arm in every way:
  direct    no check. Grip the part whose demonstrations started from the most similar mug pose
  familiar  like direct, but refuse when the policy's own picture features are further from every demonstration than 99 % of the
            demonstrations are from each other. The usual way to stop a policy from doing what it has not learned
  planner   the console as it is: its planner previews and advises (mug_things.advise), the policy moves
  touched   the policy itself is previewed on the table as seen; the console's advice code names the things it would touch
  clear     the same previews, but whenever the policy cannot do it as it is, everything has to go
  policy    the same previews, but every choice of things is tried, so that a thing which only confuses the policy can be named too
Four more with all seen things painted over in the policy's pictures (act_erase), while they stay solid in every preview:
  erased_blind    like direct, no preview
  erased_planner  like planner
  erased          like touched: what the policy would still hit is named. A thing that only confuses it needs no person any more
  erased_every    like policy
Things have a random colour. A preview does not know it and shows plain sand-coloured columns. A preview of the policy counts only
when VARIANTS runs pass: one of the table as seen, the others with random colours, cameras a little off and the mug a little off.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import itertools
import json
from pathlib import Path
import random
import sys
import time

import mujoco
import numpy as np

from research.protocols import act_demos as ad, act_model as am

ROUNDS, VARIANTS = 3, 3
WAYS = "planner", "touched", "clear", "policy"
ERASED = "erased_planner", "erased", "erased_every"
OUT = Path(__file__).resolve().parents[2] / "research/reports"


@lru_cache(1)
def known(name):
    d = np.load(ad.OUT / f"{name}-known.npz")
    return d["features"], float(d["usual"])


def familiar(name, pose, things, colours, shift):
    from research.protocols import act_eyes
    import torch

    model, data, _ = act_eyes.table((pose[0] / 1000, pose[1] / 1000), pose[2], things, colours=colours, shift=shift)
    mujoco.mj_forward(model, data)
    eyes = act_eyes.Eyes(model)
    gist = am.policy(name).gist(torch.from_numpy(eyes(data)[None]))
    eyes.close()
    mine, usual = known(name)
    return bool(np.linalg.norm(mine - gist, axis=1).min() <= usual)


@lru_cache(1)
def demonstrated(data):
    """(per grasp the mug rows of the demonstrations, per grasp the distance that 99 % of them have to their nearest neighbour)."""
    d = np.load(ad.OUT / f"{data}.npz")
    rows = np.array([am.mug_row((p[0] / 1000, p[1] / 1000), p[2], ad.PARTS[k])[:4] for p, k in zip(d["pose"], d["part"])])
    out = {}
    for k, part in enumerate(ad.PARTS):
        mine = rows[d["part"] == k]
        far = np.linalg.norm(mine[:, None] - mine[None], axis=2)
        np.fill_diagonal(far, np.inf)
        out[part] = mine, float(np.quantile(far.min(axis=1), .99))
    return out


def nearest(data, seen):
    """The grasp whose demonstrations started from the most similar mug pose."""
    row, best = np.array(am.mug_row(seen["center_xy_m"], seen["heading_deg"], ad.PARTS[0])[:4]), []
    for part, (mine, usual) in demonstrated(data).items():
        best.append((float(np.linalg.norm(mine - row, axis=1).min()) / usual, part))
    return min(best)[1]


def view(row, pose, things, calibration, k):
    from first_robots import mug_things
    from research.protocols import clutter as c

    seen, found = mug_things.estimate_scene(c.capture(pose, things, calibration, np.random.default_rng([row["seed"], 1 + k])), with_tray=True)
    return dict(seen, things=found, yaw=seen["heading_deg"], tray_xy_m=seen["tray"]["center_xy_m"])


def runner(way, name, seen):
    """run(part, turn, things) -> (passed, trace) in the scene as seen, for mug_things.advise."""
    from first_robots import mug_things
    from research.protocols import act_erase, act_eyes, clutter as c

    tried = seen.setdefault("tried", {})  # The ways that preview the same thing share their previews.
    planned = way in ("planner", "erased_planner")

    def run(part, turn, things):
        key = planned, way in ERASED and not planned and bool(things), part, turn, tuple(map(id, things))
        if key not in tried:
            tried[key] = preview(part, turn, things)
        return tried[key]

    def preview(part, turn, things):
        (solids, owner), heading = mug_things.columns(things), (seen["yaw"] + turn) % 360
        if planned:
            r = c.run_plan(seen, solids, part, turn)
        else:
            told, path = (tuple(seen["center_xy_m"]), heading), None
            wipe = lambda: act_erase.Wipe(told, solids, seen["tray_xy_m"], path) if way in ERASED and solids else None
            r = am.rollout(am.policy(name), told, part, told, solids, seen["tray_xy_m"], wipe=wipe())
            path = r["trace"]["qpos"]
            for k in range(1, VARIANTS):
                if not r["ok"]:
                    break
                rng = np.random.default_rng(k)  # The same variants for every candidate.
                paint, off = rng.uniform(.05, .95, (len(things) + 1, 3)), rng.normal(0, .0015, 2)
                r = am.rollout(am.policy(name), told, part, ((told[0][0] + off[0], told[0][1] + off[1]), heading + rng.normal(0, 1.5)), solids,
                               seen["tray_xy_m"], colours=[paint[o] for o in owner], shift=act_eyes.draw_shift(rng), wipe=wipe())
        return r["ok"], r["trace"]
    return run


def turns(seen):
    from first_robots.mug_session import TURN_TARGETS_DEG

    return sorted(((t - seen["yaw"] + 180) % 360 - 180 for t in TURN_TARGETS_DEG), key=abs)


def passed_by(seen, turn, trace):
    """Indices of the seen things that a run would have touched, had they been there."""
    from first_robots import mug_things

    task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
    task["tray_xy_m"] = tuple(seen["tray_xy_m"])
    return mug_things.in_the_way(task, tuple(seen["center_xy_m"]), (seen["yaw"] + turn) % 360, trace, seen["things"])


def advise(way, name, seen):
    from first_robots import mug_things
    from first_robots.mug_session import TURN_SLACK_DEG

    preview = runner(way, name, seen)
    if way in ("planner", "touched", "erased_planner", "erased"):
        return mug_things.advise(preview, lambda turn, trace: passed_by(seen, turn, trace), seen["things"], ad.PARTS, turns(seen), TURN_SLACK_DEG)
    # A policy with eyes can be put off by a thing it never touches, so which contacts happen does not tell what to take away.
    # Try every choice, fewest changes first; taking away goes before turning.
    everything = range(len(seen["things"]))
    for changes in range(1, len(everything) + 2):
        for turn in (0., *turns(seen)):
            if way == "clear" and changes != len(everything) + bool(turn):
                continue
            for take in itertools.combinations(everything, changes - bool(turn)):
                rest = [t for k, t in enumerate(seen["things"]) if k not in take]
                for part in ad.PARTS:
                    got = []
                    for off in (0.,) if turn == 0 else (0., -TURN_SLACK_DEG, TURN_SLACK_DEG):
                        ok, trace = preview(part, turn + off, rest)
                        if not ok:
                            break
                        got.append((turn + off, trace))
                    else:
                        near = set().union(*(passed_by(seen, *g) for g in got)) if take else set()
                        return dict(turn=turn, take=list(take), part=part, only_confusing=len(set(take) - near))
    return None


def act(name, seen, part, pose, things, colours, shift, erase=False):
    """The real run: the policy sees the real table with real colours through slightly displaced cameras. With `erase` the seen things
    are painted over, with the mug where one preview had it at that moment."""
    from first_robots import mug_things
    from research.protocols import act_erase

    told, wipe = (tuple(seen["center_xy_m"]), seen["yaw"]), None
    if erase and seen["things"]:
        solids = mug_things.columns(seen["things"])[0]
        path = am.rollout(am.policy(name), told, part, told, solids, seen["tray_xy_m"], wipe=act_erase.Wipe(told, solids, seen["tray_xy_m"]))
        wipe = act_erase.Wipe(told, solids, seen["tray_xy_m"], path["trace"]["qpos"])
    r = am.rollout(am.policy(name), told, part, ((pose[0] / 1000, pose[1] / 1000), pose[2]), tuple(things),
                   colours=[colours[tuple(t)] for t in things], shift=shift, wipe=wipe)
    return dict(part=part, ok=r["ok"], reason=r["reason"], contact=r["contact"], tick=r["tick"])


def run(job):
    from research.protocols import clutter as c, clutter_check as cc, depth_noise as dn

    name, data, row, *ways = job
    things = c.draw_things(random.Random(row["seed"]), row["count"], row["pose"]) if row["count"] else []
    calibration, begin = dn.draw_calibration(np.random.default_rng([row["seed"], 0]), .002, .2), time.perf_counter()
    out, paint = dict(row, things=things, ways={}), np.random.default_rng([row["seed"], 99])
    colours = {tuple(t): paint.uniform(.05, .95, 3).tolist() for t in things}
    shift = [(-offset, -turn) for offset, turn in calibration]  # The cameras stand there, and everybody believes they are in place.
    try:
        first = view(row, row["pose"], things, calibration, 0)
    except ValueError as e:
        return dict(out, unseen=str(e))
    part = nearest(data, first)
    done = {}  # The policy and the simulator are deterministic: same table, same grasp, same run.

    def once(seen, part, pose, left, k, erase=False):
        key = (k, part, tuple(pose), tuple(map(tuple, left)), erase)
        if key not in done:
            done[key] = act(name, seen, part, pose, left, colours, shift, erase)
        return done[key]

    out["direct"], out["familiar"] = once(first, part, row["pose"], things, 0), familiar(name, row["pose"], things, list(colours.values()), shift)
    if any(way in ERASED for way in ways):
        out["erased_blind"] = once(first, part, row["pose"], things, 0, True)
    for way in ways or WAYS:
        pose, left, seen, log = row["pose"], things, first, dict(steps=[], taken=0, turned=0)
        for k in range(ROUNDS + 1):
            go = next((p for p in ad.PARTS if runner(way, name, seen)(p, 0., seen["things"])[0]), None)
            if go:
                log.update(end="ran", run=once(seen, go, pose, left, k, way in ERASED))
                break
            if k == ROUNDS:
                log["end"] = "still refused"
                break
            t = time.perf_counter()
            advice = advise(way, name, seen)
            log.setdefault("think_s", round(time.perf_counter() - t, 1))
            if advice is None:
                log["end"] = "no advice"
                break
            log["steps"].append(c.say(seen, seen["things"], advice))
            log.setdefault("advice", advice)
            pose, left, taken = cc.follow(pose, left, seen, advice, row["off"])
            log["taken"] += taken
            log["only_confusing"] = log.get("only_confusing", 0) + advice.get("only_confusing", 0)
            log["turned"] += bool(advice["turn"])
            try:
                seen = view(row, pose, left, calibration, k + 1)
            except ValueError as e:
                log["end"] = "unseen: " + str(e)
                break
        out["ways"][way] = log
    return dict(out, wall_s=round(time.perf_counter() - begin, 1))


def summary(rows, ways=WAYS):
    from research.protocols.clutter_check import above

    looked = [r for r in rows if "unseen" not in r]
    share = lambda k, n: f"{k}/{n} = {100 * k / max(n, 1):.1f} % (95 % upper {100 * above(k, n):.1f} %)"
    direct = [r["direct"]["ok"] for r in looked]
    sure = [r["direct"]["ok"] for r in looked if r["familiar"]]
    out = dict(layouts=len(rows), unseen=len(rows) - len(looked), direct_failed=share(direct.count(False), len(direct)),
               familiar_failed=share(sure.count(False), len(sure)), familiar_refused_what_direct_can_do=sum(r["direct"]["ok"] and not r["familiar"] for r in looked))
    for way in ways:
        log = [r["ways"][way] for r in looked]
        ran = [g["run"] for g in log if g["end"] == "ran"]
        now, asked = [g for g in log if not g["steps"] and g["end"] == "ran"], [g for g in log if g["steps"] or g["end"] != "ran"]
        out[way] = dict(
            failed_when_it_said_yes=share(sum(not r["ok"] for r in ran), len(ran)), at_once=len(now), at_once_failed=sum(not g["run"]["ok"] for g in now),
            refused_first=len(asked), first_advice_done=sum(g["end"] == "ran" and len(g["steps"]) == 1 and g["run"]["ok"] for g in asked),
            done_in_the_end=sum(g["end"] == "ran" and g["run"]["ok"] for g in log), taken=sum(g["taken"] for g in log), turned=sum(g["turned"] for g in log),
            only_confusing=sum(g.get("only_confusing", 0) for g in log), ends=dict(Counter(g["end"] for g in log)), touched_a_thing=sum(any(n.startswith("thing_") for n in r["contact"]) for r in ran),
            lost_to=dict(Counter((r["reason"] + " " + " ".join(sorted({n.split("_")[0] for n in r["contact"]}))).strip() for r in ran if not r["ok"])))
    if "policy" not in ways:
        return out
    out["refused_by_policy_preview_what_direct_can_do"] = sum(r["direct"]["ok"] and bool(r["ways"]["policy"]["steps"] or r["ways"]["policy"]["end"] != "ran") for r in looked)
    out["think_s"] = float(np.median([r["ways"]["policy"].get("think_s", 0) for r in looked if r["ways"]["policy"]["steps"]] or [0]))
    return out


def limits(rows):
    """The three limits of research/experiments/act-advice.plan.md, fixed before the confirming run."""
    from research.protocols.clutter_check import sign_p

    logs = [r["ways"] for r in rows if "unseen" not in r]
    failed = lambda way: [g[way]["end"] == "ran" and not g[way]["run"]["ok"] for g in logs]
    done = lambda way: [g[way]["end"] == "ran" and g[way]["run"]["ok"] for g in logs]
    hands = lambda way: sum(g[way]["taken"] + g[way]["turned"] for g in logs)

    def pair(a, b):
        only = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
        return dict(both=sum(x and y for x, y in zip(a, b)), only_first=only[0], only_second=only[1], p=round(sign_p(*only), 5))
    one, two = pair(failed("planner"), failed("policy")), pair(done("policy"), done("touched"))
    three = dict(hands_policy=hands("policy"), hands_clear=hands("clear"), done_policy=sum(done("policy")), done_clear=sum(done("clear")))
    return dict(
        fails_less_than_with_the_planners_preview=dict(one, met=one["only_first"] > one["only_second"] and one["p"] < .05),
        does_more_than_naming_touched_things=dict(two, met=two["only_first"] > two["only_second"] and two["p"] < .05),
        asks_less_than_clearing_the_table=dict(three, met=4 * three["hands_policy"] <= 3 * three["hands_clear"] and three["done_policy"] >= three["done_clear"]))


def layouts(count, seed):
    """As in clutter_check, every fourth table without anything else on it."""
    from research.protocols import clutter_check as cc

    return [dict(r, count=0 if k % 4 == 3 else r["count"]) for k, r in enumerate(cc.layouts(count, seed))]


if __name__ == "__main__":
    name, data, count, seed, keep = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), "--keep" in sys.argv
    target, begin = OUT / f"20261225-act-{name}.json", time.time()
    if keep and target.exists():
        raise SystemExit("already run")
    with ProcessPoolExecutor(14) as pool:
        got = list(pool.map(run, [(name, data, r) for r in layouts(count, seed)]))
    result = dict(summary(got), limits=limits(got))
    print(json.dumps(result, ensure_ascii=False, indent=1), round(time.time() - begin), "s")
    if keep:
        target.write_text(json.dumps(dict(seed=seed, policy=name, data=data, summary=result, rows=got), ensure_ascii=False, default=float) + "\n", encoding="utf-8", newline="\n")
