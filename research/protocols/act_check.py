"""Does "preview first, else say what to change" work when a learned policy moves the arm (PD-20261225-30)?

The policy is LeRobot's ACT, trained on act_demos: it saw only empty tables. Everybody sees the same noisy pictures of the same
table, and the same policy moves the arm in every way:
  direct    no check. Grip the part whose demonstrations started from the most similar mug pose
  familiar  like direct, but refuse when the policy's own picture features are further from every demonstration than 99 % of the
            demonstrations are from each other. The usual way to stop a policy from doing what it has not learned
  planner   the console as it is: its planner previews and advises (mug_things.advise), the policy moves
  policy    the policy itself is previewed on the table as seen, and the fewest changes whose preview passes are advised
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
    from research.protocols import act_eyes, clutter as c

    def run(part, turn, things):
        (solids, owner), heading = mug_things.columns(things), (seen["yaw"] + turn) % 360
        if way == "planner":
            r = c.run_plan(seen, solids, part, turn)
        else:
            told = (tuple(seen["center_xy_m"]), heading)
            r = am.rollout(am.policy(name), told, part, told, solids, seen["tray_xy_m"])
            for k in range(1, VARIANTS):
                if not r["ok"]:
                    break
                rng = np.random.default_rng(k)  # The same variants for every candidate.
                paint, off = rng.uniform(.05, .95, (len(things) + 1, 3)), rng.normal(0, .0015, 2)
                r = am.rollout(am.policy(name), told, part, ((told[0][0] + off[0], told[0][1] + off[1]), heading + rng.normal(0, 1.5)), solids,
                               seen["tray_xy_m"], colours=[paint[o] for o in owner], shift=act_eyes.draw_shift(rng))
        return r["ok"], r["trace"]
    return run


def turns(seen):
    from first_robots.mug_session import TURN_TARGETS_DEG

    return sorted(((t - seen["yaw"] + 180) % 360 - 180 for t in TURN_TARGETS_DEG), key=abs)


def advise(way, name, seen):
    from first_robots import mug_things
    from first_robots.mug_session import TURN_SLACK_DEG

    preview = runner(way, name, seen)
    if way == "planner":
        task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
        task["tray_xy_m"], center = tuple(seen["tray_xy_m"]), tuple(seen["center_xy_m"])
        return mug_things.advise(
            preview, lambda turn, trace: mug_things.in_the_way(task, center, (seen["yaw"] + turn) % 360, trace, seen["things"]),
            seen["things"], ad.PARTS, turns(seen), TURN_SLACK_DEG)
    # A policy with eyes can be put off by a thing it never touches, so which contacts happen does not tell what to take away.
    # Try every choice, fewest changes first; taking away goes before turning.
    everything = range(len(seen["things"]))
    for changes in range(1, len(everything) + 2):
        for turn in (0., *turns(seen)):
            for take in itertools.combinations(everything, changes - bool(turn)):
                rest = [t for k, t in enumerate(seen["things"]) if k not in take]
                for part in ad.PARTS:
                    if all(preview(part, turn + off, rest)[0] for off in ((0.,) if turn == 0 else (0., -TURN_SLACK_DEG, TURN_SLACK_DEG))):
                        return dict(turn=turn, take=list(take), part=part)
    return None


def act(name, seen, part, pose, things, colours, shift):
    """The real run: the policy sees the real table with real colours through slightly displaced cameras."""
    r = am.rollout(am.policy(name), (tuple(seen["center_xy_m"]), seen["yaw"]), part, ((pose[0] / 1000, pose[1] / 1000), pose[2]), tuple(things),
                   colours=[colours[tuple(t)] for t in things], shift=shift)
    return dict(part=part, ok=r["ok"], reason=r["reason"], contact=r["contact"], tick=r["tick"])


def run(job):
    from research.protocols import clutter as c, clutter_check as cc, depth_noise as dn

    name, data, row = job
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

    def once(seen, part, pose, left, k):
        key = (k, part, tuple(pose), tuple(map(tuple, left)))
        if key not in done:
            done[key] = act(name, seen, part, pose, left, colours, shift)
        return done[key]

    out["direct"], out["familiar"] = once(first, part, row["pose"], things, 0), familiar(name, row["pose"], things, list(colours.values()), shift)
    for way in ("planner", "policy"):
        pose, left, seen, log = row["pose"], things, first, dict(steps=[], taken=0, turned=0)
        for k in range(ROUNDS + 1):
            go = next((p for p in ad.PARTS if runner(way, name, seen)(p, 0., seen["things"])[0]), None)
            if go:
                log.update(end="ran", run=once(seen, go, pose, left, k))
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
            log["turned"] += bool(advice["turn"])
            try:
                seen = view(row, pose, left, calibration, k + 1)
            except ValueError as e:
                log["end"] = "unseen: " + str(e)
                break
        out["ways"][way] = log
    return dict(out, wall_s=round(time.perf_counter() - begin, 1))


def summary(rows):
    from research.protocols.clutter_check import above

    looked = [r for r in rows if "unseen" not in r]
    share = lambda k, n: f"{k}/{n} = {100 * k / max(n, 1):.1f} % (95 % upper {100 * above(k, n):.1f} %)"
    direct = [r["direct"]["ok"] for r in looked]
    sure = [r["direct"]["ok"] for r in looked if r["familiar"]]
    out = dict(layouts=len(rows), unseen=len(rows) - len(looked), direct_failed=share(direct.count(False), len(direct)),
               familiar_failed=share(sure.count(False), len(sure)), familiar_refused_what_direct_can_do=sum(r["direct"]["ok"] and not r["familiar"] for r in looked))
    for way in ("planner", "policy"):
        log = [r["ways"][way] for r in looked]
        ran = [g["run"] for g in log if g["end"] == "ran"]
        now, asked = [g for g in log if not g["steps"] and g["end"] == "ran"], [g for g in log if g["steps"] or g["end"] != "ran"]
        out[way] = dict(
            failed_when_it_said_yes=share(sum(not r["ok"] for r in ran), len(ran)), at_once=len(now), at_once_failed=sum(not g["run"]["ok"] for g in now),
            refused_first=len(asked), first_advice_done=sum(g["end"] == "ran" and len(g["steps"]) == 1 and g["run"]["ok"] for g in asked),
            done_in_the_end=sum(g["end"] == "ran" and g["run"]["ok"] for g in log), taken=sum(g["taken"] for g in log), turned=sum(g["turned"] for g in log),
            ends=dict(Counter(g["end"] for g in log)), touched_a_thing=sum(any(n.startswith("thing_") for n in r["contact"]) for r in ran),
            lost_to=dict(Counter((r["reason"] + " " + " ".join(sorted({n.split("_")[0] for n in r["contact"]}))).strip() for r in ran if not r["ok"])))
    out["refused_by_policy_preview_what_direct_can_do"] = sum(r["direct"]["ok"] and bool(r["ways"]["policy"]["steps"] or r["ways"]["policy"]["end"] != "ran") for r in looked)
    out["think_s"] = float(np.median([r["ways"]["policy"].get("think_s", 0) for r in looked if r["ways"]["policy"]["steps"]] or [0]))
    return out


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
    result = summary(got)
    print(json.dumps(result, ensure_ascii=False, indent=1), round(time.time() - begin), "s")
    if keep:
        target.write_text(json.dumps(dict(seed=seed, policy=name, data=data, summary=result, rows=got), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
