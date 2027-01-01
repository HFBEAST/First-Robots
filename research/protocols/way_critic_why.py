"""Why did the arm hardly move differently when it was told that the mug is empty, or full of hot coffee?

The report of 2027-01-01 said: because the grip from outside suits all four cases. That was read off the chosen ways, not tried. Here one thing at
a time is changed on the same 18 practice layouts (seed 78), to see what would have changed the motion. Measuring only, no pass mark.
1. Pace: the same motion, every part of it quicker. The 32 ways to choose from all have the same pace.
2. Squeeze: softer jaws, slippery mug, empty and full. The previews always tried a full mug too, whatever had been said.
3. Hot coffee: in the six places where the arm did not go ahead, every way with the strongest jaw, seven previews each; which limit said no, and
   how many places would be left with another limit of tilt.
`python -m research.protocols.way_critic_why`
"""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import statistics
import time

from research.protocols import gentle as g, pick_a_way as pw, real_mug_chain as chain, way_critic as c

SEEN, OUT = Path("research/reports/20270101-way-critic-circumstances.json"), Path("research/reports/20270101-way-critic-why.json")
STILL = "settle", "look"                                                # waiting for the simulation, not part of the motion
PLAY = g.play


def paced(job):
    """One way carried out `pace` times as quick."""
    name, way, pose, true, physics, pace = job
    took = []

    def play(model, data, moves, *rest):
        moves = [(n, p, j, s if n in STILL else s / pace) for n, p, j, s in moves]
        took.append(sum(m[3] for m in moves if m[0] not in STILL))
        return PLAY(model, data, moves, *rest)
    g.play = play
    try:
        r = g.take(way, pose, true, physics)
    finally:
        g.play = PLAY
    return dict(name=name, pace=pace, jaw_nm=way["jaw_nm"], seconds=round(sum(took), 1), **{k: r[k] for k in ("good", "why", "rise_mm", "touch_mm_s", "peak_n", "inside")})


def refused(job):
    """One way, one preview: how it ended and what of it a person would not accept with hot coffee."""
    place, pose, way, k, hot = job
    true, physics = (pose, None) if k < 0 else (tuple(a + b for a, b in zip(pose, pw.COPIES[k])), g.PHYSICS[k % 4])
    row, record = c.do(way, pose, true, physics)
    if row["why"] == "far":
        return dict(place=place, way=way, preview=k, far=True)
    table = record.table()
    return dict(place=place, way=way, preview=k, far=False, good=row["good"], why=row["why"], hard=row["peak_n"] > 10, tilt=c.worst(table, "tilt_deg"),
                other=[m["signal"] for m, _ in c.broken(table, hot) if m["mind"] == 3 and m["signal"] != "tilt_deg"])


def possible(rows, tilt):
    """Is there a way that holds in all previews, or misses in only one, with this limit of tilt? The rule of way_critic.choose."""
    for way in {json.dumps(r["way"], sort_keys=True) for r in rows}:
        mine = [r for r in rows if json.dumps(r["way"], sort_keys=True) == way]
        if any(r["far"] for r in mine):
            continue
        never = any(r["other"] or r["tilt"] > tilt or not r["good"] and r["why"] != "missed" for r in mine)
        slips = [not r["good"] or r["hard"] for r in mine]
        if not never and sum(slips) <= 1 and not slips[0]:              # the first preview stands first: preview -1
            return True
    return False


if __name__ == "__main__":
    from research.protocols.real_mug import spare_core

    spare_core()
    begin, old = time.time(), json.loads(SEEN.read_text(encoding="utf-8"))
    hot, moves, looks = old["lists"]["装满热咖啡"], [], []
    for place, ((seed, true), r) in enumerate(zip(c.starts(78, 18), old["rows"])):
        rng = random.Random(seed)
        rub, _ = rng.uniform(.5, 1.5), rng.uniform(1, g.FULL)
        pose, way = chain.seen(true, rng), r["out"]["原来的说法"]["way"]
        for name, weight in (("empty", 1.), ("full", g.FULL)):
            moves += [(name, dict(way, jaw_nm=None), pose, true, (rub, weight), pace) for pace in (1, 1.5, 2, 3, 4)]
            moves += [(name + ", slippery", dict(way, jaw_nm=nm), pose, true, (.5, weight), 1) for nm in (None, 1.5, .9, .6)]
        moves += [("empty, slippery", dict(way, jaw_nm=.9), pose, true, (.5, 1.), 3), ("full, slippery", dict(way, jaw_nm=1.5), pose, true, (.5, g.FULL), 1.5)]
        if not r["out"]["装满热咖啡"]:
            looks += [(place, pose, dict(w, jaw_nm=None), k, hot) for w in g.WAYS for k in range(-1, 6)]
    with ProcessPoolExecutor(18) as pool:
        ran, said = pool.map(paced, moves, chunksize=1), pool.map(refused, looks, chunksize=1)
        ran, said = list(ran), list(said)
    table = []
    for key in sorted({(r["name"], r["jaw_nm"] or 2.94, r["pace"]) for r in ran}):
        rows = [r for r in ran if (r["name"], r["jaw_nm"] or 2.94, r["pace"]) == key]
        table.append(dict(mug=key[0], jaw_nm=key[1], pace=key[2], layouts=len(rows), done=sum(r["good"] for r in rows), seconds=statistics.median(r["seconds"] for r in rows), hard=sum(r["peak_n"] > 10 for r in rows),
                          waves=sum(r["rise_mm"] > g.RISE_MM for r in rows), quick_touch=sum(r["touch_mm_s"] > g.TOUCH_MM_S for r in rows), inside=sum(r["inside"] for r in rows)))
        print(table[-1])
    places = sorted({r["place"] for r in said})
    tilts = {str(t): sum(possible([r for r in said if r["place"] == p], t) for p in places) for t in (2, 2.5, 3, 4, 5)}
    print("hot coffee: places refused", len(places), "a way is left there with this limit of tilt:", tilts, "%.0f s" % (time.time() - begin))
    OUT.write_text(json.dumps(dict(pace_and_squeeze=table, hot_places=len(places), hot_ways_left_by_tilt=tilts, runs=ran, previews=said), ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
