"""Where each push takes the big mug, and how many goes it is from there until it can be lifted.

The owner asked on 2 January 2027 why the big mug should need many goes: the right distance, the right angle, then lift, at most three or four. They
were right. The first table knew 31 short sweeps and pushes, none longer than 85 mm, measured at three distances and never nearer to the tray than 22 mm,
and it let the mug be lifted only with the handle on the left and up to 340 mm; where it said "no way" (MOST) the report read it as "too many goes".
This one knows strokes of 30 to 160 mm beside the middle of the mug, 60 mm above the table, at every 15 mm from 215 to 440 mm and from 3 mm beside the tray.

So that the arm need not try every order of these, the table says from where the hand gets to each push (`reach`), how near the tray it may begin
(`room`) and what it does to the mug, slippery and light or rough and heavy, for twelve directions of the handle (`effect`). `goes` counts back from
the places where the mug can be lifted: the value of a place is the number of goes from there. The steel mug's program then tries only the few
pushes that lead on, in its previews as before; the table decides nothing by itself. `count` also says what share of all places within reach needs at
most one, two, three goes: if that is less than a person would need, the table knows too few moves.

Nothing of this is new: pushing at one point turns and moves a thing as Mason (1986) and Lynch and Mason (1996) describe; a table of what the arm
reaches is Zacharias et al. (2007); counting back is Bellman's. New here is only that it is put together for the handle of a mug.

`python -m research.protocols.mug_moves measure reach room effect count` writes mug_moves.json anew; nine minutes.
"""

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

TABLE = Path(__file__).with_suffix(".json")
FAR_MM, SIDE_DEG, TURNED = np.arange(215, 441, 15), np.arange(-180, 180, 10), np.arange(-180, 180, 30)      # where the hand is tried beside the mug; the handle directions for which the effect is measured
MOST = 20.                                                    # goes: there is no way
R, OUT, SIDE = np.arange(205., 456, 10), np.arange(-6., 55, 4), np.arange(-180., 180, 10)      # the places counted back from: mm, degrees, degrees
GAPS = (3, 10, 22, 35, 50, 70, 95, 120)                       # mm between mug and tray: tried for each push, because the hand or its camera may meet the tray
FULL_MM = 365                                                 # from farther away only a light mug can be carried: it is drawn nearer first


def lift(r):
    """Goes that a lift takes at this distance: one in ten misses, and from far away the mug is drawn nearer first."""
    return 1.1 + 1. * (r > FULL_MM)


def near(grid, x):
    return np.abs(np.asarray(x, float)[..., None] - grid).argmin(-1)


def between(values, r, out, side):
    """The value at places between those of the grid; round the circle for the handle. Off the grid there is no way."""
    total, parts = 0., []
    for grid, x in ((R, r), (OUT, out), (SIDE, (np.asarray(side) + 180) % 360 - 180)):
        k = np.floor((x - grid[0]) / (grid[1] - grid[0])).astype(int)
        f = (x - grid[0]) / (grid[1] - grid[0]) - k
        parts.append(((k, 1 - f), (k + 1, f)))
    inside = (r >= R[0]) & (r <= R[-1]) & (out >= OUT[0]) & (out <= OUT[-1])
    for i, a in parts[0]:
        for j, b in parts[1]:
            for k, c in parts[2]:
                total = total + a * b * c * values[np.clip(i, 0, len(R) - 1), np.clip(j, 0, len(OUT) - 1), k % len(SIDE)]
    return np.where(inside, total, MOST)


def allowed(r, out, room):
    """Whether the mug may stand there: on the paper, and so far from the tray."""
    from research.protocols import real_mug_chain as chain
    from research.protocols import steel as s

    x, y, _ = at(0, 0, 0)[0] + r * np.cos(np.radians(out)), r * np.sin(np.radians(out)), 0
    (x0, x1, y0, y1), gap = chain.PAPER, [np.maximum(abs(p - 1000 * c) - h, 0) for p, c, h in zip((x, y), chain.TRAY, s.TRAY_HALF)]
    return (x > x0 - 15) & (x < x1 + 15) & (y > y0 - 15) & (y < y1 + 15) & (np.hypot(*gap) - 47.5 > room)


def pushed(push, r, out, side, on):
    """Where this push takes the mug, by the table, on a "slippery" or a "rough" one. Where it was not gentle it leads off the grid: no way."""
    rows = np.array([row or [999, 0, 0] for row in push[on]], float)[near(TURNED, (np.asarray(side, float) + 195) % 360 - 195)]
    away, left, by = rows[..., 0], rows[..., 1], rows[..., 2]
    new = r + away
    swing = np.degrees(left / new)
    return new, out + swing, side + by - swing


def after(values, push, r, out, side):
    """The goes missing after this push, on the average of a slippery and a rough table and of the handle seen 7 degrees wrong one way or the other.
    Without this the count leads through places where the handle is soon in the way of the fingers, and there it was stuck."""
    ends = [pushed(push, r, out, side, on) for on in ("slippery", "rough")]
    return sum(between(values, a, b, c + wrong) for a, b, c in ends for wrong in (-7, 7)) / 4


def stays(push, r, out, side):
    """Whether it stays on the paper and clear of the tray, as slippery or as rough as the table may be."""
    return np.logical_and.reduce([allowed(*pushed(push, r, out, side, on)[:2], 8) for on in ("slippery", "rough")])


def fits(push, r, side):
    kinds = np.array([[c == "x" for c in line] for line in push["fits"]])
    return kinds[near(FAR_MM, r), near(SIDE_DEG, (np.asarray(side) + 180) % 360 - 180)]


@lru_cache(1)
def pushes():
    rows = json.loads(TABLE.read_text(encoding="utf-8"))["pushes"] if TABLE.exists() else []
    return [p for p in rows if "slippery" in p and "room" in p]                            # none while it is being measured


@lru_cache(1)
def values():
    return np.array(json.loads(TABLE.read_text(encoding="utf-8")).get("values", [[[MOST] * len(SIDE)] * len(OUT)] * len(R)))


def count(table):
    """Goes until the mug is lifted, from every place of the grid: counted back from there, each time the best next move."""
    from research.protocols import steel as s

    r, out, side = np.meshgrid(R, OUT, SIDE, indexing="ij")
    v = np.where(s.window(r, side, -4), lift(r), np.where(s.window(r, side, 3), lift(r) + .5, MOST))
    steps = [(fits(p, r, side) & allowed(r, out, p["room"] - 4) & stays(p, r, out, side), p) for p in table["pushes"]]
    for _ in range(30):
        new = v
        for ok, p in steps:
            new = np.minimum(new, np.where(ok, 1 + after(v, p, r, out, side), MOST))
        if np.abs(new - v).max() < .01:
            break
        v = new
    table["values"] = np.round(v, 1).tolist()
    here = v[allowed(r, out, 2) & (r <= s.REACH)]
    print("of the places within reach lifted in at most", {n: "%.0f %%" % (100 * (here <= n + .6).mean()) for n in (1, 2, 3, 4, 5, 6)}, "goes")


def does(way, pose):
    """What the table says of this push from here: mm away from the arm, mm to the left, degrees to the left."""
    from research.protocols import steel as s

    push, here = next(p for p in pushes() if all(way[k] == v for k, v in p["way"].items())), s.polar(pose)
    ends = [pushed(push, *here, on) for on in ("slippery", "rough")]
    r, out, side = (float(np.mean(x)) for x in zip(*ends))
    return r - here[0], here[0] * math.radians(out - here[1]), side + out - here[2] - here[1]


def goes(pose):
    """About how many goes it is from here until the mug is lifted, this one counted in."""
    from research.protocols import steel as s

    return float(lift(s.polar(pose)[0])) if s.liftable(pose) else float(between(values(), *map(np.float64, s.polar(pose))))


def onward(pose, least=.1, most=10):
    """The pushes that lead on from here by the table, the best first."""
    from research.protocols import steel as s

    here, now, found = tuple(map(np.float64, s.polar(pose))), goes(pose), []
    for p in pushes():
        if fits(p, here[0], here[2]) and allowed(*here[:2], p["room"] - 4) and stays(p, *here):
            found.append((float(after(values(), p, *here)), p["way"]))
    return [w for v, w in sorted(found, key=lambda f: f[0])[:most] if v < now - least]


def ways():
    """(side, begin, far, press, pitch, roll, z) of the pushes. side: on which side of the mug the fingers come down, 1 left. begin: mm beyond its middle.
    far, press: how far they go on, away from the arm and across."""
    strokes = [(b, f, p) for b in (-25, -15, -5, 5) for f in (-60, -35, -10, 20, 50) for p in (30, 60, 90, 125, 160)] + [(-25, 80, p) for p in (5, 30, 55)]
    return [dict(kind="roll", cup="steel", pitch=pitch, roll=31 if side > 0 else 155, z=60, side=side, begin=b, far=f, press=p) for side in (1, -1) for pitch in (15, 35, 60) for b, f, p in strokes]


def at(r, out, side):
    from research.protocols import gentle as g

    a = math.radians(out)
    return 1000 * g.BASE + r * math.cos(a), r * math.sin(a), (out + side) % 360


def beside(gap, r=310, side=20):
    """A place so far from the tray."""
    from research.protocols import steel as s

    return next(p for p in (at(r, o / 4, side) for o in range(-20, 200)) if s.beside_tray(p) >= gap)


def moved(job):
    """What one push does: mm away from the arm, mm to the left, degrees to the left; how far the mug leans, and the hardest knock."""
    from research.protocols import steel as s

    way, pose, physics = job
    way = s.routed(way, pose)
    if not way:
        return None
    row = s.rolled(way, pose, pose, physics)
    if row["why"] not in ("", "not turned") or row["tilt"] >= 5 or row["peak_n"] > 10:
        return None
    a, b = s.polar(pose), s.polar(row["pose"])
    return [round(float(v), 1) for v in (b[0] - a[0], a[0] * math.radians(b[1] - a[1]), row["by"])]


def reached(job):
    """From which handle directions the hand gets beside the mug at this distance. Where it gets there from none of five, the others are not tried."""
    from research.protocols import steel as s

    way, r = job
    fits = lambda side: s.routed(way, at(r, 24, int(side))) is not None
    return "".join("x" if fits(side) else "." for side in SIDE_DEG) if any(map(fits, (-150, -90, 0, 90, 180))) else "." * len(SIDE_DEG)


def spans(way):
    """At which distances the hand gets beside the mug at all, the handle out of its way."""
    from research.protocols import steel as s

    return [any(s.routed(way, at(int(r), 24, side)) for side in (0, 180)) for r in FAR_MM[::2]]


def measure(table):
    """Every push once, the handle away from the arm and at it. Kept: gentle ones that do something, and of those that do the same only as many as it takes
    to reach all the distances that any of them reaches."""
    some = ways()
    with ProcessPoolExecutor(18) as pool:
        rows = list(pool.map(moved, [(w, at(330, 24, side), (1., 1.8)) for w in some for side in (0, 180)], chunksize=4))
        good = [(w, a) for w, a, b in zip(some, rows[::2], rows[1::2]) if a and b and (math.hypot(*a[:2]) > 30 or abs(a[2]) > 25)]
        reach = np.array(list(pool.map(spans, [w for w, _ in good], chunksize=2)))
    kept = []
    for k in sorted(range(len(good)), key=lambda k: (-reach[k].sum(), -abs(good[k][1][2]))):
        like = [reach[i] for i in kept if good[i][0]["side"] == good[k][0]["side"] and math.dist(good[i][1], good[k][1]) < 25]
        if not like or (reach[k] & ~np.any(like, 0)).any():
            kept.append(k)
    table.update(pushes=[dict(way=good[k][0], does=good[k][1]) for k in kept])
    print(len(some), "tried", len(good), "gentle", len(kept), "kept; reached at", dict(zip(FAR_MM[::2].tolist(), reach[kept].sum(0).tolist())))


def room(table):
    """How near the tray each push may begin: the hand, or the camera on it, may meet the wall of the tray. The smallest gap tried is hardly more than
    nothing, so that a limit found here is one that the tray sets and not one that was never looked behind."""
    jobs = [(p["way"], beside(gap, 330, side), (1.5, 2.95)) for p in table["pushes"] for gap in GAPS for side in (0, 180)]
    with ProcessPoolExecutor(18) as pool:
        rows = list(pool.map(moved, jobs, chunksize=2))
    for k, p in enumerate(table["pushes"]):
        fine = [any(rows[2 * (k * len(GAPS) + i):][:2]) for i in range(len(GAPS))]
        p["room"] = next((g for i, g in enumerate(GAPS) if all(fine[i:])), 999)
    print("may begin this near the tray:", sorted(p["room"] for p in table["pushes"]))


def reach(table):
    jobs = [(p["way"], int(r)) for p in table["pushes"] for r in FAR_MM]
    with ProcessPoolExecutor(18) as pool:
        rows = list(pool.map(reached, jobs))
    for k, p in enumerate(table["pushes"]):
        p["fits"] = rows[k * len(FAR_MM):(k + 1) * len(FAR_MM)]


def effect(table):
    """What each push does with the handle in each of twelve directions, on a slippery table with an empty mug and on a rough one with a full one, on the
    average of the distances at which the hand gets there."""
    jobs = [(k, on, j, p["way"], at(r, 24, int(side)), physics) for k, p in enumerate(table["pushes"]) for j, side in enumerate(TURNED) for r in (255, 330, 400) if fits(p, r, side)
            for on, physics in (("slippery", (.5, 1.)), ("rough", (1.5, 2.95)))]
    with ProcessPoolExecutor(18) as pool:
        rows = list(pool.map(moved, [job[3:] for job in jobs], chunksize=4))
    for k, p in enumerate(table["pushes"]):
        for on in ("slippery", "rough"):
            x = [[row for job, row in zip(jobs, rows) if job[:3] == (k, on, j)] for j in range(len(TURNED))]
            p[on] = [[round(float(v), 1) for v in np.mean(row, 0)] if row and all(row) else None for row in x]
    print(len(jobs), "pushes simulated")


if __name__ == "__main__":
    if "measure" in sys.argv:                                      # from nothing: an old table would be read on the way
        TABLE.write_text("{}", encoding="utf-8")
    begin, table = time.time(), json.loads(TABLE.read_text(encoding="utf-8")) if TABLE.exists() else {}
    for name in sys.argv[1:]:
        dict(measure=measure, room=room, reach=reach, effect=effect, count=count)[name](table)
        TABLE.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: " + ("[\n" + ",\n".join(map(json.dumps, v)) + "\n]") for k, v in table.items()) + "\n}\n", encoding="utf-8", newline="\n")
        print(name, "%.0f s" % (time.time() - begin), flush=True)
