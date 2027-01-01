"""Where each push takes the big mug, and how many goes it is from there until it can be lifted.

The arm could turn the big mug but not move it (research/reports/20270101-steel.md): in 97 of 120 runs a person was asked. A mug was too near, too
far, or it had rolled against the tray, because each sweep that brings the handle round also takes the mug 25 mm towards the tray. Tried on
2 January 2027 in short runs: pushed low from the front it slides 50 to 75 mm away from the arm; pushed from the tray's side 55 mm to the left, even
with 24 mm between mug and tray; neither leans it more than 3 degrees. Pulled by its round side from behind: the hand does not get there. Pulled by
the handle: works from far away when the handle is on the arm's side, and a miss leaves the mug standing.

So that the arm need not try every order of these, a table says what each push does (`measure`, simulated at three distances, light and heavy) and
from where the hand gets to it (`reach`). `goes` counts back from the places where the mug can be lifted: the value of a place is the number of goes
from there. The steel mug's program then tries only the few pushes that lead on, in its previews as before; the table decides nothing by itself.

Nothing of this is new: pushing at one point turns and moves a thing as Mason (1986) and Lynch and Mason (1996) describe; a table of what the arm
reaches is Zacharias et al. (2007); counting back is Bellman's. New here is only that it is put together for the handle of a mug.

`python -m research.protocols.mug_moves measure`, then `room`, `reach` and `count`, writes mug_moves.json.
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
FAR_MM, OUT_DEG, SIDE_DEG = np.arange(230, 396, 15), np.arange(0, 53, 4), np.arange(-180, 180, 5)
MOST = 20.                                                    # goes: there is no way
R, OUT, SIDE = np.arange(225., 396, 10), np.arange(-2., 51, 4), np.arange(-180., 180, 10)      # the places counted back from: mm, degrees, degrees
TURN, DRAG, WRONG = 1.3, 1.6, 1.5                             # goes that a turn and a pull by the handle take, misses counted in; so many more with the handle on the right, where the jaws may push it over
GAPS = (22, 35, 50, 70, 95)                                   # mm between mug and tray: tried for each push, because the hand or its camera may meet the tray


def lift(r):
    """Goes that a lift takes at this distance, by the 288 lifts of the two finished checks: it misses 1 in 5 from 280 to 330 mm, 1 in 3 farther away and
    2 in 3 nearer."""
    return 1 + .4 * (r > 328) + .8 * (r < 280)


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


def pushed(push, r, out, side, on="does"):
    """Where this push takes the mug, by the table: on the average, or on a "slippery" or a "rough" one."""
    away, left, by = push[on]
    by, new = np.asarray(by), r + away
    swing = np.degrees(left / new)
    return new, out + swing, side + by - swing


def after(values, push, r, out, side):
    """The goes missing after this push, on the average of a slippery and a rough table and of the handle seen 7 degrees wrong one way or the other.
    Without this the count leads through places where the handle is soon in the way of the fingers, and there it was stuck."""
    ends = [pushed(push, r, out, side, on) for on in ("slippery", "rough")]
    return sum(between(values, a, b, c + wrong) for a, b, c in ends for wrong in (-7, 7)) / 4


def fits(push, r, side):
    kinds = np.array([[c == "x" for c in line] for line in push["fits"]])
    return kinds[near(FAR_MM, r), near(SIDE_DEG, (np.asarray(side) + 180) % 360 - 180)]


@lru_cache(1)
def pushes():
    rows = json.loads(TABLE.read_text(encoding="utf-8"))["pushes"] if TABLE.exists() else []
    return [p for p in rows if "fits" in p and "room" in p]                                # none while it is being measured


@lru_cache(1)
def values():
    return np.array(json.loads(TABLE.read_text(encoding="utf-8")).get("values", [[[MOST] * len(SIDE)] * len(OUT)] * len(R)))


def count(table):
    """Goes until the mug is lifted, from every place of the grid: counted back from there, each time the best next move."""
    from research.protocols import steel as s

    r, out, side = np.meshgrid(R, OUT, SIDE, indexing="ij")
    aside = abs(side - s.SIDE)
    v = np.where((r >= s.NEAR - 15) & (r <= s.FAR + 5) & (aside <= 18), lift(r), np.where((r >= s.NEAR - 20) & (r <= s.FAR + 15) & (aside <= 23), 1.9, MOST))
    arm = (side >= s.SIDE) | (side <= -120)                    # the handle on the arm's side: there the jaws hold it from above
    wrong = WRONG * (side < 0)
    turn = np.where(arm & (r >= s.NEAR - 15) & (r <= s.FAR + 5), TURN + wrong + 1, MOST)
    left = (s.SIDE - side + 180) % 360 - 180
    drags = arm & (r > s.FAR + 5), (np.maximum(r - 40, 310), out, side + np.clip(left, -30, 30))
    steps = []
    for p in table["pushes"]:
        new = pushed(p, r, out, side)
        steps.append((fits(p, r, side) & allowed(*new[:2], s.TRAY_MM) & allowed(r, out, p["room"] - 4), p))
    v = np.minimum(v, turn)
    for _ in range(30):
        new = np.minimum(v, np.where(drags[0], DRAG + wrong + between(v, *drags[1]), MOST))
        for ok, p in steps:
            new = np.minimum(new, np.where(ok, 1 + after(v, p, r, out, side), MOST))
        if np.abs(new - v).max() < .01:
            break
        v = new
    table["values"] = np.round(v, 1).tolist()
    print("from %.0f %% of the places within reach it can be lifted in at most six goes" % (100 * (v[allowed(r, out, s.TRAY_MM)] <= 6).mean()))


def does(way):
    """What the table says of this push: mm away from the arm, mm to the left, degrees to the left."""
    return next(p["does"] for p in pushes() if all(way[k] == v for k, v in p["way"].items()))


def goes(pose):
    """About how many goes it is from here until the mug is lifted, this one counted in."""
    from research.protocols import steel as s

    return float(lift(s.polar(pose)[0])) if s.liftable(pose) else float(between(values(), *map(np.float64, s.polar(pose))))


def onward(pose, least=.1, most=10):
    """The pushes that lead on from here by the table, the best first."""
    from research.protocols import steel as s

    here, now, found = s.polar(pose), goes(pose), []
    for p in pushes():
        new = pushed(p, *here)
        if fits(p, here[0], here[2]) and allowed(*new[:2], s.TRAY_MM) and allowed(*here[:2], p["room"] - 4):
            found.append((float(after(values(), p, *map(np.float64, here))), p["way"]))
    return [w for v, w in sorted(found, key=lambda f: f[0])[:most] if v < now - least]


def ways():
    """(side, begin, far, press, pitch, roll, z) of the pushes: those of steel.SWEEPS and the new ones, away from the arm and away from the tray."""
    from research.protocols import steel as s

    found = s.rolls(None)
    for side, rolls in ((1, (31,)), (-1, (155, -124))):
        for begin, far, presses in ((-25, 80, (5, 30, 55)), (-25, 50, (5, 30, 55)), (-20, 40, (40, 70)), (0, 1, (40, 70)), (12, -40, (65, 85)), (12, -70, (65, 85))):
            if side < 0 or begin == -25 or far < 0:
                found += [dict(found[0], side=side, begin=begin, far=far, press=p, pitch=pitch, roll=roll, z=z) for p in presses for pitch in (50, 38) for roll in rolls for z in ((25, 42) if side < 0 else (25,))]
    return found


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
    if row["why"] not in ("", "not turned"):
        return None
    a, b = s.polar(pose), s.polar(row["pose"])
    return b[0] - a[0], a[0] * math.radians(b[1] - a[1]), row["by"], row["tilt"], row["peak_n"]


def reached(job):
    """From which handle directions the hand gets beside the mug at this distance. Where it gets there from none of five, the others are not tried."""
    from research.protocols import steel as s

    way, r = job
    fits = lambda side: s.routed(way, at(r, 24, int(side))) is not None
    return "".join("x" if fits(side) else "." for side in SIDE_DEG) if any(map(fits, (-150, -90, 0, 90, 180))) else "." * len(SIDE_DEG)


def measure(table):
    """Every push at three distances, the handle out of the way, light and heavy. Kept: gentle ones that do something."""
    some = ways()
    jobs = [(w, at(r, 24, 20 if w["side"] * w["far"] > 0 or w["far"] > 0 else 180), physics) for w in some for r in (255, 315, 370) for physics in ((.5, 1.), (1.5, 2.95))]
    with ProcessPoolExecutor(18) as pool:
        rows = list(pool.map(moved, jobs, chunksize=2))
    good = []
    for k, way in enumerate(some):
        x = [r for r in rows[6 * k:6 * k + 6] if r]
        mean = lambda rows: [round(float(np.mean([r[i] for r in rows])), 1) for i in range(3)] if rows else [0, 0, 0]
        does, each = mean(x), [mean([r for r in rows[6 * k + j:6 * k + 6:2] if r] or x) for j in (0, 1)]
        if len(x) >= 2 and max(r[3] for r in x) < 5 and max(r[4] for r in x) <= 10 and (math.hypot(*does[:2]) > 30 or abs(does[2]) > 25):
            good.append(dict(way=way, does=does, slippery=each[0], rough=each[1], leans=round(max(r[3] for r in x), 1)))
    table.update(pushes=good)
    print(len(some), "tried", len(good), "gentle")


def room(table):
    """How near the tray each push may begin: the hand, or the camera on it, may meet the wall of the tray. Then, of pushes that begin at the same
    place, do the same and get as near the tray, only one is kept."""
    jobs = [(p["way"], beside(gap, 350 if p["way"]["begin"] == 12 else 310), (1.5, 2.95)) for p in table["pushes"] for gap in GAPS]
    with ProcessPoolExecutor(18) as pool:
        rows = list(pool.map(moved, jobs, chunksize=1))
    fine = [bool(r and r[3] < 5 and r[4] <= 10) for r in rows]
    for k, p in enumerate(table["pushes"]):
        p["room"] = next((g for i, g in enumerate(GAPS) if all(fine[k * len(GAPS) + i:(k + 1) * len(GAPS)])), 999)
    kept = []
    for p in sorted(table["pushes"], key=lambda p: (p["room"], p["leans"] - math.hypot(*p["does"]) / 100)):
        if p["room"] < 999 and all(math.dist(p["does"], k["does"]) > 10 for k in kept if k["way"]["begin"] == p["way"]["begin"]):
            kept.append(p)
    print(len(table["pushes"]), "gentle", len(kept), "kept")
    table.update(pushes=kept)


def reach(table):
    jobs = [(p["way"], int(r)) for p in table["pushes"] for r in FAR_MM]
    with ProcessPoolExecutor(18) as pool:
        rows = list(pool.map(reached, jobs))
    for k, p in enumerate(table["pushes"]):
        p["fits"] = rows[k * len(FAR_MM):(k + 1) * len(FAR_MM)]


if __name__ == "__main__":
    begin, table = time.time(), json.loads(TABLE.read_text(encoding="utf-8")) if TABLE.exists() else {}
    dict(measure=measure, room=room, reach=reach, count=count)[sys.argv[1]](table)
    TABLE.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: " + ("[\n" + ",\n".join(map(json.dumps, v)) + "\n]") for k, v in table.items()) + "\n}\n", encoding="utf-8", newline="\n")
    print("%.0f s" % (time.time() - begin))
