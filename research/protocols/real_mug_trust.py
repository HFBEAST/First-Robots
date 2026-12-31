"""Does "can do" still hold for the owner's wide mug when its place is as wrong as in the real pictures?

Written before the run. Place error: 3 mm per axis (typical total 4 mm, one in twenty over 7), heading 3 degrees; against an
independent colour measurement the two unseen pictures were 2.5 and 5.2 mm off. The tray is taken as exact, it has not been photographed yet.
Four grasps are compared on one set of layouts, the best is then tested on new ones. The bar is the one of the earlier new-cup round:
failures after "can do" at most 10 %, finished at least 80 %. Expected: worse than that, the jaws have only a few mm to spare on each side.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import sys
import time

from research.protocols import cup_types as ct
from research.protocols import grasp_finder as gf
from research.protocols.real_mug import RealMug, spare_core

OUT = Path(__file__).resolve().parents[2] / "research/reports/20261230-real-mug-trust.json"
STYLES = [dict(xy_offset_m=[x, y], z_m=.085, close_rad=gf.CLOSE_RAD, open_rad=1.7, travel_z_m=.160) for x, y in ((-.008, .030), (0, .030), (0, .035), (-.004, .0325))]
CHOOSE, TEST, LAST = 2026123001, 2026123002, 2026123003
CENTRED = dict(STYLES[3], land_shift_m=[-.015, -.004])  # Added after the first test: closing pushes the mug 15 mm along, so it landed off the middle of the tray.


# The owner's second mug, 78 mm wide, 87 high, handle 40 out. Handle shape and mass are assumed until it has been photographed.
SMALL = RealMug(radius=.039, height=.087, wall=.004, reach=.074, bar=(.005, .0075), bar_half_height=.028, bar_center=.045)
SMALL_GRASP = dict(xy_offset_m=[-.004, .026], z_m=.055, close_rad=gf.CLOSE_RAD, open_rad=1.35, travel_z_m=.160, land_shift_m=[-.013, -.005])  # Middle of the range that works; landing measured on seed 2026123105.
SMALL_TEST = 2026123106
SMALL_ERRORS = 2026123108  # 31 December, first real picture: place 2.2 mm per axis after the fixed correction, heading perhaps 7 degrees.


def layouts(seed, count, mm=3., deg=3.):
    rng, rows = random.Random(seed), []
    while len(rows) < count:
        x, y, yaw = rng.uniform(330, 380), rng.uniform(20, 70), rng.uniform(-60, 60)
        e = (rng.gauss(0, 1) * mm, rng.gauss(0, 1) * mm, rng.gauss(0, 1) * deg, 0., 0.)
        if ct.gap_mm(RealMug(), x, y, yaw) > 2:
            rows.append((x, y, yaw % 360, e))
    return rows


# Program minus colour picture, mm, in the frame of the sheet of paper, and the handle direction there: the two unseen real pictures.
PHOTOS = {"new place": (1.4, 2.1, -176.6), "pushed": (3.5, 3.8, 171.7)}


def from_photo(name, count_):
    """The real picture seen from many places the simulated arm could stand at; its real error turns along. Heading error unknown, taken as 0."""
    ex, ey, sheet = PHOTOS[name]
    rows = []
    for x, y, yaw, _ in layouts(LAST + 1, count_):
        a = math.radians(yaw - sheet)
        rows.append((x, y, yaw, (ex * math.cos(a) - ey * math.sin(a), ex * math.sin(a) + ey * math.cos(a), 0., 0., 0.)))
    return rows


def count(got):
    got = list(got)
    v, why = [g[0] for g in got], {}
    for g in got:
        if g[0] != 1:
            why[("failed " if g[0] < 0 else "refused ") + g[1]] = why.get(("failed " if g[0] < 0 else "refused ") + g[1], 0) + 1
    return dict(finished=v.count(1), failed=v.count(-1), refused=v.count(0), reasons=why)


if __name__ == "__main__":
    spare_core()
    begin, cup, mode = time.time(), RealMug(), sys.argv[1]
    with ProcessPoolExecutor(18) as pool:
        run = lambda c, s, rows: count(pool.map(gf.attempt, [(c, "body", s, r) for r in rows], chunksize=1))
        if mode == "main":
            first = layouts(CHOOSE, 50)
            choice = [run(cup, s, first) for s in STYLES]
            best = max(range(4), key=lambda k: choice[k]["finished"] - choice[k]["failed"])
            rows = layouts(TEST, 100)
            new = dict(cup=cup.row(), styles=STYLES, choose=choice, best=best,
                       test={"exact place": run(cup, STYLES[best], [(*r[:3], (0, 0, 0, 0, 0)) for r in rows]), "real error": run(cup, STYLES[best], rows)})
        elif mode == "last":  # One final test on layouts nobody has looked at, with the landing place corrected.
            rows = layouts(LAST, 100)
            new = dict(last_style=CENTRED, last={"exact place": run(cup, CENTRED, [(*r[:3], (0, 0, 0, 0, 0)) for r in rows]), "half the error": run(cup, CENTRED, layouts(LAST, 100, 1.5, 1.5)), "real error": run(cup, CENTRED, rows)})
        elif mode == "small":  # Same bar as before: failures at most 10 %, finished at least 80 %. Expected: finished about 85, failures near 10 %.
            rows = layouts(SMALL_TEST, 100)
            new = dict(small_cup=SMALL.row(), small_style=SMALL_GRASP, small={"exact place": run(SMALL, SMALL_GRASP, [(*r[:3], (0, 0, 0, 0, 0)) for r in rows]),
                "half the error": run(SMALL, SMALL_GRASP, layouts(SMALL_TEST, 100, 1.5, 1.5)), "real error": run(SMALL, SMALL_GRASP, rows)})
        elif mode == "small-errors":  # Which of the two errors matters? Same bar.
            new = dict(small_errors={f"{mm} mm, {deg} deg": run(SMALL, SMALL_GRASP, layouts(SMALL_ERRORS, 100, mm, deg)) for mm, deg in ((2.2, 7.), (2.2, 1.5), (0.5, 7.))})
        elif mode == "photos":
            new = dict(photos={k: run(cup, CENTRED, from_photo(k, 60)) for k in PHOTOS})
        else:  # Added after the main run failed its bar: is it the mug or the camera?
            old = json.loads(OUT.read_text(encoding="utf-8"))
            small, grasp = ct.REFERENCE, gf.scaled(ct.REFERENCE)["body"]
            new = dict(compare={"wide mug, half the error": run(cup, STYLES[old["best"]], layouts(TEST, 100, 1.5, 1.5)),
                                "70 mm mug, exact place": run(small, grasp, [(*r[:3], (0, 0, 0, 0, 0)) for r in layouts(TEST, 100)]),
                                "70 mm mug, real error": run(small, grasp, layouts(TEST, 100))})
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    OUT.write_text(json.dumps({**old, **new}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for k, r in {**new.get("test", {}), **new.get("compare", {}), **new.get("last", {}), **new.get("photos", {}), **new.get("small", {}), **new.get("small_errors", {})}.items():
        print(k, json.dumps(r), flush=True)
    print("%.0f s" % (time.time() - begin))
