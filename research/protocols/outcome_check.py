"""Does a "failed" run really end badly? The same runs, judged by how they end.

Until now a run failed the moment the mug touched anything but the jaws and the bed of the tray, however lightly. Papers judge the
end: upright and near the goal (Ko et al. 2025, arXiv 2504.19502: upright, less than 5 cm off; LIBERO's mug on a plate: within 30 mm).
Here the go-ahead is unchanged and strict. In the real run a held mug may brush the tray or the robot's own camera box; the arm
touching anything itself still ends the run. Written before the first run:
  a good end = on the tray, released, inside its walls, tilted less than 5 degrees, at most 30 mm from the aimed place.
  a hard bump = more than 10 N (about 1 kg) at any moment; counted apart, because a real mug or arm may suffer although it ends well.
Pass mark, as before: at most 10 % of the go-aheads end badly, at least 80 % of all layouts end well. Simulation only.
`python -m research.protocols.outcome_check MM DEG [high]`   high: only the high grip
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from first_robots import mug
from research.protocols import cup_types as ct
from research.protocols import grasp_finder as gf
from research.protocols.real_mug import RealMug, spare_core
from research.protocols.real_mug_trust import SMALL_GRASP, layouts

OUT = Path("research/reports/20261231-outcome-check.json")
SEED, HARD_N, TILT_DEG, OFF_MM = 2026123110, 10., 5., 30.
# 31 December, measured by the owner: 78 mm wide at mouth and foot, 87 high, handle 40 out, its lowest point 10 mm above the table.
SMALL = RealMug(radius=.039, height=.087, wall=.004, reach=.074, bar=(.005, .0075), bar_half_height=.031, bar_center=.041)
HIGH_GRASP = dict(SMALL_GRASP, z_m=.073)      # chosen on seed 2026123111 (12 grips, 36 layouts each): held above its middle the mug leans less
FINAL = 2026123112                             # fresh layouts for the last comparison: old grip and high grip, present error and no correction at all
STRICT = mug.contacts
BUMPS = None                      # while a real run is judged by its end: list of (what, force N)


def split(blocked):
    """Contacts that end the run, and brushes of the held mug against the tray or the camera box."""
    stop, brush = [], []
    for row in blocked:
        names = [str(row[0]), str(row[1])]
        mine = names[0].startswith(("body_", "handle_"))
        other = names[1]
        (brush if mine and other.startswith(("tray_", "camera_box")) else stop).append(row)
    return stop, brush


def contacts(model, data, part):
    out = STRICT(model, data, part)
    if BUMPS is None or not out["forbidden_penetrations"]:
        return out
    stop, brush = split(out["forbidden_penetrations"])
    if brush and data.time > 0:
        import mujoco

        total, force = 0., np.zeros(6)
        for i, c in enumerate(data.contact):
            a, b = model.geom(int(c.geom1)).name, model.geom(int(c.geom2)).name
            if any({a, b} == {str(r[0]), str(r[1])} for r in brush):
                mujoco.mj_contactForce(model, data, i, force)
                total += float(np.linalg.norm(force[:3]))
        BUMPS.append((brush[0][0].rsplit("_", 1)[0] + " / " + brush[0][1], total))
    return {**out, "forbidden_penetrations": stop}


mug.contacts = contacts


def one(job, watch=None):
    """Strict go-ahead, then the true run judged by its end. Returns a row. `watch` sees every step of the true run."""
    global BUMPS
    from first_robots.mug_session import Plan, placed
    from research.protocols.turn_advice_check import TRAY

    cup, grasp, (x, y, yaw, e) = job
    BUMPS = None
    s = ct.session_for(cup, yaw, {"body": grasp})
    plan = Plan(0, (yaw + e[2]) % 360, "托盘", "杯身", ((x + e[0]) / 1000, (y + e[1]) / 1000), TRAY, None, TRAY[0])
    if not placed(s.simulate(plan)[1], plan.part):
        return dict(ahead=False)
    return ending(s, plan, (x, y, yaw), watch)


def ending(s, plan, true, watch=None, aim=None):
    """Run `plan` with the mug really at `true` (mm, degrees) and judge the end. The caller has already previewed it.
    `aim`: where the mug was meant to come to stand, m, if not the middle of the tray."""
    global BUMPS
    from research.protocols.turn_advice_check import TRAY

    x, y, yaw = true
    s.config["fixture"]["source_xy_m"], s.yaw, s.tray.xy_m = [x / 1000, y / 1000], yaw % 360, TRAY
    seen = {}

    def on_step(model, data, phase):
        if watch:
            watch(model, data, phase)
        if BUMPS and "first" not in seen:
            seen["first"] = phase
        top = BUMPS[-1][1] if BUMPS else 0.
        if top > seen.get("top", 0.):
            seen.update(top=top, when=phase, tilt_then=math.degrees(math.acos(min(1., float(data.body("task_cylinder").xmat[8])))))
        seen.update(most=max(seen.get("most", 0.), math.degrees(math.acos(min(1., float(data.body("task_cylinder").xmat[8]))))) , tilt=math.degrees(math.acos(min(1., float(data.body("task_cylinder").xmat[8])))), z=float(data.body("task_cylinder").xpos[2]),
                    yaw=math.degrees(math.atan2(data.body("task_cylinder").xmat[3], data.body("task_cylinder").xmat[0])) % 360)

    s.on_step, BUMPS = on_step, []
    try:
        report = s.simulate(plan, execute=True)[1]
    finally:
        bumps, BUMPS = BUMPS, None
    off = 1000 * float(np.hypot(*(np.array(report["final_cylinder_center_world_m"][:2]) - (TRAY if aim is None else aim))))
    peak = max(bumps, key=lambda b: b[1]) if bumps else ("", 0.)
    end = bool(report["completed"] and report["released_on_support"] and report["region_b_contains_cylinder"] and seen["tilt"] < TILT_DEG and off <= OFF_MM)
    return dict(ahead=True, good=end, strict=bool(end and not bumps), reason=report["reason"], tilt=round(seen["tilt"], 1), off_mm=round(off, 1), peak_n=round(peak[1], 1), what=peak[0], when=seen.get("when", ""), most_tilt=round(seen["most"], 1), pose=resting(report, seen))


def resting(report, seen):
    """Where the mug is at the end, in mm, and which way its handle points."""
    x, y = report["final_cylinder_center_world_m"][:2]
    return 1000 * x, 1000 * y, seen["yaw"]


def summary(rows):
    go = [r for r in rows if r["ahead"]]
    good = [r for r in go if r["good"]]
    pick = lambda k, q: round(float(np.percentile([r[k] for r in good], q)), 1) if good else None
    return dict(layouts=len(rows), ahead=len(go), strict_failed=sum(not r["strict"] for r in go), ended_well=len(good), ended_badly=len(go) - len(good),
                well_but_hard_bump=sum(r["peak_n"] > HARD_N for r in good), off_mm_median_max=[pick("off_mm", 50), pick("off_mm", 100)], tilt_max=pick("tilt", 100),
                lean_median_max=[round(float(np.median([r["most_tilt"] for r in go])), 1), max(r["most_tilt"] for r in go)] if go else None,
                bad=dict(Counter(r["reason"] for r in go if not r["good"])), bumps=dict(Counter(r["what"] for r in go if r["what"])),
                peak_n=sorted(r["peak_n"] for r in go if r["peak_n"])[-12:])


if __name__ == "__main__":
    spare_core()
    begin, mm, deg = time.time(), float(sys.argv[1]), float(sys.argv[2])
    out = {}
    with ProcessPoolExecutor(18) as pool:
        for name, grasp in (("old grip", SMALL_GRASP), ("high grip", HIGH_GRASP))[1 if "high" in sys.argv else 0:]:
            out[name] = summary(list(pool.map(one, [(SMALL, grasp, r) for r in layouts(FINAL, 100, mm, deg)], chunksize=1)))
            print(mm, deg, name, json.dumps(out[name], ensure_ascii=False), "%.0f s" % (time.time() - begin), flush=True)
    old = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    OUT.write_text(json.dumps({**old, "high_grasp": HIGH_GRASP, "final_seed": FINAL, f"final {mm} mm, {deg} deg": out}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
