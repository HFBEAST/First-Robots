"""Pilot for the console's shape fit (PD-20261224-28): which simple checks separate good looks from bad ones?

good   the mug and tray as the console allows them, clean depth and noisy depth with cameras about 2 mm and 0.2 degrees off
bad    handle turned away, a mug of another size, tray partly out of view, something lying in the tray, a second object on the table
Prints the spread of each check. The limits written into mug_pose.py are chosen from this and tested on other seeds.
"""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import sys

import numpy as np

TRAY = (.355, -.12)


def capture(row):
    """Depth pairs of one layout, as the two virtual cameras of the console see it."""
    import mujoco
    from first_robots import mug, mug_vision

    task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
    task.update(tray_xy_m=row["tray"], tile=row.get("tile"))
    if row["tray"] is None:
        del task["tray_xy_m"]
    plain = mug.scene
    if row.get("block"):
        def with_block(path, task, yaw, *, scene_spec=None):
            g = scene_spec.worldbody.add_geom()
            g.name, g.type, g.pos, g.size = "block", mujoco.mjtGeom.mjGEOM_BOX, row["block"][:3], row["block"][3:]
            return plain(path, task, yaw, scene_spec=scene_spec)
        mug.scene = with_block
    try:
        return mug_vision.capture_mug_depth(task, [row["xy"][0] / 1000, row["xy"][1] / 1000], row["yaw"])
    finally:
        mug.scene = plain


def shot(row):
    from research.protocols import depth_noise as dn

    pairs = capture(row)
    if row["noisy"]:
        rng = np.random.default_rng([row["seed"], 1])
        pairs = dn.shoot(pairs, rng, 1., 3, dn.draw_calibration(np.random.default_rng([row["seed"], 0]), .002, .2))
    return pairs


def measure(row):
    from first_robots import mug_pose as mp
    from research.protocols import cup_types as ct
    from research.protocols import depth_noise as dn

    out = dict(kind=row["kind"], noisy=row["noisy"], yaw=row["yaw"])
    from first_robots import mug
    plain = mug.scene
    if row.get("cup"):
        mug.scene = ct.scene_for(ct.Cup(**row["cup"]))
    try:
        views = mp.clouds(mp.level_table(shot(row)))
        raised = [p[r] for p, r in views]
        cost, pose = mp.fit_mug(raised)
        out["error"] = dn.error(dict(center_xy_m=pose[:2], yaw=float(np.degrees(pose[2]))), np.array(row["xy"]) / 1000, row["yaw"])
        single = [mp.fit_mug([v], near=pose) for v in raised]
        out["mug_each_mm"] = 1000 * max(s[0] for s in single)
        out["mug_apart_mm"] = 1000 * float(np.linalg.norm(single[0][1][:2] - single[1][1][:2]))
        out["heading_apart"] = abs(float((np.degrees(single[0][1][2] - single[1][1][2]) + 180) % 360 - 180))
        out["handle"] = min(mp.handle_points(v, s[1]) for v, s in zip(raised, single))
        spot = None
        if row["tray"] is not None:
            spot = mp.fit_tray(raised, pose[:2])[1][:2]
            out["tray_error"] = 1000 * float(np.linalg.norm(spot - row["tray"]))
            each = [mp.fit_tray([v], pose[:2]) for v in raised]
            out["tray_each_mm"] = 1000 * max(e[0] for e in each)
            out["tray_apart_mm"] = 1000 * float(np.linalg.norm(each[0][1][:2] - each[1][1][:2]))
            out["side_points"] = min(mp.sides_seen(v, pose[:2], e[1][:2]) for v, e in zip(raised, each))
            top, whole = mp.bed_state(views, pose[:2], spot)
            out["bed_top_mm"], out["bed_seen"] = 1000 * top, int(whole)
        out["other_patches"] = max(mp.other_patches(*v, s[1], None if spot is None else e) for v, s, e in zip(views, single, [x[1][:2] for x in each] if spot is not None else [None] * 2))
    except ValueError as e:
        out["refused"] = str(e)
    finally:
        mug.scene = plain
    return out


def layouts(count, seed):
    from research.protocols.turn_advice_check import gap_mm

    rng, rows = random.Random(seed), []

    def cup(low=-20, high=200):
        while True:
            x, y, yaw = rng.uniform(320, 390), rng.uniform(-30, 30), rng.uniform(low, high) % 360
            if gap_mm(x, y, yaw) > 0:
                return dict(xy=[round(x, 1), round(y, 1)], yaw=round(yaw, 1), tray=TRAY)

    for noisy in (False, True):
        for k in range(count):
            rows.append(dict(cup(), kind="good", noisy=noisy))
            if k % 4 == 0:
                rows.append(dict(cup(), kind="no tray", noisy=noisy) | dict(tray=None))
                rows.append(dict(cup(215, 325), kind="handle hidden", noisy=noisy))
                rows.append(dict(cup(), kind="tray cut off", noisy=noisy) | dict(tray=rng.choice([(.55, -.24), (.21, -.24), (.45, -.24), (.21, -.2)])))
                rows.append(dict(cup(), kind="tile in tray", noisy=noisy, tile=(.355, rng.choice((.004, .008)))))
                rows.append(dict(cup(), kind="other mug", noisy=noisy, cup=dict(radius=rng.choice((.030, .040)))))
                side = rng.uniform(.010, .025)
                rows.append(dict(cup(), kind="block on table", noisy=noisy, block=[rng.uniform(.24, .44), rng.uniform(.13, .18), side, side, side, side]))
                rows.append(dict(cup(), kind="block in tray", noisy=noisy, block=[.355 + rng.uniform(-.05, .05), -.12 + rng.uniform(-.03, .03), .004 + side, side, side, side]))
    return [dict(r, seed=seed + k) for k, r in enumerate(rows)]


if __name__ == "__main__":
    with ProcessPoolExecutor(20) as pool:
        rows = list(pool.map(measure, layouts(int(sys.argv[1]) if len(sys.argv) > 1 else 40, 20261260)))
    groups = defaultdict(list)
    for r in rows:
        groups[r["kind"], r["noisy"]].append(r)
    for (kind, noisy), g in groups.items():
        print(f"\n{kind}{' noisy' if noisy else ''}: {len(g)}, refused already {[r['refused'] for r in g if 'refused' in r][:3]} x{sum('refused' in r for r in g)}, "
              f"wrong heading {sum('error' in r and abs(r['error'][2]) > 10 for r in g)}")
        for name in ("mug_each_mm", "mug_apart_mm", "heading_apart", "handle", "tray_each_mm", "tray_apart_mm", "side_points", "bed_top_mm", "bed_seen", "other_patches", "tray_error"):
            v = sorted(r[name] for r in g if name in r)
            if v:
                print(f"   {name:16s} min {v[0]:8.2f}  mid {v[len(v) // 2]:8.2f}  max {v[-1]:8.2f}")
