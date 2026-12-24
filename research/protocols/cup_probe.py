"""Pilot, not evidence: the reference cup must behave as the product's, and which sizes the gripper can handle at all."""
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from dataclasses import replace
import sys

import numpy as np


def run(job):
    from first_robots.mug_session import Plan, placed
    from research.protocols import cup_types as ct
    from research.protocols.turn_advice_check import TRAY

    cup, part, yaw, (dx, dy), z, close = job
    name = {"杯身": "body", "杯把": "handle"}[part]
    session = ct.session_for(cup, yaw, {name: dict(xy_offset_m=[dx / 1000, dy / 1000], z_m=z, close_rad=close)})
    report = session.simulate(Plan(0, float(yaw), "托盘", part, (.355, .01), TRAY, None, TRAY[0]))[1]
    return bool(placed(report, part)), report["reason"]


if __name__ == "__main__":
    from research.protocols.cup_types import REFERENCE as R

    jobs = []
    for r in (.024, .028, .032, .035, .038, .042):
        for h in (.08, .11):
            for close in (.15, .7):
                for yaw in (25,):
                    for dy in (11, 15, 19, 23):
                        jobs.append((replace(R, radius=r, height=h, reach=r + .032, bar_half_height=.42 * h), "杯身", yaw, (2, dy), .68 * h, close))
    for depth, width in ((.005, .006), (.005, .012), (.009, .006), (.009, .014)):
        for h in (.08, .11):
            for dy in (-6, 0, 6):
                jobs.append((replace(R, height=h, bar=(depth, width), bar_half_height=.40 * h), "杯把", 180, (0, dy), .73 * h, .15))
    with ProcessPoolExecutor(20) as pool:
        got = defaultdict(list)
        for job, (ok, why) in zip(jobs, pool.map(run, jobs)):
            c, part = job[0], job[1]
            got[("body", c.radius, c.height, job[5]) if part == "杯身" else ("handle", c.bar, c.height)].append((job[3][1], "OK" if ok else why))
    for k, v in got.items():
        print(k, v)
