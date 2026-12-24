"""Side check after new_cups_check: is the 0 of 240 real? Same `fixed` arm on the reference mug, then why previews refuse on the new mugs."""
import json, random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from research.protocols import cup_types as ct, new_cups_check as nc

def why(job):
    from first_robots.mug_session import Plan, placed
    from research.protocols.turn_advice_check import TRAY
    cup, part, yaw, close, dy = job
    grasp = None
    if close is not None or dy is not None:
        import copy
        base = json.load(open("config/sim_mug.json", encoding="utf8"))["fixture"]
        grasp = {p: dict(base[p]) for p in ("body", "handle")}
        if close is not None: grasp["body"]["close_rad"] = close
        if dy is not None: grasp["body"]["xy_offset_m"] = [0, dy]
    s = ct.session_for(cup, yaw, grasp)
    r = s.simulate(Plan(0, float(yaw), "托盘", part, (.355, .01), TRAY, None, TRAY[0]))[1]
    return "OK" if placed(r, part) else r["reason"]

if __name__ == "__main__":
    rng = random.Random(nc.SEED); cups = [ct.draw(rng) for _ in range(nc.CUPS)]
    w = dict(fixed=(None, ("杯把", "杯身"), (45, 180)))
    with ProcessPoolExecutor(20) as pool:
        rows = list(pool.map(nc.run, [(ct.REFERENCE, w, dict(r, seed=990000 + r["seed"])) for r in nc.layouts(ct.REFERENCE, 60)]))
        nc.ARMS = ("fixed",)
        print("reference mug, console as it is:", {k: v for k, v in nc.tally(rows, "fixed").items() if k != "reasons"})
        for k, cup in enumerate(cups):
            for label, close, dy in (("as is", None, None), ("jaw deeper only", -.1, None)):
                jobs = [(cup, "杯身", y, close, dy) for y in (0, 15, 30, 45)] + [(cup, "杯把", y, close, dy) for y in (175, 185)] * (label == "as is")
                print(k, "R%.1f H%.0f" % (cup.radius * 1000, cup.height * 1000), label, dict(Counter(pool.map(why, jobs))))
