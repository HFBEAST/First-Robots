"""Things that only confuse the policy are erased from its pictures instead of being taken off the table.

Same pictures, same policy, same previews as act_check. New here is Wipe: before the policy looks, every thing that the depth cameras
found is painted over with what the simulated table shows there without it. The thing is still on the table, so a preview keeps it as
a solid: what the arm would hit cannot be erased away and has to be named to the person.
Erasing at every look and putting the arm back on top follows CGVD (Song et al. 2026) and BYOVLA (Hancock et al. 2024). They fill in
with a learned inpainting model; here the simulated table is at hand anyway. None of them checks what the arm would still hit.

    python -m research.protocols.act_erase picture NAME SEED TARGET.png      # what the policy sees, before and after
    python -m research.protocols.act_erase check NAME COUNT SEED [--keep]    # the ways of act_check side by side
    python -m research.protocols.act_erase check NAME COUNT SEED --around [--keep]    # filled in crudely, see FILLS
"""
import json
import os
from pathlib import Path

import mujoco
import numpy as np

from research.protocols import act_eyes

WAYS = "planner", "policy", "erased_planner", "erased_every"
OUT = Path(__file__).resolve().parents[2] / "research/reports"
# twin: the simulated table without the thing. around: smeared from the surrounding pixels (OpenCV, Telea 2004), a poor filling on purpose.
FILLS = "twin", "around"
GROW = 2  # Pixels around a thing that are painted over too: the cameras are never exactly where they should be.


def grown(mask, by=GROW):
    """The mask of one picture, `by` pixels larger on every side."""
    out = mask.copy()
    for _ in range(by):
        wide = np.pad(out, 1)
        out = wide[1:-1, 1:-1] | wide[:-2, 1:-1] | wide[2:, 1:-1] | wide[1:-1, :-2] | wide[1:-1, 2:]
    return out


class Wipe:
    """Paints the seen things over. It knows only what the robot knows: the scene as seen, the joint angles now, and where a preview
    had the mug at this moment (`path`). Without a path the scene is itself a preview and the mug is where it is."""

    def __init__(self, told, solids, tray, path=None):
        self.model, self.data, _ = act_eyes.table(told[0], told[1], solids, tray)
        self.things = [self.model.geom(f"thing_{k}").id for k in range(len(solids))]
        self.path, self.fill = path, os.environ.get("ACT_FILL", FILLS[0])  # Worker processes inherit it.
        self.names, self.renderer = act_eyes.cameras(), mujoco.Renderer(self.model, *act_eyes.SIZE)

    def look(self, qpos, step):
        """(masks of the things that are in sight, the same view without them), one per camera."""
        self.data.qpos[:] = qpos if self.path is None else np.r_[qpos[:6], self.path[min(step, len(self.path) - 1)][6:]]
        mujoco.mj_forward(self.model, self.data)
        masks, empty = [], []
        for name in self.names:
            self.renderer.enable_segmentation_rendering()
            self.renderer.update_scene(self.data, camera=name)
            masks.append(grown(np.isin(self.renderer.render()[:, :, 0], self.things)))
            self.renderer.disable_segmentation_rendering()
            self.model.geom_rgba[self.things, 3] = 0  # Not drawn, no shadow.
            self.renderer.update_scene(self.data, camera=name)
            empty.append(self.renderer.render().transpose(2, 0, 1))
            self.model.geom_rgba[self.things, 3] = 1
        return masks, empty

    def __call__(self, pictures, qpos, step):
        out = pictures.copy()
        for picture, mask, empty in zip(out, *self.look(qpos, step)):
            if self.fill == "twin":
                picture[:, mask] = empty[:, mask]
            else:
                import cv2
                picture[:] = cv2.inpaint(picture.transpose(1, 2, 0).copy(), mask.astype(np.uint8), 3, cv2.INPAINT_TELEA).transpose(2, 0, 1)
        return out

    def close(self):
        self.renderer.close()


def sheet(name, seed):
    """One table at three moments of a run: camera pictures as they are, painted over, and with the plain picture-only filling."""
    import random

    from research.protocols import act_check as ac, act_demos as ad, act_model as am, clutter as c, depth_noise as dn
    from first_robots import mug_things

    row = next(r for r in ac.layouts(60, seed) if r["count"] >= 3)
    things, calibration = c.draw_things(random.Random(row["seed"]), row["count"], row["pose"]), dn.draw_calibration(np.random.default_rng([row["seed"], 0]), .002, .2)
    paint, shift = np.random.default_rng([row["seed"], 99]), [(-o, -t) for o, t in calibration]
    seen = ac.view(row, row["pose"], things, calibration, 0)
    told, solids, shots = (tuple(seen["center_xy_m"]), seen["yaw"]), mug_things.columns(seen["things"])[0], []

    class Both(Wipe):
        def __call__(self, pictures, qpos, step):
            out = super().__call__(pictures, qpos, step)
            self.fill = "around"
            shots.append((pictures, out, super().__call__(pictures, qpos, step)))
            self.fill = "twin"
            return out
    act, part = am.policy(name), ac.nearest("demos-20261800", seen)
    path = am.rollout(act, told, part, told, (), seen["tray_xy_m"])["trace"]["qpos"]
    r = am.rollout(act, told, part, ((row["pose"][0] / 1000, row["pose"][1] / 1000), row["pose"][2]), tuple(things),
                   colours=[paint.uniform(.05, .95, 3) for _ in things], shift=shift, wipe=Both(told, solids, seen["tray_xy_m"], path))
    print(row["seed"], len(things), "things,", len(seen["things"]), "seen,", r["ok"], r["reason"], r["contact"], r["tick"])
    rows = [np.hstack([p[v].transpose(1, 2, 0) for v in range(2) for p in shots[k]]) for k in (0, len(shots) // 2, len(shots) - 1)]
    return np.vstack(rows).repeat(2, 0).repeat(2, 1)


def hit(run):
    return any(n.startswith("thing_") for n in run["contact"])


def ends(rows, way):
    """(finished, failed after moving) per table that was seen."""
    runs = [(r[way] if way == "erased_blind" else r["ways"][way].get("run")) for r in rows if "unseen" not in r]
    return [bool(r and r["ok"]) for r in runs], [bool(r and not r["ok"]) for r in runs]


def fewer_failures(rows, mine, other):
    from research.protocols.clutter_check import sign_p

    a, b = ends(rows, mine)[1], ends(rows, other)[1]
    only = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    p = round(sign_p(*only), 5)
    return dict(failed=sum(a), failed_other=sum(b), only_mine=only[0], only_other=only[1], p=p, met=only[1] > only[0] and p < .05)


def limits(rows, crude=False):
    """The limits of research/experiments/act-erase.plan.md, fixed before the confirming run: four, and one for the crude filling."""
    if crude:
        return dict(previewing_the_policy_notices_a_bad_filling=fewer_failures(rows, "erased_every", "erased_planner"))
    looked = [r["ways"] for r in rows if "unseen" not in r]
    hands = lambda way: sum(g[way]["taken"] + g[way]["turned"] for g in looked)
    (done, failed), before = map(sum, ends(rows, "erased_every")), sum(ends(rows, "policy")[0])
    one = dict(hands=hands("erased_every"), hands_before=hands("policy"), done=done, done_before=before)
    return dict(
        asks_less_and_does_as_much=dict(one, met=4 * one["hands"] <= 3 * one["hands_before"] and 20 * (before - done) <= len(looked)),
        fails_less_than_erasing_blindly=fewer_failures(rows, "erased_every", "erased_blind"),
        can_be_trusted=dict(failed=failed, said_yes=failed + done, met=10 * failed <= failed + done),
        erasing_makes_the_planners_preview_right_again=fewer_failures(rows, "erased_planner", "planner"))


def check(name, count, seed, crude=False):
    from concurrent.futures import ProcessPoolExecutor

    from research.protocols import act_check as ac

    os.environ["ACT_FILL"], ways = FILLS[crude], WAYS[2:] if crude else WAYS
    with ProcessPoolExecutor(14) as pool:
        rows = list(pool.map(ac.run, [(name, "demos-20261800", r, *ways) for r in ac.layouts(count, seed)]))
    looked = [r for r in rows if "unseen" not in r]
    out = dict(ac.summary(rows, ways), erased_blind=dict(done=sum(r["erased_blind"]["ok"] for r in looked), hit=sum(hit(r["erased_blind"]) for r in looked)),
               direct_hit=sum(hit(r["direct"]) for r in looked),
               think_s={w: float(np.median([r["ways"][w]["think_s"] for r in looked if "think_s" in r["ways"][w]] or [0])) for w in ways},
               limits=limits(rows, crude))
    return out, rows


if __name__ == "__main__":
    import sys
    import time

    if sys.argv[1] == "picture":
        from PIL import Image

        Image.fromarray(sheet(sys.argv[2], int(sys.argv[3]))).save(sys.argv[4])
    else:
        name, count, seed, begin = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), time.time()
        crude = "--around" in sys.argv
        target = OUT / f"20261225-act-erase-{name}{'-around' if crude else ''}.json"
        if "--keep" in sys.argv and target.exists():
            raise SystemExit("already run")
        result, rows = check(name, count, seed, crude)
        print(json.dumps(result, ensure_ascii=False, indent=1, default=float), round(time.time() - begin), "s")
        if "--keep" in sys.argv:
            target.write_text(json.dumps(dict(seed=seed, policy=name, fill=FILLS[crude], summary=result, rows=rows), ensure_ascii=False, default=float) + "\n", encoding="utf-8", newline="\n")
