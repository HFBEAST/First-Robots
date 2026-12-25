"""Our advice on a public policy and a public benchmark: SmolVLA on LIBERO-Object with three more things on the floor (PD-20261225-32).

Nothing of ours is in the policy, the robot, the tasks or the start positions. Added are only THINGS, LIBERO's own household objects
that its Object tasks do not contain. A run counts as done when LIBERO says so and neither the arm nor the carried object touched an
added thing. Ways, all with the same policy on the same floor:
  direct   just do it
  wiped    just do it, with the added things painted over in the policy's pictures (they stay on the floor)
  asked    preview first; if a preview fails, name the smallest choice of things whose removal lets all previews pass
  both     the same with the things painted over. The policy cannot see them, so what is touched is all that can be in the way:
           every failed preview names its thing, no choices have to be tried
  empty    everything added taken away, LIBERO as it is
A preview is a simulation of what the robot believes: positions as measured (NOISE), other random draws of the policy than in the real
run. VARIANTS of them are made: none may touch an added thing, at most SLIPS may miss for another reason. After a person has taken
something away, everything is measured and previewed again.

    python -m research.protocols.libero_clutter check COUNT SEED [--crude] [--keep | --trial=FILE] [--ways=a,b]    # COUNT layouts, tasks in turn
    python -m research.protocols.libero_clutter picture SEED TARGET.png
"""
from collections import Counter
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

from research.protocols import libero_world as w

OUT = Path(__file__).resolve().parents[2] / "research/reports"
SUITE, HOLD, COUNT, ROUNDS, VARIANTS = "libero_object", 10, 3, 3, 3
SLIPS = 1  # The policy draws at random and now and then misses even without any clutter. One such miss among VARIANTS says nothing yet.
NOISE = .005, 3.  # Metres along x and y, degrees: how far off a measured position is (standard deviation).
GROW = 2  # Pixels around a thing that are painted over too.
# Upright on the floor: height of the origin, middle of the footprint seen from it, its radius. Measured from the collision shapes.
KINDS = dict(wine_bottle=(.001, (0, 0), .023), moka_pot=(.066, (0, .017), .074), white_storage_box=(.003, (0, 0), .091),
             porcelain_mug=(.003, (0, 0), .065), red_coffee_mug=(.0, (0, 0), .064))
RADIUS = dict(basket=.13)  # Of LIBERO's own objects; the others are packets, tins and bottles.
AREA, GAP = ((-.27, .22), (-.32, .30)), .015
WAYS = "direct", "wiped", "asked", "both", "empty"


def spin(yaw):
    return np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])


def times(a, b):
    """Quaternion product, w first."""
    (w1, v1), (w2, v2) = (a[0], a[1:]), (b[0], b[1:])
    return np.r_[w1 * w2 - v1 @ v2, w1 * v2 + w2 * v1 + np.cross(v1, v2)]


class Floor:
    """One LIBERO task with added things, for many runs."""

    def __init__(self, task, init, kinds):
        from libero.libero.envs import bddl_base_domain as base
        from libero.libero.envs.objects import get_object_fn
        from lerobot.sim.integrations.libero import LiberoEnv
        import mujoco

        plain = base.ManipulationTask
        added = [get_object_fn(kind)(name=f"thing_{k}") for k, kind in enumerate(kinds)]
        base.ManipulationTask = lambda mujoco_objects, **rest: plain(mujoco_objects=[*mujoco_objects, *added], **rest)  # Last, so LIBERO's numbers stay.
        try:
            self.env = LiberoEnv(w.suite_of(SUITE), task, SUITE, obs_type="pixels_agent_pos", hard_reset=False)
            self.env._ensure_env()
        finally:
            base.ManipulationTask = plain
        w.tidy()
        self.kinds, self.libero = kinds, self.env._env
        sim = self.sim = self.libero.env.sim
        m = self.m = sim.model._model
        self.d = sim.data._data
        body = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        slot = lambda name: m.jnt_qposadr[m.body_jntadr[body(name)]]
        start = self.env._init_states[init]
        nq = m.nq - 7 * len(kinds)
        self.start = np.r_[start[:1 + nq], np.zeros(7 * len(kinds)), start[1 + nq:], np.zeros(6 * len(kinds))]
        assert len(self.start) == 1 + m.nq + m.nv
        self.own = {name: slot(o.root_body) for name, o in self.libero.env.objects_dict.items()}  # LIBERO's objects: where their pose is in qpos.
        self.added = [slot(f"thing_{k}_main") for k in range(len(kinds))]
        self.target = self.libero.env.obj_of_interest[0]
        root = m.body_rootid[m.geom_bodyid]
        self.geoms = [np.flatnonzero(root == body(f"thing_{k}_main")) for k in range(len(kinds))]
        self.shown = m.geom_group.copy()
        self.solid = m.geom_contype.copy(), m.geom_conaffinity.copy()
        names = [m.body(b).name for b in range(m.nbody)]
        arm = [b for b in range(m.nbody) if names[b].startswith(("robot0", "gripper0"))]
        self.mover = np.isin(m.geom_bodyid, arm) | (root == body(self.libero.env.objects_dict[self.target].root_body))
        self.owner = np.full(m.ngeom, -1)
        for k, g in enumerate(self.geoms):
            self.owner[g] = k
        self.ground = np.flatnonzero(m.geom_bodyid == body("floor"))
        self.touched, plain_step = [], sim.step

        def step(*a, **k):
            plain_step(*a, **k)
            pairs = self.d.contact.geom[:self.d.ncon]
            for a, b in ((0, 1), (1, 0)):
                for k in self.owner[pairs[self.mover[pairs[:, a]], b]]:
                    if k >= 0 and k not in self.touched:
                        self.touched.append(int(k))
        sim.step = step

    def spots(self):
        """Where LIBERO's own objects start: x, y, radius."""
        return [(*self.start[1 + a:3 + a], next((r for n, r in RADIUS.items() if name.startswith(n)), .04)) for name, a in self.own.items()]

    def place(self, spots, there, off=None):
        """Start state with thing k at spots[k] = (x, y, yaw), as long as k is in `there`. off: how far each own object is away from where LIBERO has it."""
        state, m = self.start.copy(), self.m
        for k, a in enumerate(self.added):
            z, middle, _ = KINDS[self.kinds[k]]
            x, y, yaw = spots[k]
            c, s = np.cos(yaw), np.sin(yaw)
            state[1 + a:8 + a] = [x - c * middle[0] + s * middle[1], y - s * middle[0] - c * middle[1], z + .002, *spin(yaw)]
        for a, (x, y, yaw) in zip(self.own.values(), off if off is not None else ()):
            state[1 + a:3 + a] += x, y
            state[4 + a:8 + a] = times(spin(yaw), state[4 + a:8 + a])
        m.geom_group[:], m.geom_contype[:], m.geom_conaffinity[:] = self.shown, *self.solid
        m.geom_conaffinity[self.ground] |= 2
        for k, g in enumerate(self.geoms):
            if k not in there:  # Invisible, and only the floor holds it.
                m.geom_group[g], m.geom_conaffinity[g] = 5, 0
                m.geom_contype[g] = np.where(self.solid[0][g] > 0, 2, 0)
        return state

    def look(self, seen, there, fill):
        from lerobot.sim.integrations.libero import canonical_observation

        got = canonical_observation(seen)
        pictures = [got["observation.images.image"], got["observation.images.image2"]]
        if fill and there:
            pictures = [self.wipe(p, camera, there, fill) for p, camera in zip(pictures, ("agentview", "robot0_eye_in_hand"))]
        return dict(image=pictures[0], image2=pictures[1], state=got["observation.state"], task=self.env.task_description)

    def wipe(self, picture, camera, there, fill):
        """The picture with the added things painted over: with the floor behind them, or crudely with the colours around them."""
        from research.protocols.act_erase import grown

        size, ids = dict(width=picture.shape[1], height=picture.shape[0]), np.concatenate([self.geoms[k] for k in there])
        context = self.sim._render_context_offscreen
        context.render(camera_id=self.m.camera(camera).id, segmentation=True, **size)
        code = context.read_pixels(**size).astype(int) @ (1, 1 << 8, 1 << 16)  # robosuite's own decoding overflows with numpy 2.
        drawn = [g.segid + 1 for g in context.scn.geoms[:context.scn.ngeom] if g.objtype == 5 and g.objid in ids]  # 5: mjOBJ_GEOM.
        mask = grown(np.isin(code, drawn))[::-1, ::-1]
        if not mask.any():
            return picture
        if fill == "crude":
            import cv2
            return cv2.inpaint(picture, mask.astype(np.uint8), 3, cv2.INPAINT_TELEA)
        self.m.geom_group[ids] = 5
        behind = self.sim.render(camera_name=camera, **size)[::-1, ::-1]
        self.m.geom_group[ids] = self.shown[ids]
        return np.where(mask[:, :, None], behind, picture)

    def run(self, ask, spots, there, draw, fill=None, off=None, stop=False):
        """One run. stop: end at the first touch, enough for a preview."""
        self.touched.clear()
        self.env._init_states, self.env.init_state_id = [self.place(spots, there, off)], 0
        seen, _ = self.env.reset(seed=0)
        done, step = False, 0
        while not done and step < self.env._max_episode_steps and not (stop and self.touched):
            if step % HOLD == 0:
                plan = ask(dict(self.look(seen, there, fill), draw=[*draw, step]))
            seen, _, _, _, info = self.env.step(plan[step % HOLD].astype(float))
            done, step = bool(info["is_success"]), step + 1
        return dict(ok=done and not self.touched, done=done, touched=list(self.touched), steps=step)


def draw_spots(rng, kinds, own):
    """Random places for the things, GAP away from everything."""
    while True:
        out = []
        for kind in kinds:
            for _ in range(200):
                x, y, r = rng.uniform(*AREA[0]), rng.uniform(*AREA[1]), KINDS[kind][2]
                if all(np.hypot(x - a, y - b) > r + q + GAP for a, b, q in own + [(o[0], o[1], KINDS[j][2]) for o, j in zip(out, kinds)]):
                    out.append((x, y, rng.uniform(-np.pi, np.pi)))
                    break
        if len(out) == len(kinds):
            return out


def layouts(count, seed):
    """Tasks in turn, start positions of LIBERO from the fourth on. The trials used the first three, 30, 31 and the last five."""
    return [dict(task=k % 10, init=(3 + k // 10) % 50, seed=[seed, k]) for k in range(count)]


def measured(rng, n):
    return np.column_stack([rng.normal(0, NOISE[0], (n, 2)), rng.normal(0, np.radians(NOISE[1]), n)])


def advise(floor, ask, spots, off, there, draw, fill):
    """(things to take away or None, previews used). spots and off are what the robot believes."""
    cache, count = {}, 0

    def bad(left):
        """None if this choice may go ahead, else what was touched: not once, and at most SLIPS runs lost for another reason."""
        nonlocal count
        slips = 0
        for v in range(VARIANTS):
            if (left, v) not in cache:
                rng = np.random.default_rng([*draw, v])
                more, others = (measured(rng, len(spots)), measured(rng, len(off))) if v else (0, 0)
                cache[left, v] = floor.run(ask, np.asarray(spots) + more, left, [*draw, v], fill, off + others, stop=True)
                count += 1
            run = cache[left, v]
            slips += not run["ok"] and not run["touched"]
            if run["touched"] or slips > SLIPS:
                return run["touched"]
        return None
    if fill:
        left = tuple(there)
        while (touched := bad(left)) is not None:
            if not touched:
                return None, count  # Not a matter of things in the way: nobody can help by taking something away.
            left = tuple(k for k in left if k not in touched)
        return [k for k in there if k not in left], count
    for n in range(len(there) + 1):
        for take in itertools.combinations(there, n):
            if bad(tuple(k for k in there if k not in take)) is None:
                return list(take), count
    return None, count


def play(job, ask):
    rng, begin = np.random.default_rng(job["seed"]), time.time()
    kinds = [str(k) for k in rng.choice(list(KINDS), COUNT, replace=False)]
    floor = Floor(job["task"], job["init"], kinds)
    try:
        spots, fill = np.array(draw_spots(rng, kinds, floor.spots())), job.get("fill", "behind")
        everything, real, runs = tuple(range(COUNT)), {}, 0
        out = dict(job, kinds=kinds, spots=spots.tolist())

        def do(there, fill):  # The one real run with these things left.
            fill = fill if there else None
            if (there, fill) not in real:
                real[there, fill] = floor.run(ask, spots, there, [*job["seed"], 0], fill)
            return real[there, fill]
        for way in job.get("ways", WAYS):
            if way in ("direct", "wiped", "empty"):
                out[way] = do(() if way == "empty" else everything, fill if way == "wiped" else None)
                continue
            log, there, paint = dict(steps=[], taken=0, previews=0), everything, fill if way == "both" else None
            for k in range(ROUNDS + 1):
                see = np.random.default_rng([*job["seed"], 1, k])
                believed, off = spots + measured(see, COUNT), measured(see, len(floor.own))
                take, used = advise(floor, ask, believed, off, there, [*job["seed"], 2, k], paint)
                log["previews"] += used
                if not take or k == ROUNDS:
                    log["end"] = "no advice" if take is None else "still refused" if take else "ran"
                    break
                log["steps"].append(take)
                log["taken"] += len(take)
                there = tuple(t for t in there if t not in take)
            if log["end"] == "ran":
                log["run"] = do(there, paint)
            out[way] = log
        return dict(out, wall_s=round(time.time() - begin, 1))
    finally:
        floor.env.close()


def outcome(row, way):
    """done, failed or refused."""
    run = row[way] if "steps" not in row[way] or "end" not in row[way] else row[way].get("run")
    return "refused" if run is None else "done" if run["ok"] else "failed"


def summary(rows):
    out = dict(layouts=len(rows))
    for way in WAYS:
        got = [r[way] for r in rows if way in r]
        if not got:
            continue
        ends = Counter(outcome(r, way) for r in rows)
        runs = [g.get("run", g if "ok" in g else None) for g in got]
        runs = [r for r in runs if r]
        out[way] = dict(ends, touched=sum(bool(r["touched"]) for r in runs), libero_success=sum(r["done"] for r in runs),
                        hands=COUNT * len(got) if way == "empty" else sum(g.get("taken", 0) for g in got))
        if "previews" in got[0]:
            out[way] |= dict(previews=sum(g["previews"] for g in got), at_once=sum(not g["steps"] and g["end"] == "ran" for g in got), ends=dict(Counter(g["end"] for g in got)))
    return out


def fewer_failures(rows, mine, other):
    """Two-sided sign test on the same layouts: who moved and failed."""
    from research.protocols.clutter_check import sign_p

    a, b = ([outcome(r, way) == "failed" for r in rows] for way in (mine, other))
    only = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    p = round(sign_p(*only), 5)
    return dict(failed=sum(a), failed_other=sum(b), only_mine=only[0], only_other=only[1], p=p, met=only[1] > only[0] and p < .05)


def limits(rows):
    """The limits of research/experiments/libero-clutter.plan.md, fixed before the confirming run."""
    count = lambda way, end: sum(outcome(r, way) == end for r in rows)
    ran = [r["both"]["run"] for r in rows if "run" in r["both"]]
    hands = lambda way: sum(r[way]["taken"] for r in rows)
    done, failed = count("both", "done"), count("both", "failed")
    trust = dict(said_yes=len(ran), touched=sum(bool(r["touched"]) for r in ran), failed=failed, failed_when_empty=count("empty", "failed"))
    asks = dict(hands=hands("both"), hands_without_erasing=hands("asked"), done=done, done_without_erasing=count("asked", "done"))
    return dict(
        erasing_helps_this_policy_too=fewer_failures(rows, "wiped", "direct"),
        previewing_is_still_needed=fewer_failures(rows, "both", "wiped"),
        can_be_trusted=dict(trust, met=20 * trust["touched"] <= len(ran) and trust["failed"] / max(len(ran), 1) <= trust["failed_when_empty"] / len(rows) + .05),
        asks_less_and_does_as_much=dict(asks, met=2 * asks["hands"] <= asks["hands_without_erasing"] and 20 * (asks["done_without_erasing"] - done) <= len(rows)))


def picture(seed):
    """What the policy sees: as it is, crudely painted over, painted over with the floor behind."""
    rng = np.random.default_rng([seed, 0])
    kinds = [str(k) for k in rng.choice(list(KINDS), COUNT, replace=False)]
    floor = Floor(seed % 10, 0, kinds)
    spots, there = np.array(draw_spots(rng, kinds, floor.spots())), tuple(range(COUNT))
    floor.env._init_states, floor.env.init_state_id = [floor.place(spots, there)], 0
    seen, _ = floor.env.reset(seed=0)
    looks = [floor.look(seen, there, fill) for fill in (None, "crude", "behind")]
    print(kinds, floor.env.task_description, "touching after settling:", floor.touched)
    return np.vstack([np.hstack([look[k] for look in looks]) for k in ("image", "image2")])


if __name__ == "__main__":
    w.ready()
    if sys.argv[1] == "picture":
        from PIL import Image
        Image.fromarray(picture(int(sys.argv[2]))).save(sys.argv[3])
    else:
        count, seed, crude, begin = int(sys.argv[2]), int(sys.argv[3]), "--crude" in sys.argv, time.time()
        target = OUT / f"20261225-libero-clutter{'-crude' if crude else ''}.json"
        if "--keep" in sys.argv and target.exists():
            raise SystemExit("already run")
        ways, trial = (next((a.split("=")[1] for a in sys.argv if a.startswith(f"--{n}=")), None) for n in ("ways", "trial"))
        jobs = [dict(j, fill="crude" if crude else "behind", ways=ways.split(",") if ways else WAYS) for j in layouts(count, seed)]
        rows = w.run(play, jobs, w.Policy(), 12)
        good = [r for r in rows if "error" not in r]  # A crash of the program is kept and counted, not hidden.
        result = dict(summary(good), crashed=len(rows) - len(good), **dict(limits=limits(good)) if not ways and not crude else {})
        print(*[r["error"] for r in rows if "error" in r][:2])
        print(json.dumps(result, indent=1), round(time.time() - begin), "s, slowest layout", max(r["wall_s"] for r in good))
        if "--keep" in sys.argv or trial:
            (Path(trial) if trial else target).write_text(json.dumps(dict(seed=seed, summary=result, rows=rows)) + "\n", encoding="utf-8", newline="\n")
