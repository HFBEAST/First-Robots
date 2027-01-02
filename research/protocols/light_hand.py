"""The open hand comes to the small mug with room on both sides and lightly, and stops when it meets something.

Why. In the check of the second look (second_look.py, seed 2027010206) a finger came inside the small mug, once in 1674 goes, with the look or without. That was
put down to jaws that shut on nothing. Played again, it began earlier: the mug stood 9 mm beside where it was seen, the fixed finger came down on its rim
and the arm did not notice. The shoulder went on pushing with all it has, 36 N at the first touch, the hand stayed 25 mm too high, and up there the other finger went in
over the rim. Seen exactly right the same go is well. So it is not the closing that must be mended but the coming down.

What was changed, and only for holds round the small mug or on its handle:
- the hand opens as far as it can, 104 mm, and the mug stands in the middle of what is open: 20 mm beside the fixed finger, where it had been 8 (gentle.body);
- on the way down with open jaws each joint may push LIGHT_NM more than the weight of the arm and its own friction need, not all the motor has (gentle.play);
  the motors of the SO-101 can be told such a limit;
- a joint that stays 2 degrees behind for a quarter of a second has met something: the hand goes back up the way it came, and the arm looks anew ("blocked");
- jaws that push the whole hand away by more than 4 degrees while they close have caught below the handle and lift the mug on one side: they open again;
- a hand from which the mug slides on the way back down goes up, as one from which it slid on the way up already did.
And the counting was too kind in two ways: the mouth of the mug is closed by a lid here, and a finger that rests on it was counted only when it sank in a little; now it
always is. And how hard the open hand presses on what it comes to hold was not counted at all.

Known: a robot hand that feels a touch on the way to a thing and corrects itself makes good a fair part of what the camera saw wrong (Hsiao, Chitta, Ciocarlie and
Jones, Contact-reactive grasping, IROS 2010; they have sensors in the finger tips). To tell from the joints alone that an arm has met something is
surveyed by Haddadin, De Luca and Albu-Schaeffer (Robot collisions, T-RO 2017). Of both only the abstracts were read. Nothing new is claimed here.

Practice (seeds 901 to 920, the 56 lifts and 9 drags of the small mug in second_look.CASES, other errors):
- usual errors: the open hand pressed harder than 10 N in 20 of 168 lifts before, in none now; nothing is stopped that would have gone well;
- twice as wrong as usual: a finger inside in 6 of 168 before, in none now (1 of 336 with other seeds: a mug held at its very top slid out below);
- a finger shut below the handle and lifted the mug, 26 degrees, in 1 of 56 at twice the errors, before as well. Stopped at 2 degrees: 9 of 168 more were let go for nothing,
  at 4 none, and it leans 14 degrees, nothing spilled;
- light hand alone with the old opening: inside 6 of 168 at twice the errors, 15 of 112 at three times. Wide opening alone was tried on three mugs only: taken, but pressed with 10 to 13 N;
- beside the fixed finger 13, 16, 20, 24 and 30 mm, three times as wrong: inside 7, 5, 3, 3, 3 of 112. There the real limit is; the hand does not open farther;
- among other things: of 16 layouts 7 needed a person, the same 7 with the same things asked as with the old opening;
- four mugs of earlier checks that were knocked over or dragged along: two are now taken, at two the hand stops and they stay where they were;
- the steel mug: the light hand gained nothing, the finger that enters the handle never came to rest on anything; left as it was.

The check, written before its run, once. Seeds 2027010208 (lifts and drags), 2027010209 (whole runs), 2027010210 (twice the errors, reported only).
First: each lift and drag of the small mug DRAWS times, as wrongly seen as usual, now and as it was before:
- no finger is ever inside the mug, by the stricter count;
- at most 10 % press harder than 10 N, the open hand counted too;
- at most 5 % end badly, and no more than before;
- of the mugs that were let go or not touched at least 99 % stand upright with their water;
- of the goes that went well before at most 2 % are stopped by the light hand for nothing.
Second: 60 whole runs of the small mug among other things on new layouts:
- at most 5 % end badly; no finger inside; at most 10 % harder than 10 N, the open hand counted too; at most 10 % touch down faster than 50 mm/s; at most
  5 % touch a thing they did not mean to push; of the runs without a person at least 90 % take at most four goes.

The first check (3 January) found one new fault of this change: of 68 mugs let go or not touched 2 did not stand, both put back by the handle while being drawn.
The jaws are nearly shut on a handle, the arm took that for an empty hand, went up first and lifted the mug by it. Now only a hand round the outside
can be taken for empty on the way back (gentle.slid_out); both stand when played again. The other 4 that ended badly, and before as well, were left leaning
on a finger that went up below the handle: now the hand first goes back 30 mm (gentle.drag_route). Played again none of the 180 drags ends badly.
The second and last check, written before its run: the first part once more with seed 2027010301, 1300 goes, and the 60 whole runs with seed 2027010302; the same conditions.
`python -m research.protocols.light_hand DRAWS SEED [TIMES]`; `... whole COUNT SEED`; `... final`; `... again`"""
import json
import random
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from research.protocols import among
from research.protocols import gentle as g
from research.protocols import outcome_check as oc
from research.protocols import real_mug_chain as chain
from research.protocols import second_look
from research.protocols import suit as s

DRAWS, LAYOUTS, SEED, RESULT = 20, 60, 2027010208, Path("research/reports/20270102-light-hand.json")
AGAIN, RESULT_2 = 2027010301, Path("research/reports/20270102-light-hand-2.json")
BEFORE = dict(gap=8, room=12)                                    # of the opening beside the mug, mm: fixed finger, moving finger
AFTER = {k: g.WAYS[0][k] for k in BEFORE}
LET_GO = "missed", "blocked", *g.PUT_BACK


def worse(seen, true, times):
    return tuple(a + times * (chain.signed(b - a) if k == 2 else b - a) for k, (a, b) in enumerate(zip(seen, true)))


def one(job):
    """One lift or drag of the small mug, now and as it was. `times`: so many times as wrong as usual is the mug seen."""
    k, case, seed, times = job
    rng, seen = random.Random(f"light hand {seed} {k}"), case["seen"]
    true = worse(seen, chain.seen(seen, rng), times)
    physics, wrong, eye = (rng.uniform(.5, 1.5), rng.uniform(1., g.FULL)), rng.uniform(-s.ERROR_NM, s.ERROR_NM), among.eye(rng)

    def go(light, opening):
        way = dict(case["way"], cup="small", **(opening if case["way"]["kind"] == "body" else {}))
        reaching, g.REACHING_LIGHT = g.REACHING_LIGHT, light
        try:
            row = s.go(way, case["suit"], seen, true, physics, "", wrong, None, eye) if case["move"] == "lift" else g.drag(way, seen, true, physics, eye=eye)
        finally:
            g.REACHING_LIGHT = reaching
        row["spilled"] = row["rise_mm"] > s.deep_mm() - s.depth(s.MUG_KG * physics[1])
        return dict({key: row[key] for key in (*second_look.KEPT, "hand_n")}, badly=second_look.badly(row), hard=max(row["peak_n"], row["hand_n"]) > oc.HARD_N)

    return dict(case=k, move=case["move"], true=true, physics=physics, now=go(True, AFTER), before=go(False, BEFORE))


def every(draws, seed, times=1.):
    cases = [(k, c) for k, c in enumerate(json.loads(second_look.CASES.read_text(encoding="utf-8"))) if c["cup"] == "small"]
    with ProcessPoolExecutor(18) as pool:
        return list(pool.map(one, [(f"{k} {d}", c, seed, times) for d in range(draws) for k, c in cases], chunksize=4))


def summary(rows):
    count = lambda x, kind: dict(good=sum(r[kind]["good"] for r in x), inside=sum(r[kind]["inside"] for r in x), hard=sum(r[kind]["hard"] for r in x), hand_hard=sum(r[kind]["hand_n"] > oc.HARD_N for r in x), badly=sum(r[kind]["badly"] for r in x),
                                 quick_touch=sum(r[kind]["touch_mm_s"] > g.TOUCH_MM_S for r in x), why=dict(Counter(r[kind]["why"] for r in x)))
    return {move: dict(runs=len(x), now=count(x, "now"), before=count(x, "before")) for move in ("lift", "drag") for x in [[r for r in rows if r["move"] == move]] if x}


def hard(run):
    return among.hard(run) or max((d["hand_n"] for d in run["goes"]), default=0) > oc.HARD_N


def met(rows, runs):
    """The conditions in the head of this file."""
    n, m, alone = len(rows), len(runs), [r for r in runs if among.by_itself(r)]
    let, fine = [r["now"] for r in rows if r["now"]["why"] in LET_GO], [r for r in rows if r["before"]["good"]]
    total = lambda kind, what: sum(r[kind][what] for r in rows)
    return dict(inside=total("now", "inside") == 0, hard=total("now", "hard") <= .1 * n, badly=total("now", "badly") <= min(.05 * n, total("before", "badly")),
                stands=sum(r["end_tilt"] < 1 and not r["spilled"] for r in let) >= .99 * len(let), for_nothing=sum(r["now"]["why"] == "blocked" for r in fine) <= .02 * len(fine),
                runs_badly=sum(r["badly"] for r in runs) <= .05 * m, runs_inside=not any(r["inside"] for r in runs), runs_hard=sum(map(hard, runs)) <= .1 * m, runs_quick=sum(r["touch_mm_s"] > g.TOUCH_MM_S for r in runs) <= .1 * m,
                runs_touched=sum(r["touched"] > 0 for r in runs) <= .05 * m, four_goes=sum(len(r["goes"]) <= 4 for r in alone) >= .9 * len(alone))


PARTS = "inside", "hard", "badly", "stands", "for_nothing"                  # the conditions of the first part


def save(path, **out):
    path.write_text(json.dumps(out, ensure_ascii=False, default=float).replace('}, {"case"', '},\n{"case"').replace('}, {"cup"', '},\n{"cup"') + "\n", encoding="utf-8", newline="\n")


def show(rows):
    for move, x in summary(rows).items():
        print(move, x["runs"], "now", json.dumps(x["now"]), "before", json.dumps(x["before"]), flush=True)
    for r in rows:
        if r["now"]["inside"] or r["now"]["badly"]:
            print(r["move"], r["case"], {k: r["now"][k] for k in ("why", "inside", "tilt", "end_tilt", "peak_n", "what", "hand_n", "badly")})


def show_runs(runs):
    among.report(runs)
    print("harder than 10 N, the open hand too:", sum(map(hard, runs)), " goes:", dict(Counter(d["why"] or "good" for r in runs for d in r["goes"])), flush=True)


if __name__ == "__main__":
    chain.spare_core()
    begin, took = time.time(), lambda: print("%.0f s" % (time.time() - begin), flush=True)
    if sys.argv[1] == "whole":
        show_runs(among.every(among.layouts(int(sys.argv[3]), int(sys.argv[2]), "small")))
    elif sys.argv[1] == "again":
        if RESULT_2.exists():
            sys.exit("done already, two checks are the most")
        jobs = among.layouts(AGAIN + 1, LAYOUTS, "small")
        rows = every(DRAWS, AGAIN)
        show(rows), took()
        print(json.dumps({k: v for k, v in met(rows, []).items() if k in PARTS}))
        for runs in ([], None):
            runs = among.every(jobs) if runs is None else runs
            save(RESULT_2, seed=AGAIN, met=met(rows, runs), summary=summary(rows), whole=among.summary(runs), rows=rows, runs=runs)
        print(json.dumps(met(rows, runs)))
        show_runs(runs)
    elif sys.argv[1] != "final":
        show(every(int(sys.argv[1]), sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.))
    elif RESULT.exists():
        sys.exit("done already, once is enough")
    else:
        jobs = among.layouts(SEED + 1, LAYOUTS, "small")
        rows = every(DRAWS, SEED)
        show(rows), took()
        twice = every(6, SEED + 2, 2.)
        print("twice as wrong as usual"), show(twice), took()
        for runs in ([], None):                                       # the first part is kept before the second begins
            runs = among.every(jobs) if runs is None else runs
            save(RESULT, seed=SEED, met=met(rows, runs), summary=summary(rows), twice=summary(twice), whole=among.summary(runs), rows=rows, runs=runs)
        print(json.dumps(met(rows, runs)))
        show_runs(runs)
    took()
