"""The arm looks at the mug again after the first bit of a lift or a drag, and goes by what it sees.

A person who feels a mug hang askew puts it down again, and sets it down by watching the mug, not the hand. Calandra et al. (2018) let a robot judge a hold before
it goes on with it, and take it anew; Zhao et al. (2019) measure how a thing came to lie in the hand, as it seldom lies there as planned, and place it by that.
Here the camera looks (gentle.play), the arm standing still:
- a lifted mug that leans more than ASKEW_DEG, or one drawn on that did not come along, goes back to where it stood, is looked at anew and taken again, on
  another hold after two such goes (among.worn);
- any other is set down by where it hangs, so that the mug and not the hand comes to the middle of the tray, and the hand then leaves by where the mug stands.

Test, written before its run, once, seed FINAL. A mug is seldom held so badly, 4 of 240 runs, so whole runs alone would tell little.
First: CASES are the lifts and drags of the checks of 2 January, each chosen by its previews for a mug seen at one place. Each is done DRAWS times with the mug
really standing somewhere else, as wrongly seen as usual (3.3 mm per axis, 7 degrees), of any weight and friction, with the look, itself wrong by among.EYE
(2 degrees and 3.3 mm per axis), and without:
- with the look at most half as many end badly: the mug does not stand upright in the tray nor where it stood, or water went over the rim;
- with it no more press harder than 10 N, and no finger is ever inside the mug;
- of the mugs it puts back at least 99 % stand upright again with their water;
- of the lifts that would have gone well without it, it puts back at most 10 %;
- no more lifts of the small mug end badly than without.
Second: whole runs among other things, other layouts, by the lines of among.py that the owner's words set, and one of its own:
- at most 5 % end badly, at most 10 % press harder than 10 N, no finger inside the mug, at most 10 % touch down faster than 50 mm/s, at most 5 % touch a
  thing they did not mean to push, and of the runs without a person at least 90 % take at most four goes.
Practice before, other draws: of 856 lifts of the steel mug 515 went on to the tray; with the place corrected alone 19 of them ended badly, 6 when those that leaned
more than 8 degrees were put back: 48, of which 35 would have gone well. 7 degrees: 4 badly, 76 put back; 9 degrees: 9 and 30. Of the first 214 without any look 9
ended badly, with it 2. 14 mugs that had hung askew, done again with the camera wrong in the same way every time: 13 to the tray, 1 badly. 40 whole runs among
things: none badly, nothing touched, 1 harder than 10 N, which it is without the look too.
`python -m research.protocols.second_look DRAWS SEED [FILE]`; `... final`"""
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
from research.protocols import steel
from research.protocols import suit as s

CASES, RESULT = Path("research/reports/20270102-second-look-cases.json"), Path("research/reports/20270102-second-look.json")
FINAL, DRAWS, LAYOUTS = 2027010204, 6, 60
KEPT = "why", "hung", "beside", "came", "tilt", "end_tilt", "touch_mm_s", "peak_n", "what", "inside", "rise_mm", "good", "spilled", "pose"


def badly(row):
    return bool(row["spilled"] or row["end_tilt"] >= oc.TILT_DEG or not row["good"] and row["why"] not in (*s.LOOK_AGAIN, "heavy", "not closer"))


def one(job):
    k, case, seed = job
    rng, cup, seen = random.Random(f"second look {seed} {k}"), case["cup"], case["seen"]
    true = chain.seen(seen, rng)
    physics, wrong = (rng.uniform(.5, 1.5), rng.uniform(1., steel.FULL if cup == "steel" else g.FULL)), rng.uniform(-s.ERROR_NM, s.ERROR_NM)
    eye, way = among.eye(rng), dict(case["way"], cup=cup)

    def go(eye):
        row = s.go(way, case["suit"], seen, true, physics, "", wrong, None, eye) if case["move"] == "lift" else g.drag(way, seen, true, physics, eye=eye)
        g.CUP, room = g.CUPS[cup], 0
        room = 1000 * g.CUP.height - 6 - (steel.depth if cup == "steel" else s.depth)(s.MUG_KG * physics[1])
        row["spilled"] = row["rise_mm"] > room
        return dict({key: row[key] for key in KEPT}, badly=badly(row))

    return dict(case=k, cup=cup, move=case["move"], true=true, physics=physics, look=go(eye), blind=go(None))


def every(draws, seed):
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    with ProcessPoolExecutor(18) as pool:
        return list(pool.map(one, [(f"{k} {d}", c, seed) for d in range(draws) for k, c in enumerate(cases)], chunksize=4))


def summary(rows):
    out = {}
    for name in ("steel lift", "small lift", "small drag"):
        x = [r for r in rows if f"{r['cup']} {r['move']}" == name]
        stopped = [r for r in x if r["look"]["why"] in ("askew", "left behind")]
        count = lambda kind: dict(badly=sum(r[kind]["badly"] for r in x), good=sum(r[kind]["good"] for r in x), hard=sum(r[kind]["peak_n"] > oc.HARD_N for r in x), quick_touch=sum(r[kind]["touch_mm_s"] > g.TOUCH_MM_S for r in x), inside=sum(r[kind]["inside"] for r in x), why=dict(Counter(r[kind]["why"] for r in x)))
        out[name] = dict(runs=len(x), stopped=len(stopped), for_nothing=sum(r["blind"]["good"] for r in stopped), stands_again=sum(r["look"]["end_tilt"] < 1 and not r["look"]["spilled"] for r in stopped), look=count("look"), blind=count("blind"))
    return out


def met(first, second):
    """The conditions in the head of this file. `first`: summary of the lifts and drags; `second`: whole runs."""
    add = lambda kind, what: sum(x[kind][what] for x in first.values())
    n, alone = len(second), [r for r in second if among.by_itself(r)]
    stopped, back = (sum(x[k] for x in first.values()) for k in ("stopped", "stands_again"))
    lifts = [x for name, x in first.items() if "lift" in name]
    return dict(half_as_bad=add("look", "badly") <= .5 * add("blind", "badly"), no_harder=add("look", "hard") <= add("blind", "hard"), inside=add("look", "inside") == 0, stands_again=back >= .99 * stopped,
                for_nothing=sum(x["for_nothing"] for x in lifts) <= .1 * sum(x["blind"]["good"] for x in lifts), small=first["small lift"]["look"]["badly"] <= first["small lift"]["blind"]["badly"],
                runs_badly=sum(r["badly"] for r in second) <= .05 * n, runs_hard=sum(map(among.hard, second)) <= .1 * n, runs_inside=not any(r["inside"] for r in second),
                runs_quick=sum(r["touch_mm_s"] > g.TOUCH_MM_S for r in second) <= .1 * n, runs_touched=sum(r["touched"] > 0 for r in second) <= .05 * n, four_goes=sum(len(r["goes"]) <= 4 for r in alone) >= .9 * len(alone))


if __name__ == "__main__":
    chain.spare_core()
    begin, final = time.time(), sys.argv[1] == "final"
    if final and RESULT.exists():
        sys.exit("done already, once is enough")
    rows = every(DRAWS, FINAL) if final else every(int(sys.argv[1]), sys.argv[2])
    for name, x in summary(rows).items():
        print(name, json.dumps(x))
    for r in rows:
        if r["look"]["badly"] or r["blind"]["badly"]:
            print(r["cup"], r["move"], r["case"], *({k: r[w][k] for k in ("why", "hung", "came", "tilt", "peak_n", "what", "touch_mm_s", "badly")} for w in ("look", "blind")), sep="  ")
    print("%.0f s" % (time.time() - begin), flush=True)
    if final:
        runs = among.every([j for cup in ("small", "steel") for j in among.layouts(FINAL + 1, LAYOUTS, cup)])
        out = dict(seed=FINAL, met=met(summary(rows), runs), summary=summary(rows), whole=among.summary(runs), rows=rows, runs=runs)
        RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=None, default=float).replace('}, {"case"', '},\n{"case"').replace('}, {"cup"', '},\n{"cup"') + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(out["met"]))
        among.report(runs)
        print("%.0f s" % (time.time() - begin))
    elif len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(rows, default=float), encoding="utf-8")
