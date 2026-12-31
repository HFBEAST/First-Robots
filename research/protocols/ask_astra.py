"""A large model looks at the colour photo: where is the mouth of the mug, where its handle, what else lies on the paper. Geometry does the rest.

Only the picture made by research/camera/cut_out.py is sent (paper and mug, the room painted over; owner's decision PD-20261231-40), to the
owner's own Astra deployment, the one that the project's text dialogues use. The model points; it never gives an angle, a distance or a
command. The angle follows from the camera's calibration. The point it gives for the mouth must lie where the depth camera has the mug:
a model that mixes up its pictures or guesses is caught by a source that does not share its mistakes.
Pointing by a vision-language model and leaving the geometry to measurement is common (for example GraspMolmo, arXiv 2505.13441).

Trial, written before Astra saw any photo; one of them (140841) was then asked once on the page before this file was committed, and nothing here
was changed after it. Pictures: the six with the 78 mm mug, each asked three times, and two with the steel mug or other
things (cup2, new1) once. push1 is not sent: its cut-out damages the handle. Truth for the handle: the depth program's angle where it has one
(five photos, checked by eye), and 97 degrees for table-1231-142841, from another model's points of the same day.
Met if no accepted handle is more than 20 degrees off and at least 15 of the 18 answers are accepted. Things on the table are only reported.
`python -m research.protocols.ask_astra trial`, once; the answers are kept in research/external/real/astra/trial.json.
"""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np

SYSTEM = """You see a photo of a table from above at a slant. Everything but the sheets of paper and the mug on them is painted grey.
Report where things are, in pixels of this picture, x to the right and y down. Answer with one JSON object and nothing else:
{"mouth": [x, y], "handle": [x, y] or null, "others": [{"name": "...", "at": [x, y]}]}
mouth: the centre of the mug's round upper rim, not of the whole mug.
handle: the middle of the part of the handle that is farthest from the mug. null if no handle can be seen. Never guess from what is usual.
others: other objects lying or standing on the paper, named in simple Chinese. Leave out flat mats, the paper itself, shadows and the gap between sheets. [] if none."""
CUPS = {"small": (39., 87., 40.), "steel": (47.5, 135., 40.)}      # radius, height, handle reach, mm
MOUTH_MM = 8                               # farthest the mouth may be from where the depth camera has it
SAME_DEG = 25                              # depth and model are taken to mean the same handle up to here
SHORT, LONG = -8, 18                       # mm, how far the handle's point may be inside the wall and beyond the handle's reach
TRIAL = ["small0", "table-1231-140756", "table-1231-140841", "table-1231-141739", "table-1231-142841", "table-1231-143109"]
MORE, REPEATS, WRONG_DEG, ACCEPTED = ["cup2", "new1"], 3, 20, 15
TRUTH = {"table-1231-142841": 97.}


def on_table(point, cut, colour, z):
    """The place at height z, table frame, that this pixel of the cut-out shows."""
    turn, shift, (f, bend) = np.array(colour["turn"]), np.array(colour["shift"]), colour["lens"]
    q = (np.array(point, float) / cut["scale"] + [cut["left"], cut["top"]] - [639.5, 359.5]) / f
    u = q.copy()
    for _ in range(25):
        u = q / (1 + bend * (u ** 2).sum())
    ray, eye = turn.T @ [*u, 1.], -turn.T @ shift
    return (eye + ray * (z - eye[2]) / ray[2])[:2]


def messages(picture, cut):
    return [dict(role="system", content=SYSTEM),
            dict(role="user", content=[dict(type="text", text=f"The picture is {cut['width']} x {cut['height']} pixels."),
                                       dict(type="image_url", image_url=dict(url="data:image/png;base64," + base64.b64encode(picture).decode(), detail="high"))])]


def parse(text, cut):
    """Strict reading; anything else is no answer, never a guess."""
    def point(p):
        if not (isinstance(p, list) and len(p) == 2 and all(type(v) in (int, float) and math.isfinite(v) for v in p) and 0 <= p[0] <= cut["width"] and 0 <= p[1] <= cut["height"]):
            raise ValueError("not a point in the picture")
        return p
    found = re.fullmatch(r"\s*(?:```(?:json)?)?\s*(\{.*\})\s*(?:```)?\s*", text or "", re.S)
    try:
        got = json.loads(found[1])
        return dict(mouth=point(got["mouth"]), handle=None if got["handle"] is None else point(got["handle"]),
                    others=[dict(name=str(o["name"])[:20], at=point(o["at"])) for o in got["others"]][:10])
    except (TypeError, ValueError, KeyError):
        return None


def check(answer, cut, seen):
    """What of the answer may be used: dict(ok, why, mouth_mm, handle_deg, reach_mm, others)."""
    if not answer:
        return dict(ok=False, why="unreadable", handle_deg=None, others=[])
    r, h, long = CUPS[seen["cup"]]
    axis = np.array([seen["x"], seen["y"]])
    row = dict(ok=False, why="", mouth_mm=round(float(np.hypot(*(on_table(answer["mouth"], cut, seen["colour"], h) - axis))), 1), handle_deg=None, others=[])
    if row["mouth_mm"] > MOUTH_MM:
        return dict(row, why="mouth")
    for o in answer["others"]:
        x, y = on_table(o["at"], cut, seen["colour"], 0)
        if math.hypot(x - axis[0], y - axis[1]) > r:              # the mug itself is not another thing
            row["others"].append(dict(name=o["name"], x=round(float(x)), y=round(float(y))))
    if answer["handle"] is None:
        return dict(row, ok=True, why="no handle seen")
    dx, dy = on_table(answer["handle"], cut, seen["colour"], .55 * h) - axis
    row["reach_mm"] = round(math.hypot(dx, dy), 1)
    if not r + SHORT < row["reach_mm"] < r + long + LONG:
        return dict(row, why="handle too near or too far", others=row["others"])
    return dict(row, ok=True, handle_deg=round(math.degrees(math.atan2(dy, dx)) % 360, 1))


def apart(a, b):
    return abs((a - b + 180) % 360 - 180)


def together(depth_deg, told):
    """(handle or None, whose): the depth camera is finer, the model sees what depth cannot; when they contradict each other nobody is believed."""
    model = told["handle_deg"] if told and told["ok"] else None
    if depth_deg is None:
        return (model, "model") if model is not None else (None, "nobody")
    if model is None:
        return depth_deg, "depth"
    return (depth_deg, "both") if apart(depth_deg, model) <= SAME_DEG else (None, "contradiction")


class Astra:
    """The deployment, found and signed in when first needed. Its address stays in this process."""

    def __init__(self):
        self.host = self.token = None
        self.until, self.lock = 0., threading.Lock()

    def sign_in(self):
        """Takes about ten seconds the first time. Sends nothing of the photos."""
        from first_robots import mug_demo
        from research.protocols.bench_no_room import login
        with self.lock:
            if time.time() > self.until:
                if not os.environ.get("AZURE_OPENAI_HOST"):
                    os.environ["AZURE_OPENAI_HOST"] = mug_demo.discover_host()
                self.host, self.token = login()
                self.until = time.time() + 40 * 60

    def warm_up(self):
        """Sign in while nobody waits. A failure is told when a photo is looked at, not here."""
        try:
            self.sign_in()
        except (ValueError, RuntimeError, OSError, subprocess.SubprocessError):
            pass

    def __call__(self, content):
        from first_robots import mug_astra
        self.sign_in()
        return mug_astra.request(self.host, self.token, content)


def ask(picture, cut, seen, infer):
    """One question, never repeated: what was said, what may be used of it, and what it cost."""
    from research.protocols.mug_staged_astra import INPUT_JPY, OUTPUT_JPY
    begin = time.monotonic()
    got = infer(messages(picture, cut))
    use = got["usage"]
    return dict(check(parse(got["text"], cut), cut, seen), text=got["text"], model=got["model"], seconds=round(time.monotonic() - begin, 1),
                prompt_tokens=use["prompt_tokens"], completion_tokens=use["completion_tokens"],
                jpy=round((use["prompt_tokens"] * INPUT_JPY + use["completion_tokens"] * OUTPUT_JPY) / 1e6, 3))


def score(rows):
    """The trial's verdict. `truth` is None where only the things on the table are looked at."""
    six = [r for r in rows if r["truth"] is not None]
    taken = [r for r in six if r["ok"] and r["handle_deg"] is not None]
    wrong = [r for r in taken if apart(r["handle_deg"], r["truth"]) > WRONG_DEG]
    return dict(asked=len(rows), judged=len(six), accepted=len(taken), wrong=len(wrong), met=not wrong and len(taken) >= ACCEPTED,
                most_off_deg=max((round(apart(r["handle_deg"], r["truth"]), 1) for r in taken), default=None),
                requests=len(rows), prompt_tokens=sum(r["prompt_tokens"] for r in rows), completion_tokens=sum(r["completion_tokens"] for r in rows),
                estimated_jpy=round(sum(r["jpy"] for r in rows), 2))


def trial():
    from research.protocols import real_mug_console as console
    out = console.REAL / "astra/trial.json"
    if out.exists():
        raise SystemExit("This trial has been run; its answers are kept.")
    names = TRIAL + MORE
    with ThreadPoolExecutor(4) as pool:
        looked = dict(zip(names, pool.map(console.see, names)))
        cuts = dict(zip(names, pool.map(lambda n: console.cut_out(n, looked[n]), names)))
    astra, jobs = Astra(), [n for n in TRIAL for _ in range(REPEATS)] + MORE

    def one(n):
        truth = None if n in MORE else TRUTH.get(n, looked[n]["handle_deg"])
        return dict(photo=n, truth=truth, **ask(*cuts[n], looked[n], astra))
    first = one(jobs[0])                                            # signs in once, and stops here if anything is wrong
    with ThreadPoolExecutor(4) as pool:
        rows = [first, *pool.map(one, jobs[1:])]
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(dict(at=time.strftime("%Y-%m-%dT%H:%M:%S"), system=SYSTEM, **score(rows), rows=rows), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for r in rows:
        print(r["photo"][-6:], r["ok"], r["why"], "mouth", r.get("mouth_mm"), "handle", r["handle_deg"], "truth", r["truth"], "others", [o["name"] for o in r["others"]], r["seconds"], "s", r["jpy"], "JPY")
    print(json.dumps(score(rows)))


if __name__ == "__main__":
    if sys.argv[1:] == ["trial"]:
        trial()
    else:
        raise SystemExit(__doc__)
