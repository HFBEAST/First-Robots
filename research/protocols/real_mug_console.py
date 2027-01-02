"""Page for the whole chain: a real photo, what was seen, whether it can be done, and the simulated motion. Loopback only.

    python -m research.protocols.real_mug_console [--port 8775] [--no-model]
The photos stay on this computer: they are read from research/external/real, which git ignores, and served to 127.0.0.1 only.
One exception, agreed by the owner (PD-20261231-40): the part of the colour photo with the paper and the mug, everything else painted over,
goes to the owner's Astra deployment, which points at the handle (ask_astra.py). The page shows exactly the picture that was sent. Each photo
is sent once; the answer is kept beside it. Without Astra the page works as before, with the depth camera alone.
The camera takes a picture only when the button on the page is pressed. There is no real arm.
The simulated mug is put a little off the place that was seen, by the measured error, since otherwise every run would succeed.
The arm chooses itself how to take the mug and pulls it closer first when it stands too far away (mug_plan.py); the big steel mug it lifts by
the handle, which it brings round first where it must (steel.py).
A person may say one sentence about the mug (said.py); the text goes to Astra, which only listens. It decides the first squeeze; the weight felt on
lifting decides the rest (suit.py). What is really in the simulated mug is set on the page and never told to the arm.
"""
import argparse
from base64 import b64encode
from concurrent.futures import ProcessPoolExecutor
from http.server import ThreadingHTTPServer
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import secrets
import subprocess
import threading
import time
import webbrowser

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from first_robots import mug, mug_demo
from research.protocols import among, among_page, ask_astra
from research.protocols import azure_sign_in
from research.protocols import cup_types as ct
from research.protocols import gentle
from research.protocols import mug_plan
from research.protocols import outcome_check as oc
from research.protocols import pull_closer as pc
from research.protocols import real_mug_chain as chain
from research.protocols import said, steel, suit
from research.protocols.real_mug import spare_core

ROOT = Path(__file__).resolve().parents[2]
REAL = ROOT / "research/external/real"
WEB = Path(__file__).with_name("real_mug_page")
SIZE = (960, 540)
TRAY_HALF = (105, 76)
SIZES = dict(small=(39., 87.), steel=(47.5, 135.))        # radius and height, mm
TURNED, RAISED = 3., 5.                    # degrees, mm: photos up to 2.6 degrees and 1.9 mm from the empty picture were recognised rightly
BARE = .95                                 # least share of bare table under the mug's area and the tray, for a picture of the empty table


def camera_python():
    """The camera's own Python: CAMERA_PYTHON, or one line in research/external/real/python.txt. No private path in this file."""
    note = REAL / "python.txt"
    path = os.environ.get("CAMERA_PYTHON") or (note.read_text(encoding="utf-8").strip() if note.exists() else "")
    if not path or not Path(path).is_file():
        raise ValueError("没有找到相机用的 Python，请在 research/external/real/python.txt 里写上它的路径。")
    return path


def taken(empty):
    """(time, name) of every complete picture, oldest first: those of the empty table that may be used, or all the others."""
    rows = []
    for folder in REAL.iterdir() if REAL.is_dir() else ():
        n = folder.name
        if folder.is_dir() and n.startswith("empty") == empty and all((folder / f"{n}-{k}").is_file() for k in ("ir.npy", "depth.npy", "colour.png")):
            note = json.loads((folder / f"{n}.json").read_text(encoding="utf-8")) if (folder / f"{n}.json").is_file() else {}
            if "refused" not in note:
                rows.append((note.get("at", ""), n))
    return sorted(rows)


def photos():
    """Every picture taken so far, newest first, without those of the empty table."""
    return [dict(name=n, at=at.replace("T", " ")[5:16]) for at, n in reversed(taken(False))]


def empty_for(name):
    """The last picture of the empty table before this photo. Old photos keep the one they were taken with."""
    at, rows = {n: at for at, n in taken(False)}.get(name, ""), taken(True)
    if not rows:
        raise ValueError("还没有空桌面的照片。请拿走杯子，先点“拍空桌面”。")
    return ([n for t, n in rows if t <= at] or [rows[0][1]])[-1]


def start(*args, limit, told=None):
    return subprocess.run([camera_python(), "-B", "-X", "utf8", "-W", "ignore", *map(str, args)], input=told, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=limit, env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONPATH=""))


def run(*args, limit, told=None):
    r = start(*args, limit=limit, told=told)
    if r.returncode:
        raise ValueError("相机程序出错：" + (r.stderr.strip().splitlines() or ["没有说明"])[-1][:200])
    return r.stdout


def see(name):
    return json.loads(run(ROOT / "research/camera/see_mug.py", REAL / name, REAL / empty_for(name), *chain.WORK, limit=60).strip().splitlines()[-1])


def cut_out(name, seen):
    """(picture as PNG, where it lies in the photo): paper and mug only. The picture is kept beside the photo as `NAME-sent.png`."""
    out = REAL / name / f"{name}-sent.png"
    told = json.loads(run(ROOT / "research/camera/cut_out.py", REAL / name, REAL / empty_for(name), out, limit=60, told=json.dumps(seen)))
    return out.read_bytes(), told


def model_look(name, seen, astra, send):
    """What Astra says about this photo and how much of it may be used, or why it could not be asked. Never stops the page."""
    kept, sent = REAL / name / f"{name}-astra.json", REAL / name / f"{name}-sent.png"
    try:
        old = json.loads(kept.read_text(encoding="utf-8")) if kept.is_file() else None
        if not old:
            getattr(astra, "sign_in", bool)()                                          # if that fails, nothing is cut out, shown or kept as sent
        picture, cut = (sent.read_bytes(), old["cut"]) if old and sent.is_file() else cut_out(name, seen)      # what was sent stays as it was
        send(dict(step="model", sent=jpeg(Image.open(BytesIO(picture)).convert("RGB"))))
        if old:
            return dict(ask_astra.check(ask_astra.parse(old["text"], old["cut"]), old["cut"], seen), text=old["text"], cut=old["cut"], again=True)
        told = ask_astra.ask(picture, cut, seen, astra)
        kept.write_text(json.dumps(dict(told, cut=cut, at=time.strftime("%Y-%m-%dT%H:%M:%S")), ensure_ascii=False, indent=1), encoding="utf-8")
        return dict(told, cut=cut)
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
        return dict(ok=False, why="not asked", handle_deg=None, others=[], error=str(error)[:200])


def signed_out(told):
    """The large model was not asked because the sign-in has run out."""
    return bool(told) and told["why"] == "not asked" and "login" in told["error"]


def model_words(told, depth_deg, whose):
    """One line for the page about what the large model added."""
    if told["why"] == "not asked":
        return "大模型没有用上，只靠深度相机。" + ("Azure 登录到期了，最多 12 小时要重新登录一次。" if signed_out(told) else "")
    if not told["ok"]:
        return "大模型指的位置和深度相机对不上，没有采用。"
    if told["handle_deg"] is None:
        return "大模型也没有看到把手。" if depth_deg is None else "大模型没有看到把手，按深度相机的来。"
    return dict(both=f"把手方向：大模型和深度相机差 {ask_astra.apart(told['handle_deg'], depth_deg or 0):.0f}°，对得上。", model="深度相机看不出把手，这个方向是大模型从彩色照片里认出来的。",
                contradiction="大模型和深度相机看到的把手方向不一样。")[whose]


def table_box(x0, x1, y0, y1):
    """A rectangle in the arm's frame as one in the table's frame: x from, to, y from, to."""
    (a, b, _), (c, d, _) = chain.to_table(x0, y0, 0), chain.to_table(x1, y1, 0)
    return min(a, c), max(a, c), min(b, d), max(b, d)


def tray_box():
    tx, ty = 1000 * chain.TRAY[0], 1000 * chain.TRAY[1]
    return tx - TRAY_HALF[0], tx + TRAY_HALF[0], ty - TRAY_HALF[1], ty + TRAY_HALF[1]


def check_empty(name):
    """What the camera program says about a picture of the empty table, and why it cannot be used, if so. A refused one is kept but never used."""
    got = json.loads(run(ROOT / "research/camera/see_mug.py", "--empty", REAL / name, *table_box(*chain.PAPER), *table_box(*tray_box()), limit=60).strip().splitlines()[-1])
    why = ""
    for where, area in zip(("放杯子的地方", "托盘的地方"), got["areas"]):
        if not why and area["bare"] < BARE:
            why = where + ("有一部分在桌子外面或照片外面。请把相机或纸挪一下，让蓝框和绿框都落在纸上，再拍一次。" if area["off"] > (1 - area["bare"]) / 2
                           else "好像还有东西。请拿走，再拍一次空桌面。")
    if why:
        note = REAL / name / f"{name}.json"
        note.write_text(json.dumps(dict(json.loads(note.read_text(encoding="utf-8")), refused=why), ensure_ascii=False, indent=1), encoding="utf-8")
    return got, why


def shoot(kind="table"):
    """One picture. It counts when all its parts are there: on 31 December the camera program saved everything and still ended with an error code."""
    name = time.strftime(kind + "-%m%d-%H%M%S")
    r, note = start(REAL / "shoot.py", REAL / name, name, limit=120), REAL / name / f"{name}.json"
    told = json.loads(note.read_text(encoding="utf-8")) if note.is_file() else {}             # written last
    if r.returncode and told:
        note.write_text(json.dumps(dict(told, exit_code=hex(r.returncode & 0xffffffff), exit_text=r.stderr[-400:]), indent=1), encoding="utf-8")
    wrong = [f"{k}：{told[k]['error'][:120]}" for k in ("depth", "ir", "colour") if "error" in told.get(k, {})]
    if not told or wrong or not all((REAL / name / f"{name}-{k}").is_file() for k in ("ir.npy", "depth.npy", "colour.png")):
        raise ValueError("没有拍到完整的照片，请检查相机是否接好、有没有被别的程序占用。" + ("相机说：" + "；".join(wrong) if wrong else ""))
    return name


class Lens:
    """Table frame to the colour photo, 1280 x 720."""

    def __init__(self, colour):
        self.turn, self.shift = np.array(colour["turn"]), np.array(colour["shift"])
        self.f, self.bend = colour["lens"]

    def __call__(self, points):
        q = np.asarray(points, float) @ self.turn.T + self.shift
        q = q[:, :2] / q[:, 2:]
        return q * (1 + self.bend * (q ** 2).sum(1, keepdims=True)) * self.f + [639.5, 359.5]

    def viewpoint(self):
        """The same viewpoint for the simulator's camera, in the arm's frame and metres."""
        arm = lambda p, move: np.array([p[1] - move * chain.BASE[1], move * chain.BASE[0] - p[0], p[2]])
        eye, ahead = arm(-self.turn.T @ self.shift, 1) / 1000, arm(self.turn.T[:, 2], 0)
        far = -eye[2] / ahead[2]
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance = eye + far * ahead, far
        cam.azimuth, cam.elevation = math.degrees(math.atan2(ahead[1], ahead[0])), math.degrees(math.asin(ahead[2] / np.linalg.norm(ahead)))
        return cam, 2 * math.degrees(math.atan(359.5 / self.f))


def in_picture(cut, colour, x, y):
    """Whether this place of the table is in the part of the photo that was sent to the large model."""
    u, v = Lens(colour)([(x, y, 0.)])[0]
    return bool(cut) and 0 <= (u - cut["left"]) * cut["scale"] <= cut["width"] and 0 <= (v - cut["top"]) * cut["scale"] <= cut["height"]


def circle(x, y, r, z):
    t = np.linspace(0, 2 * np.pi, 72)
    return np.stack([x + r * np.cos(t), y + r * np.sin(t), 0 * t + z], -1)


def box(x0, x1, y0, y1):
    """A rectangle on the table, given in the arm's frame."""
    corners = [chain.to_table(x, y, 0)[:2] for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
    line = np.concatenate([np.linspace(a, b, 24, endpoint=False) for a, b in zip(corners, corners[1:])] + [np.array(corners[-1:])])
    return np.c_[line, np.zeros(len(line))]


def reach(cup="small"):
    """How far out the arm takes this mug at once, as a line on the table. The paper is where the mug may stand."""
    (x0, x1, y0, y1), a, far = chain.PAPER, np.linspace(-math.pi / 2, math.pi / 2, 181), steel.REACH if cup == "steel" else pc.REACHED
    points = [(pc.BASE + far * math.cos(t), far * math.sin(t)) for t in a]
    return np.array([[*chain.to_table(x, y, 0)[:2], 0.] for x, y in points if x0 <= x <= x1 and y0 <= y <= y1])


def stands(t):
    """Outline of a thing's floor plan, as the camera program gives it: table frame, closed."""
    if t["kind"] == "can":
        return circle(t["x"], t["y"], t["a"], 0)[:, :2]
    c, s = math.cos(math.radians(t["turn"])), math.sin(math.radians(t["turn"]))
    return np.array([(t["x"] + u * t["a"] * c - v * t["b"] * s, t["y"] + u * t["a"] * s + v * t["b"] * c) for u, v in ((1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1))])


def marked(name, seen, target=None, grip=None):
    """The photo with what was recognised, if anything, and where things should be. Returned as JPEG text."""
    photo = Image.open(REAL / name / f"{name}-colour.png").convert("RGB")
    draw, lens = ImageDraw.Draw(photo), Lens(seen["colour"])

    def line(points, colour, width=4, dashed=False):
        q = [tuple(p) for p in lens(points)]
        for n in range(0, len(q) - 1, 2 if dashed else 1):
            draw.line([q[n], q[n + 1]], fill=colour, width=width)

    line(box(*tray_box()), (30, 120, 220))
    line(reach(seen.get("cup")), (0, 140, 110), 4, True)
    for t in seen.get("things", ()):
        ring = stands(t)
        for high in (0, t["high"] or 0):
            line(np.c_[ring, np.full(len(ring), high)], (150, 70, 200), 3)
    if seen.get("mug"):
        r, h = SIZES[seen["cup"]]
        x, y = seen["x"], seen["y"]
        line(circle(x, y, r, 0), (40, 190, 60))
        line(circle(x, y, r, h), (255, 200, 0))
        pointer(line, x, y, r, seen["handle_deg"], .6 * h, (230, 60, 50))
    for x, y, z in grip or ():
        (u, v), = lens([(*chain.to_table(x, y, 0)[:2], z)])
        draw.ellipse((u - 13, v - 13, u + 13, v + 13), fill=(215, 30, 160), outline="white", width=3)
    if target:
        x, y, a = chain.to_table(*target)
        r = SIZES[seen["cup"]][0]
        line(circle(x, y, r, 0), (235, 110, 0), 5, True)
        pointer(line, x, y, r, a, 0, (235, 110, 0))
    return jpeg(photo.resize(SIZE, Image.LANCZOS))


def pointer(line, x, y, r, deg, z, colour):
    if deg is None:
        return
    at = lambda q, turn: (x + q * math.cos(math.radians(deg + turn)), y + q * math.sin(math.radians(deg + turn)), z)
    line([at(r, 0), at(r + 40, 0)], colour, 5)
    line([at(r + 27, 9), at(r + 40, 0), at(r + 27, -9)], colour, 5)


def jpeg(image):
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=88)
    return b64encode(buf.getvalue()).decode("ascii")


def artist(model, fovy):
    model.vis.global_.fovy, model.vis.global_.offwidth, model.vis.global_.offheight = fovy, *SIZE
    return mujoco.Renderer(model, height=SIZE[1], width=SIZE[0])


def simulated(true, view, cup="small", things=()):
    """The table as the simulator has it, from the photo's viewpoint."""
    if cup == "steel" or things:
        way = steel.HOOKS[0] if cup == "steel" else gentle.WAYS[1]
        gentle.use(way)
        task = gentle.setting(dict(way, others=[t[:10] for t in things]) if things else way, true)
        model, data = gentle.scene(task, task["initial_qpos_rad"], true[2])
        with artist(model, view[1]) as renderer:
            return mug_demo.image(renderer, data, view[0])
    session = ct.session_for(oc.SMALL, true[2], {"body": oc.HIGH_GRASP})
    task = dict(session.task, tray_xy_m=chain.TRAY)
    z = task["cylinder"]["initial_center_world_m"][2]
    task["cylinder"] = dict(task["cylinder"], initial_center_world_m=[true[0] / 1000, true[1] / 1000, z])
    model, data = mug.scene(task["model"], task, true[2])
    with artist(model, view[1]) as renderer:
        return mug_demo.image(renderer, data, view[0])


def keep(row):
    """One line for every answer the page gave, beside the photos. Without this a round with a real mug leaves no evidence but the photo."""
    with (REAL / "page-log.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(dict(at=time.strftime("%Y-%m-%dT%H:%M:%S"), **row), ensure_ascii=False, default=float) + "\n")


class Table:
    """One photo at a time. Every answer carries a new token; an old page cannot start a motion."""

    def __init__(self, rng=None, each=map, astra=None):
        self.rng, self.token, self.pose, self.each, self.astra, self.told = rng or random.Random(), None, None, each, astra, None
        self.true = self.verdict = self.view = self.photo = self.heard = self.stood = self.cup = None  # stood: seen and true places before anything was moved
        self.rows, self.names, self.kept, self.real = [], [], set(), []                     # the other things: as seen, what they are called, which must not be pushed, as they stand in the simulator

    def handle(self, req, send):
        def told(row):
            if row.get("status"):
                keep(dict(action=req["action"], photo=self.photo, pose=self.pose, true=self.true, target=(self.verdict or {}).get("target"), way={k: v for k, v in ((self.verdict or {}).get("way") or {}).items() if k not in ("route", "come", "go", "path", "way", "others")}, suit=(self.verdict or {}).get("suit"), heard=self.heard, astra=self.told,
                          **{k: v for k, v in row.items() if k not in ("photo", "simulation", "token")}))
            send(row)
        try:
            self.act(req, told)
        except ValueError as error:
            keep(dict(action=req.get("action"), photo=self.photo, status="error", message=str(error)))
            raise

    def act(self, req, send):
        action = req.get("action")
        if action == "sign_in" and self.astra:                                            # leaves the photo and the verdict as they are
            return send(dict(step="done", signed_in=azure_sign_in.sign_in(lambda line: send(dict(step="sign_in", model=line)))))
        if action not in ("look", "shoot", "empty", "follow", "say", "confirm"):
            raise ValueError("未知操作。")
        if action in ("follow", "confirm") and (not self.token or req.get("token") != self.token):
            raise ValueError("页面状态已过期，请重新选一张照片。")
        verdict, self.token = self.verdict, secrets.token_urlsafe(18)
        if action == "say":                                                              # the mug as it stood in the photo, judged again
            if not self.stood:
                raise ValueError("请先选一张能认出杯子的照片，或者拍一张。")
            self.verdict, (self.pose, self.true, self.rows, self.names, self.kept, self.real) = None, self.stood
            self.listen(req, send)
            return self.decide(send, None)
        if action == "confirm":
            if not verdict or not verdict["go"]:
                raise ValueError("还没有判断为“能做”，不能动手。")
            self.verdict = None
            return self.move(req, send, verdict)
        if action == "follow":
            if not verdict or not verdict["target"] and not verdict.get("take"):
                raise ValueError("现在没有可以照做的提示。")
            if verdict["target"]:
                self.true = chain.followed(self.true, self.pose, verdict["target"], self.rng)
            if verdict.get("take"):
                left = [k for k in range(len(self.rows)) if k not in verdict["take"]]
                self.names, self.real, self.kept = [self.names[k] for k in left], [self.real[k] for k in left], {n for n, k in enumerate(left) if k in self.kept}
            self.look()
            self.stood = self.standing()
            return self.decide(send, None)
        self.verdict = self.pose = self.true = self.photo = self.told = self.stood = None
        name = req.get("photo")
        if action == "empty":
            send(dict(step="shoot"))
            self.photo = name = shoot("empty")
            got, why = check_empty(name)
            return send(dict(status="refused" if why else "empty", photo=marked(name, got), token=self.token, camera_height_mm=got["camera_height_mm"], areas=got["areas"],
                             message=why or "空桌面拍好了。请看一眼照片：蓝框和绿框都要在纸上，纸上没有别的东西。没问题就放上杯子，点“拍一张”。"))
        if action == "shoot":
            send(dict(step="shoot"))
            name = shoot()
        elif name not in [p["name"] for p in photos()]:
            raise ValueError("没有这张照片。")
        self.photo = name
        send(dict(step="see", photo_name=name, photos=photos()))
        self.listen(req, send)
        begin, seen = time.monotonic(), see(name)
        shown = dict(seen=dict(cup=seen.get("cup"), empty=seen["empty"], turned_deg=seen["turned_deg"], raised_mm=seen["raised_mm"], seconds=round(time.monotonic() - begin, 1)), photo=marked(name, seen))
        stop = ("相机的高度或角度和拍空桌面时不一样了。请拿走杯子，先点“拍空桌面”，再放回来拍。" if abs(seen["raised_mm"]) > RAISED or seen["turned_deg"] > TURNED
                else "没有认出这两只杯子中的任何一只。请把杯子放在纸上，再拍一张。" if not seen["mug"] else "")
        if not stop:
            whose, self.cup = "nobody", seen["cup"]
            gentle.use(dict(cup=self.cup))                                               # depth and weight are reckoned for this mug from here on
            if self.astra and req.get("model", True):
                send(shown)
                self.told = model_look(name, seen, self.astra, send)
            depth, (seen["handle_deg"], whose) = seen["handle_deg"], ask_astra.together(seen["handle_deg"], self.told)
            if self.told:
                shown["model"] = model_words(self.told, depth, whose)
            if whose == "model":
                shown["photo"] = marked(name, seen)
            shown["signed_out"] = signed_out(self.told)
            found = seen.get("things", [])
            seen["things"] = among_page.believed(seen, self.told, lambda x, y: in_picture(self.told.get("cut"), seen["colour"], x, y))
            if len(seen["things"]) < len(found):
                shown.update(photo=marked(name, seen), model=shown["model"] + "桌面有一处和拍空桌面时不一样，量不出高度；大模型看过，说那里没有东西，就当作空的。")
            self.rows, self.names, self.kept, lost = among_page.from_photo(seen, self.told)
            stop = ("桌面和拍空桌面时不一样了，分不清哪些是东西。请把桌上的东西都拿走，点“拍空桌面”，再放回来拍。" if among_page.changed(seen, self.rows)
                    else f"桌上还有{among_page.listed(lost)}，照片里量不出它占多大地方，怕撞到。请先拿走，再拍一张。" if lost
                    else "桌上还有别的东西，没有认出是什么，怕撞到。请先拿走，再拍一张。" if seen["other"] and not self.rows
                    else "深度相机和大模型看到的把手方向不一样，不敢动。请把杯子稍微转一下，再拍一张。" if whose == "contradiction"
                    else "看不出把手朝哪边，可能被杯子挡住了，或者太靠照片上边。请把把手转到左边或右边，或者把杯子往下挪一点，再拍一张。" if whose == "nobody" else "")
        if stop:
            return send(dict(shown, status="refused", message=stop, token=self.token))
        self.view = Lens(seen["colour"]).viewpoint()
        self.pose = chain.to_arm(seen["x"], seen["y"], seen["handle_deg"])
        e = [self.rng.gauss(0, s) for s in (chain.ERROR[0], chain.ERROR[0], chain.ERROR[1])]
        self.true = self.pose[0] - e[0], self.pose[1] - e[1], (self.pose[2] - e[2]) % 360
        self.rub = self.rng.uniform(.5, 1.5)                                              # how slippery: the arm is not told
        self.real = among_page.for_real(self.rows, self.names, self.rng)
        self.stood = self.standing()
        self.decide(send, (name, seen), shown)

    def standing(self):
        return self.pose, self.true, self.rows, self.names, self.kept, self.real

    def look(self):
        """Once more, after something was moved."""
        self.pose = chain.seen(self.true, self.rng)
        self.rows = among.look(self.real, self.rng)

    def plan(self, left=None, heavy=False, tired=()):
        if self.rows or tired:
            return among_page.plan(self.pose, self.rows, self.each, self.told_of_mug(), self.cup, heavy, self.kept, tired)
        return mug_plan.plan(self.pose, self.each, self.told_of_mug(), self.cup, left, heavy)

    def words(self, v):
        return among_page.words(v, self.rows, self.names, "" if v["kind"] == "shove" else mug_plan.words(self.pose, v)) if self.rows else mug_plan.words(self.pose, v)

    def listen(self, req, send):
        """The one sentence, understood by the large model or, without it, by single words."""
        text, self.heard = str(req.get("say") or "").strip()[:100], None
        if not text:
            return send(dict(step="heard", heard=""))
        send(dict(step="hear", heard="正在听懂这句话"))
        got = {}
        if self.astra and req.get("model", True):
            try:
                got = said.ask(self.astra, text)
            except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as error:
                got = dict(error=str(error)[:200])
        self.heard = dict(got.get("got") or said.by_words(text), sentence=text, by_model=bool(got.get("got")), **{k: got[k] for k in ("error", "jpy", "prompt_tokens", "completion_tokens") if k in got})
        send(dict(step="heard", heard=said.reply(self.heard, self.heard["by_model"])))

    def told_of_mug(self):
        return said.TOLD[self.heard["inside"]] if self.heard else ""

    def fill(self, choice):
        """What is really in the simulated mug, as a share of the weight of the empty one; the arm is not told."""
        told, most = self.told_of_mug(), steel.FULL if self.cup == "steel" else gentle.FULL
        if choice == "as_said":
            return {"empty": 1., "hot": most}.get(told) or self.rng.uniform(1.2 if told else 1., most)
        return dict(empty=1., half=(1 + most) / 2, full=most)[choice]

    def decide(self, send, photo, shown=None):
        send(dict(shown or {}, step="judge", **self.place()))
        if self.heard and not self.heard["move"]:
            self.verdict = dict(go=False, kind="stop", way=None, target=None)
            return send(dict(step="done", status="refused", token=self.token, simulation=simulated(self.true, self.view, self.cup, self.real), message="你说先别动，所以不动手。想让它搬的时候，再说一句。", **({"photo": marked(*photo)} if photo else {})))
        self.verdict = v = self.plan()
        row = dict(step="done", status=v["kind"] if v["go"] else "change", token=self.token, simulation=simulated(self.true, self.view, self.cup, self.real), tried=v["tried"],
                   message=self.words(v), **self.place())
        if not v["go"]:
            row.update(why=mug_plan.WHY[v["why"]], can_follow=bool(v["target"] or v.get("take")))
        if photo:
            row["photo"] = marked(*photo, target=v["target"], grip=v["way"] and v["kind"] != "shove" and mug_plan.pinch(self.pose, v["way"]))
        send(row)

    def place(self):
        x, y, yaw = self.pose
        return dict(ahead_mm=round(x), left_mm=round(y), handle_deg=round(chain.signed(yaw)))

    def move(self, req, send, verdict):
        speed = req.get("speed", 2)
        if speed not in (1, 2, 4):
            raise ValueError("请选择 1、2 或 4 倍速。")
        if req.get("inside", "as_said") not in ("as_said", "empty", "half", "full"):
            raise ValueError("请选择杯子里其实装了多少。")
        told, physics, wrong = self.told_of_mug(), (self.rub, self.fill(req.get("inside", "as_said"))), self.rng.uniform(-suit.ERROR_NM, suit.ERROR_NM)
        cam, fovy = self.view

        def film(run, part):
            """Do one motion and send its pictures."""
            box = {}

            def watch(model, data, phase):
                if "renderer" not in box:
                    box.update(renderer=artist(model, fovy), start=time.monotonic() - data.time / speed, last=-1.)
                if data.time - box["last"] < speed / 15:
                    return
                box["last"] = data.time
                frame = mug_demo.image(box["renderer"], data, cam)
                time.sleep(max(0, box["start"] + data.time / speed - time.monotonic()))
                send(dict(step="move", simulation=frame, phase=phase, part=part, seconds=round(data.time, 2)))

            try:
                return run(watch)
            finally:
                if "renderer" in box:
                    box["renderer"].close()

        facts = dict(put_off_mm=round(math.dist(self.pose[:2], self.true[:2]), 1), put_off_deg=round(abs(chain.signed(self.pose[2] - self.true[2])), 1))
        end = lambda good, message: send(dict(facts, step="done", status="completed" if good else "failed", message=message, token=self.token))
        felt = "peak_n", "rise_mm", "tilt", "touch_mm_s", "inside"
        room = suit.deep_mm() - suit.depth(suit.MUG_KG * physics[1]) if physics[1] > 1 else None      # mm from the water to the rim
        if room:
            facts["room_mm"] = round(room)
        spilled, heavy, pushed, gone, most = False, False, [], [], among.GOES if self.rows else steel.GOES if self.cup == "steel" else 4
        for go in range(most):                      # as in gentle.both and steel.one
            if go:
                self.look()
                send(dict(step="again", shoved=verdict["kind"] == "shove", missed=got["why"] == "missed", blocked=got["why"] == "blocked", slipped=got["why"] == "slipped", heavy=got["why"] == "heavy", askew=got["why"] == "askew" and round(got["hung"]), behind=got["why"] == "left behind", moved=verdict["kind"] == "push", hauled=verdict["kind"] == "haul", **self.place()))
                verdict = self.plan(most - go, heavy, among.worn(gone))
                if not verdict["go"] and got["why"] == "heavy":                          # and no way to bring it nearer
                    break
                if not verdict["go"]:                                                   # the mug stands on the table: a person may help and the arm goes on from there
                    self.verdict, self.stood = verdict, self.standing()
                    return send(dict(facts, step="done", status="change", token=self.token, simulation=simulated(self.true, self.view, self.cup, self.real), why=mug_plan.WHY[verdict["why"]], can_follow=bool(verdict["target"] or verdict.get("take")),
                                     message="重新看了一眼，没有把握往下做，停下了。杯子好好地站在桌上。" + self.words(verdict), **self.place()))
            pull = verdict["kind"] != "take"
            before = self.true
            move = {"take": "lift", "pull": "drag"}.get(verdict["kind"], verdict["kind"])
            got = film(lambda watch: among.play(move, verdict["way"], verdict.get("suit"), self.pose, self.true, self.real, physics, wrong, self.rows, watch, among.eye(self.rng)), verdict["kind"])
            got = dict(got, peak_n=max(got["peak_n"], got.get("hand_n", 0)))                     # the open hand on what it came to hold counts as well
            gone.append(dict(way=verdict["way"], why=got["why"]))
            if got["why"] in ("askew", "left behind", "blocked"):
                facts["again"] = facts.get("again", 0) + 1
            spilled |= bool(room) and got["rise_mm"] > room
            self.true = got["pose"]
            facts.update({k: max(facts.get(k, 0), got[k]) for k in felt}, goes=go + 1, missed=facts.get("missed", 0) + (got["why"] == "missed"))       # the worst of all goes
            if got.get("things"):
                self.real = [(*t[:1], *p[:3], *t[4:7], p[3], *t[8:]) for t, p in zip(self.real, got["things"])]
                facts["thing_n"] = max(facts.get("thing_n", 0), got["thing_n"])
                if among.fallen(got) or got["knocked_mm"] > among.KEPT_MM:
                    return end(False, "碰倒或者碰开了旁边的东西，停下了。")
            if move == "shove":
                pushed.append(verdict["way"]["thing"])
                if not got["ok"] or pushed.count(pushed[-1]) == among.PUSHES:            # it did not go as thought, or still is in the way: not again
                    self.kept = self.kept | {pushed[-1]}
            if verdict["kind"] in ("haul", "push", "shove"):
                many = dict(push="pushes", haul="hauls", shove="shoves")[verdict["kind"]]
                facts[many] = facts.get(many, 0) + 1
            if verdict["kind"] == "pull":
                facts["pulled_mm"] = round(facts.get("pulled_mm", 0) + math.dist(got["pose"][:2], before[:2]))
            if got["end_tilt"] >= oc.TILT_DEG:
                return end(False, "杯子歪倒了，停下了。")
            if not pull and got["why"] not in suit.LOOK_AGAIN:
                if heavy or self.cup != "steel" or not steel.nearer_first(got, steel.polar(self.pose)[0]):
                    break
                heavy = True                                                            # too heavy for so far away: first nearer
        if pull or got["why"] in suit.LOOK_AGAIN:
            return end(False, f"试了{'一二三四五六七'[most - 1]}次还没有搬成，停下了。杯子好好地站在桌上。")
        if got["why"] == "heavy":
            return send(dict(facts, step="done", status="put_back", token=self.token, message=f"提起来掂了一下，约 {1000 * got['kg']:.0f} 克。手臂伸到托盘那么远就举不动了，所以放回了桌上，没有硬搬。请倒掉一些，再让它搬。"))
        facts.update(off_mm=got["off_mm"], hard=facts["peak_n"] > oc.HARD_N)
        facts.update(reason=suit.words(told, verdict["suit"], got), took_s=got["took_s"])
        first = "、".join(f"{word}{facts[k]}次" for k, word in (("shoves", "推开挡路的东西"), ("pushes", "推着杯身转了"), ("hauls", "勾着把手拖近了")) if k in facts)
        once = f"{facts['again']} 次没拿好，退回去重来了。" if "again" in facts else ""
        aside = math.dist(got["beside"], self.pose[:2]) if got.get("beside") else 0
        level = abs(got.get("levelled", 0.))
        once += f"提起来看了一眼，杯子往旁边歪了 {level:.0f}°，转手腕端平了再走。" if level >= 3 else f"提起来看了一眼，杯子挂偏了 {aside:.0f} 毫米，放的时候按杯子改了落点。" if aside >= 5 else ""
        done = once + ("先拉近，再搬。" if "pulled_mm" in facts else f"先{first}，杯子到了好提的位置才提。" if first else "") + "杯子已经放进托盘，托盘托住以后才松手，站得稳。" + ("中途用力磕碰过一次。" if facts["hard"] else "")
        end(got["good"] and not spilled, done if got["good"] and not spilled else "搬到了，可是水晃出来了。" if got["good"] else "没有做好：杯子没有稳稳地站在托盘里。")


class Page(mug_demo.Handler):
    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.send_error(403)
        if self.path == "/photos":
            self.headers_for("application/json")
            return self.wfile.write(json.dumps(photos()).encode())
        files = {"/": (WEB / "index.html", "text/html"), "/app.js": (WEB / "app.js", "text/javascript"),
                 "/page.css": (WEB / "page.css", "text/css"), "/style.css": (mug_demo.WEB / "style.css", "text/css")}
        if self.path not in files:
            return self.send_error(404)
        path, content = files[self.path]
        self.headers_for(content + "; charset=utf-8")
        self.wfile.write(path.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8775)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-model", action="store_true", help="never send anything; the depth camera alone")
    args = parser.parse_args()
    spare_core()
    os.chdir(ROOT)
    astra = None if args.no_model else ask_astra.Astra()
    if astra:
        threading.Thread(target=astra.warm_up, daemon=True).start()
    with ProcessPoolExecutor(12) as pool, ThreadingHTTPServer(("127.0.0.1", args.port), Page) as server:
        server.demo, server.guard, server.host = Table(each=pool.map, astra=astra), threading.Lock(), f"127.0.0.1:{args.port}"
        print(f"http://{server.host}/  Ctrl+C 停止服务", flush=True)
        if not args.no_browser:
            webbrowser.open(f"http://{server.host}/")
        server.serve_forever()
