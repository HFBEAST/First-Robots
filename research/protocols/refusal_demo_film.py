"""Draw the refusal demo from saved joint traces. Read-only replay, mj_forward only."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, WORKERS = 1920, 1080, 30, 5
TOP, VIEW = 92, 1240  # Height of the step bar, width of the 3D view.
INK, GREEN, AMBER, RED, PAPER = "#14344D", "#006B60", "#B4530A", "#C62828", "#F1F5F8"
FONTS = dict(ja=("meiryob.ttc", "meiryo.ttc"), zh=("msyhbd.ttc", "msyh.ttc"))
SPEED = 3

# Shot name and seconds. Every caption below is keyed by these names.
SHOTS = [("title", 4), ("ask", 3.2), ("try_handle", 4), ("try_body", 4), ("advise", 10), ("turn", 4.5), ("again", 5.2),
         ("confirm", 2), ("run", None), ("done", 4), ("end", 10)]

TEXT = dict(
    ja=dict(
        title="できないときは断り、\n直し方を伝えるロボットアーム", subtitle="SO-101  ·  MuJoCo シミュレーション（実機では未検証）",
        steps=["頼む", "試して断る", "直し方を伝える", "人が直す", "やり直して完了"],
        who=dict(user="人", llm="言語モデル Astra", program="プログラム"),
        tag="シミュレーション", virtual="仮想の試し動作",
        caption=dict(ask="いつもの話し言葉で頼む", try_handle="取っ手をつかむ案：下ろす途中で、指がカップの胴に当たる",
                     try_body="胴をつかむ案：下ろす途中で、指が取っ手に当たる", advise="断るだけでなく、確かめた直し方を伝える",
                     turn="人がカップを回す（動きはイメージ）。言われた向きから約4°ずれている", again="もう一度カメラで見て、仮想で試し直す",
                     confirm="人が許可してから、はじめて動く", run="本番の動作（3倍速）", done="トレーがカップを支えていることまで確認"),
        chat=dict(ask="カップをトレーに片付けて", llm="やること：カップ → トレー\n判断：今の向きではできない",
                  refuse="どちらのつかみ方も、\n下ろす途中でぶつかります。\nアームは動かしていません。",
                  advise="取っ手を、上から見て時計回りに\n約60°回してください。\n終わったら「もう一度見て」と\n言ってください。",
                  again="もう一度見て", ready="この向きなら、胴をつかんで\nトレーに置けます。\n動かしてよいですか？",
                  confirm="実行", done="トレーに置きました。\n中心からのずれは {error:.1f} mm"),
        end_title="初めて見る 80 通りの置き方で確かめた結果",
        end=[("52", "通りで「できない」と断った"), ("50", "通りで直し方を伝えた"), ("44", "通りは、直すと最後まで完了")],
        end_note="直しても完了しなかった 6：実行中に衝突 5、見直しで向きが分からず 1。わざと縦横 3 mm・4° ずらして直した。",
        end_rest="断らなかった 28：向きが見えず、置き直しを依頼 23。そのままでできると判断 5。",
        end_limits="シミュレーションのみ。カップは 1 種類。会話は中国語で行い、表示は日本語訳。待ち時間は省略。"),
    zh=dict(
        title="做不到就直说，\n还告诉你怎么改的机械臂", subtitle="SO-101  ·  MuJoCo 仿真（没有用真机验证）",
        steps=["提要求", "试过再拒绝", "给出改法", "人来调整", "重新来，完成"],
        who=dict(user="人", llm="语言模型 Astra", program="程序"),
        tag="仿真", virtual="虚拟试动作",
        caption=dict(ask="用平常说话的方式提要求", try_handle="试夹杯把：往下伸的途中，夹爪碰到杯身",
                     try_body="试夹杯身：往下伸的途中，夹爪碰到杯把", advise="不只是拒绝，还给出验证过的改法",
                     turn="人把杯子转过去（动作为示意），比建议的朝向偏了约 4°", again="用相机重新看，再在虚拟里试一遍",
                     confirm="人同意以后才会动", run="正式执行（3 倍速）", done="确认托盘托住了杯子，才算完成"),
        chat=dict(ask="帮我把杯子收到托盘里", llm="任务：杯子 → 托盘\n判断：现在的朝向做不到",
                  refuse="两种夹法往下伸时都会碰撞。\n机械臂没有动。",
                  advise="请把杯把顺时针转约 60°\n（从上往下看）。\n转好后说“重新观察”。",
                  again="重新观察", ready="这个朝向可以夹杯身，\n放到托盘里。确认执行吗？",
                  confirm="确认执行", done="已放进托盘，偏离盘心 {error:.1f} mm。"),
        end_title="用 80 种没试过的摆法检验",
        end=[("52", "种判断做不到，直接拒绝"), ("50", "种给出了改法"), ("44", "种照做后顺利完成")],
        end_note="照做后没完成的 6 种：执行时碰撞 5 种，重新观察时看不清 1 种。照做时故意横竖各偏 3 毫米、转偏 4 度。",
        end_rest="没有拒绝的 28 种：看不清杯把、请人调整 23 种，判断可以直接做 5 种。",
        end_limits="只在仿真里做过，只有一种杯子。等待时间已剪掉。"))

STEP_OF = dict(ask=0, try_handle=1, try_body=1, advise=2, turn=3, again=4, confirm=4, run=4, done=4)


def ease(x):
    x = min(max(x, 0.), 1.)
    return x * x * (3 - 2 * x)


@lru_cache
def font(lang, size, bold=True):
    return ImageFont.truetype(FONTS[lang][0 if bold else 1], size)


def wrap(text, face, width):
    lines = []
    for part in text.split("\n"):
        line = ""
        for char in re.findall(r"[0-9A-Za-z.°]+|.", part):
            if face.getlength(line + char) > width and char not in "、。，．？！」”）)":
                lines.append(line)
                line = ""
            line += char
        lines.append(line)
    return lines


class Film:
    def __init__(self, stem, lang):
        self.lang, self.text = lang, TEXT[lang]
        self.log = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(stem.with_suffix(".npz")) as data:
            self.traces = {k: data[k] for k in data.files}
        sims = self.log["simulations"]
        ask, again, confirm = (next(r for r in self.log["turns"] if r["action"] == a and r.get("text") == t)["simulations"]
                               for a, t in (("ask", self.log["turns"][1]["text"]), ("ask", "重新观察"), ("confirm", None)))
        pick = lambda ids, part: next(i for i in ids if sims[i]["zone"] == "托盘" and sims[i]["part"] == part)
        self.handle, self.body, self.passed, self.real = pick(ask, "杯把"), pick(ask, "杯身"), pick(again, "杯身"), confirm[0]
        assert sims[self.passed]["reason"] == sims[self.real]["reason"] == "pick_place_completed" and sims[self.real]["execute"]
        self.error = sims[self.real]["error_m"] * 1000
        before, after = self.log["turns"][1]["scene"], self.log["turns"][3]["scene"]
        self.poses = [(p["cupX"] / 1000, p["cupY"] / 1000, p["yaw"]) for p in (before, after)]

        from first_robots.mug import scene
        task = json.loads(Path("config/sim_pick_place.json").read_text(encoding="utf-8"))
        task["tray_xy_m"] = (before["trayX"] / 1000, before["trayY"] / 1000)
        self.model, self.data = scene(task["model"], task, 0)
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = W, H
        self.model.vis.quality.offsamples = 8
        self.rest = np.array(task["initial_qpos_rad"], dtype=float)
        self.cup_z = self.qpos(self.handle)[0, 8]
        self.renderers = {}
        run_time = self.span(self.real)[1] - self.span(self.real)[0]
        self.shots, t = {}, 0.
        for name, length in SHOTS:
            length = run_time / SPEED + .4 if length is None else length
            self.shots[name] = (t, length)
            t += length
        self.length = t
        at = lambda shot, delay: self.shots[shot][0] + delay
        say = self.text["chat"]
        self.chat = [(at("ask", .6), "user", say["ask"], INK), (at("advise", .2), "llm", say["llm"], "#5B4B8A"),
                     (at("advise", 1.8), "program", say["refuse"], RED), (at("advise", 4.2), "program", say["advise"], AMBER),
                     (at("again", .2), "user", say["again"], INK), (at("again", 3.9), "program", say["ready"], GREEN),
                     (at("confirm", .7), "user", say["confirm"], INK),
                     (at("done", .3), "program", say["done"].format(error=self.error), GREEN)]

    def qpos(self, i):
        return self.traces[f"s{i}_qpos"]

    def span(self, i):
        """Simulated time from the first arm motion to the end."""
        times, phases = self.traces[f"s{i}_time"], self.traces[f"s{i}_phase"]
        return times[np.flatnonzero(phases == "pregrasp")[0]], times[-1]

    def idle(self, x=0.):
        """Arm at rest with the mug between the two placements."""
        (x0, y0, a0), (x1, y1, a1) = self.poses
        half = math.radians(a0 + x * (a1 - a0)) / 2
        return np.r_[self.rest, x0 + x * (x1 - x0), y0 + x * (y1 - y0), self.cup_z, math.cos(half), 0, 0, math.sin(half)]

    def moving(self, i, seconds):
        begin, end = self.span(i)
        return self.qpos(i)[min(np.searchsorted(self.traces[f"s{i}_time"], begin + seconds), len(self.qpos(i)) - 1)]

    def touching(self, i):
        """Points of exactly the contacts the precheck recorded as forbidden. Allowed finger contact is not marked."""
        self.data.qpos[:] = self.traces[f"s{i}_blocked"][-1]
        mujoco.mj_forward(self.model, self.data)
        name = lambda g: self.model.geom(g).name or int(g)
        recorded = self.log["simulations"][i]["last_checkpoint"][0]["blocking_contacts"]
        pairs = {frozenset(row[:2]) for row in recorded}
        points = [c.pos.copy() for c in self.data.contact if frozenset((name(c.geom1), name(c.geom2))) in pairs]
        assert len(points) == len(recorded)
        return points

    def view(self, qpos, camera, size=(VIEW, H - TOP), marks=(), arrow=0.):
        if size not in self.renderers:
            self.renderers[size] = mujoco.Renderer(self.model, height=size[1], width=size[0])
        renderer = self.renderers[size]
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = camera[:3]
        cam.distance, cam.azimuth, cam.elevation = camera[3:]
        renderer.update_scene(self.data, cam)
        scene = renderer.scene

        def add(kind, size3, pos, mat, rgba):
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, kind, np.array(size3, float), np.array(pos, float), np.array(mat, float).ravel(), np.array(rgba, np.float32))
            geom.emission = .6
            scene.ngeom += 1
            return geom

        if arrow > 0:
            x, y, a0 = self.poses[0]
            target = self.log["advice_target_deg"]
            spot = lambda a, r: np.array([x + r * math.cos(math.radians(a)), y + r * math.sin(math.radians(a)), .012])
            angles = np.linspace(a0, a0 + arrow * (target - a0), 25)
            for p, q in zip(angles[:-1], angles[1:]):
                geom = add(mujoco.mjtGeom.mjGEOM_CAPSULE, [1] * 3, [0] * 3, np.eye(3), [1, .82, .1, 1])
                mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, .0045, spot(p, .112), spot(q, .112))
            tip = add(mujoco.mjtGeom.mjGEOM_ARROW, [1] * 3, [0] * 3, np.eye(3), [1, .82, .1, 1])
            mujoco.mjv_connector(tip, mujoco.mjtGeom.mjGEOM_ARROW, .009, spot(angles[-1] + 4, .112), spot(angles[-1] - 12, .110))
            if arrow >= 1:
                c, s = math.cos(math.radians(target)), math.sin(math.radians(target))
                add(mujoco.mjtGeom.mjGEOM_BOX, [.030, .014, .046], [x + .053 * c, y + .053 * s, .06], [[c, -s, 0], [s, c, 0], [0, 0, 1]], [1, .82, .1, .38])
        image = Image.fromarray(renderer.render())
        if len(marks):
            # A ring on the picture, because the finger itself hides the touching point.
            eyes = scene.camera
            mean = lambda key: (np.array(getattr(eyes[0], key)) + np.array(getattr(eyes[1], key))) / 2
            ahead, up = mean("forward"), mean("up")
            away = np.mean(marks, axis=0) - mean("pos")
            scale = eyes[0].frustum_near / eyes[0].frustum_top * size[1] / 2 / (away @ ahead)
            x, y = size[0] / 2 + away @ np.cross(ahead, up) * scale, size[1] / 2 - away @ up * scale
            pen = ImageDraw.Draw(image)
            for radius, color, width in ((49, "white", 13), (46, "#E51C23", 8)):
                pen.ellipse([x - radius, y - radius, x + radius, y + radius], outline=color, width=width)
        return image

    WIDE = (.27, -.01, .10, .80, 148, -32)
    CLOSE = (.355, .0, .085, .42, 205, -30)
    HIGH = (.345, -.01, .03, .62, 180, -62)

    def blend(self, a, b, x):
        return tuple(np.array(a) + ease(x) * (np.array(b) - np.array(a)))

    def attempt(self, i, t, length, start):
        """The rejected preview: approach, then the exact sampled path up to the touching pose."""
        path = self.traces[f"s{i}_blocked"]
        approach, down = 1.3, 1.1
        begin = self.span(i)[0]
        whole = self.traces[f"s{i}_time"][-1] - begin
        touch = t >= approach + down
        qpos = (self.moving(i, whole * t / approach) if t < approach else
                path[min(int((t - approach) / down * len(path)), len(path) - 1)])
        camera = self.blend(start, self.CLOSE, t / (approach + .4))
        return self.view(qpos, camera, marks=self.touching(i) if touch else ())

    def frame3d(self, name, t, length):
        if name == "ask":
            return self.view(self.idle(), self.WIDE)
        if name == "try_handle":
            return self.attempt(self.handle, t, length, self.WIDE)
        if name == "try_body":
            return self.attempt(self.body, t, length, self.CLOSE)
        if name == "advise":
            return self.view(self.idle(), self.blend(self.CLOSE, self.HIGH, t / 1.2), arrow=ease((t - 4.2) / 1.4))
        if name == "turn":
            return self.view(self.idle(ease((t - .4) / 2.8)), self.HIGH, arrow=1.)
        if name == "again":
            camera = self.blend(self.HIGH, self.WIDE, (t - .6) / 1.)
            if not 1.3 <= t < 3.8:
                return self.view(self.idle(1.), camera)
            begin, end = self.span(self.passed)
            return self.view(self.moving(self.passed, (end - begin) * min((t - 1.3) / 2., 1.)), camera)
        if name == "confirm":
            return self.view(self.idle(1.), self.WIDE)
        if name == "run":
            return self.view(self.moving(self.real, t * SPEED), self.WIDE)
        return self.view(self.qpos(self.real)[-1], self.blend(self.WIDE, (.355, -.10, .06, .50, 160, -34), t / 1.5))

    def panel(self, frame, t):
        """Conversation, newest at the bottom, scrolled up when it no longer fits."""
        pen = ImageDraw.Draw(frame)
        pen.rectangle([VIEW, TOP, W, H], fill=PAPER)
        face, small = font(self.lang, 31), font(self.lang, 23)
        left, right, pad, step = VIEW + 36, W - 36, 22, 46
        blocks = []
        for at, who, text, color in self.chat:
            if t >= at:
                lines = wrap(text, face, 520)
                blocks.append((ease((t - at) / .3), who, lines, color, 34 + 2 * pad + step * len(lines) + 24))
        total = sum(b[0] * b[4] for b in blocks)
        y = TOP + 26 - max(0., total - (H - TOP - 40))
        layer = Image.new("RGB", (W - VIEW, H - TOP), PAPER)
        pen = ImageDraw.Draw(layer)
        for shown, who, lines, color, height in blocks:
            top = y - TOP + 34
            width = max(face.getlength(line) for line in lines) + 2 * pad + 8
            user = who == "user"
            x0 = (right - width if user else left) - VIEW + (1 - shown) * (30 if user else -30)
            box = [x0, top, x0 + width, top + 2 * pad + step * len(lines)]
            label = self.text["who"][who]
            pen.text((x0 + width - small.getlength(label) if user else x0, top - 34), label, font=small, fill=color)
            pen.rounded_rectangle(box, 16, fill=color if user else "white", outline=color, width=3)
            for k, line in enumerate(lines):
                pen.text((x0 + pad + 4, top + pad + step * k - 1), line, font=face, fill="white" if user else INK)
            y += shown * height
        frame.paste(layer, (VIEW, TOP))

    def steps(self, frame, active):
        pen = ImageDraw.Draw(frame)
        pen.rectangle([0, 0, W, TOP], fill=INK)
        face, x = font(self.lang, 30), 36
        for k, label in enumerate(self.text["steps"]):
            text = f"{k + 1}  {label}"
            width = face.getlength(text) + 44
            on = k == active
            pen.rounded_rectangle([x, 18, x + width, TOP - 18], 28, fill="#FFD21A" if on else None, outline=None if on else "#5F7E94", width=2)
            pen.text((x + 22, 25), text, font=face, fill=INK if on else "#A9BECD" if k > active else "white")
            x += width + 16
        tag = f"SO-101 · {self.text['tag']}"
        pen.text((W - 36 - font(self.lang, 24).getlength(tag), 30), tag, font=font(self.lang, 24), fill="#C9D8E3")

    def card(self, qpos, camera, dim):
        back = self.view(qpos, camera, size=(W, H))
        return Image.blend(back, Image.new("RGB", (W, H), "#0B2233"), dim)

    def draw(self, t):
        t = min(t, self.length - 1e-6)
        name = next(n for n, (begin, length) in self.shots.items() if begin <= t < begin + length)
        begin, length = self.shots[name]
        local = t - begin
        say, lang = self.text, self.lang
        if name == "title":
            frame = self.card(self.idle(), self.WIDE, .72)
            pen = ImageDraw.Draw(frame)
            for k, line in enumerate(say["title"].split("\n")):
                pen.text((W / 2, 400 + 110 * k), line, font=font(lang, 78), fill="white", anchor="mm")
            pen.text((W / 2, 660), say["subtitle"], font=font(lang, 36, False), fill="#C9D8E3", anchor="mm")
            return frame
        if name == "end":
            frame = self.card(self.qpos(self.real)[-1], self.WIDE, .82)
            pen = ImageDraw.Draw(frame)
            pen.text((W / 2, 170), say["end_title"], font=font(lang, 54), fill="white", anchor="mm")
            for k, (number, label) in enumerate(say["end"]):
                if local > .5 + .7 * k:
                    pen.text((620, 330 + 140 * k), number, font=font(lang, 110), fill="#FFD21A", anchor="rm")
                    pen.text((670, 338 + 140 * k), label, font=font(lang, 48), fill="white", anchor="lm")
            for k, note in enumerate((say["end_note"], say["end_rest"], say["end_limits"])):
                pen.text((W / 2, 810 + 68 * k), note, font=font(lang, 31, False), fill="#E3ECF2", anchor="mm")
            return frame
        frame = Image.new("RGB", (W, H), PAPER)
        shot = self.frame3d(name, local, length)
        virtual = name in ("try_handle", "try_body") or (name == "again" and 1.3 <= local < 3.8)
        if virtual:
            shot = Image.blend(shot, Image.new("RGB", shot.size, "#7FA8FF"), .22)
        frame.paste(shot, (0, TOP))
        pen = ImageDraw.Draw(frame, "RGBA")
        if virtual:
            pen.rectangle([5, TOP + 5, VIEW - 6, H - 6], outline="#2F5BD0", width=8)
            label, face = say["virtual"], font(lang, 32)
            pen.rounded_rectangle([34, TOP + 34, 34 + face.getlength(label) + 44, TOP + 96], 14, fill="#2F5BD0")
            pen.text((56, TOP + 42), label, font=face, fill="white")
        caption = say["caption"][name]
        size = 36
        while font(lang, size).getlength(caption) > VIEW - 110:
            size -= 1
        face = font(lang, size)
        width = face.getlength(caption) + 56
        pen.rounded_rectangle([(VIEW - width) / 2, H - 116, (VIEW + width) / 2, H - 40], 16, fill=(11, 34, 51, 225))
        pen.text((VIEW / 2, H - 79), caption, font=face, fill="white", anchor="mm")
        self.panel(frame, t)
        self.steps(frame, STEP_OF[name])
        return frame


def encode(stem, lang, first, last, path):
    movie = Film(stem, lang)
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-threads", "2", "-preset", "slow", "-crf", "23", "-pix_fmt", "yuv420p", str(path)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for k in range(first, last):
            proc.stdin.write(movie.draw(k / FPS).tobytes())
        proc.stdin.close()
        if proc.wait(timeout=300):
            raise RuntimeError("ffmpeg failed")


def film(stem, lang, stills=None):
    movie = Film(stem, lang)
    if stills:
        stills.mkdir(parents=True, exist_ok=True)
        for name, (begin, length) in movie.shots.items():
            movie.draw(begin + length * .93).save(stills / f"{lang}-{name}.png")
        return print({k: (round(b, 1), round(n, 1)) for k, (b, n) in movie.shots.items()})
    count = round(movie.length * FPS)
    edges = np.linspace(0, count, 3 * WORKERS + 1).astype(int)
    out = stem.with_name(f"{stem.name}-{lang}.mp4")
    with tempfile.TemporaryDirectory() as folder:
        parts = [Path(folder) / f"{k:02d}.mp4" for k in range(len(edges) - 1)]
        with ProcessPoolExecutor(WORKERS) as pool:
            for job in [pool.submit(encode, stem, lang, a, b, p) for a, b, p in zip(edges[:-1], edges[1:], parts)]:
                job.result()
        listing = Path(folder) / "list.txt"
        listing.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts), encoding="utf-8")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy",
                        "-movflags", "+faststart", str(out)], check=True)
    print(out.name, round(movie.length, 1), "s", round(out.stat().st_size / 1e6, 1), "MB")
