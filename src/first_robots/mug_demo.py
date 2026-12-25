"""Single-operator, loopback-only MuJoCo console. No device connections."""
import argparse
from base64 import b64encode
from contextlib import ExitStack
import hashlib
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import threading
import time
import webbrowser
from urllib.parse import urlparse

import mujoco
from PIL import Image

from . import mug, mug_things
from .mug_astra import HELD_SYSTEM, MODEL, STAGED_SYSTEM, VERSION, astra_inference
from .mug_session import MAX_TURNS, MugSession, TrayScene

WEB = Path(__file__).with_name("demo")
# Bounds for the scene editor in mm and degrees, not reachability limits.
FIELDS = {"cupX": (220, 470), "cupY": (-180, 180), "yaw": (0, 359.999),
          "trayX": (210, 550), "trayY": (-240, 240)}
THING_FIELDS = {"x": (150, 500), "y": (-280, 280), "h": (30, 120)}
FOOTPRINT = {"box": (.020, .025), "can": (.025, .025)}  # Half sizes in m.
MAX_THINGS = 4


def fixture(values):
    for key, (low, high) in FIELDS.items():
        value = values.get(key)
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(f"{key} 须在 {low} 与 {high} 之间。")
    if type(values.get("missing")) is not bool:
        raise ValueError("请设置托盘状态。")
    cup = [values["cupX"] / 1000, values["cupY"] / 1000]
    tray = None if values["missing"] else (values["trayX"] / 1000, values["trayY"] / 1000)
    return cup, values["yaw"], tray


def solids(rows):
    """The other things on the simulated table, from the scene editor."""
    if type(rows) is not list or len(rows) > MAX_THINGS:
        raise ValueError(f"桌上最多放 {MAX_THINGS} 件其他东西。")
    out = []
    for n, row in enumerate(rows, 1):
        if type(row) is not dict or row.get("kind") not in FOOTPRINT:
            raise ValueError(f"第 {n} 件东西的种类无效。")
        for key, (low, high) in THING_FIELDS.items():
            if type(row.get(key)) not in (int, float) or not low <= row[key] <= high:
                raise ValueError(f"第 {n} 件东西的{'高度' if key == 'h' else key.upper()} 须在 {low} 与 {high} 之间。")
        x, y, half = row["x"] / 1000, row["y"] / 1000, row["h"] / 2000
        out.append((row["kind"], x, y, half, *FOOTPRINT[row["kind"]], half, 0.))
    return tuple(out)


def named(session):
    """Indices of the simulated things that the advice asks to take away. Only for the picture and the editor."""
    take = [session.seen[k] for k in session.advice["take"]] if session.advice else []
    return [n for n, solid in enumerate(session.things) if any(mug_things.covers(cells, solid) for cells in take)]


def camera(view):
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [.23, 0, .095]
    cam.distance, cam.azimuth, cam.elevation = .93, 140, -34
    if view == "top":
        cam.lookat[:] = [.30, 0, .01]
        cam.distance, cam.azimuth, cam.elevation = .84, 180, -88
    if view == "close":
        cam.lookat[:] = [.34, 0, .065]
        cam.distance, cam.azimuth, cam.elevation = .57, 180, -52
    return cam


def image(renderer, data, cam):
    renderer.update_scene(data, cam)
    buf = BytesIO()
    Image.fromarray(renderer.render()).save(buf, format="JPEG", quality=88)
    return b64encode(buf.getvalue()).decode("ascii")


def scene_image(session, cam):
    if session.held is not None:
        with mujoco.Renderer(session.held.model, height=400, width=640) as renderer:
            return image(renderer, session.held, cam)
    task = dict(session.task, tray_xy_m=session.tray.xy_m, things=session.things)
    xy = session.config["fixture"]["source_xy_m"]
    task["cylinder"] = dict(task["cylinder"], initial_center_world_m=[*xy, task["cylinder"]["initial_center_world_m"][2]])
    model, data = mug.scene(task["model"], task, session.yaw)
    for n in named(session):
        model.geom(f"thing_{n}").rgba = [.86, .20, .15, 1]
    with mujoco.Renderer(model, height=400, width=640) as renderer:
        return image(renderer, data, cam)


def discover_host():
    """Only on explicit --astra startup. Keep the selected endpoint process-local."""
    def az(*args):
        cmd = ["az.cmd" if os.name == "nt" else "az", "cognitiveservices", "account", *args,
               "--only-show-errors", "-o", "json"]
        result = subprocess.run(cmd, capture_output=True, timeout=45)
        if result.returncode:
            raise RuntimeError("无法核对部署，请检查 az login 和资源权限。")
        return json.loads(result.stdout)

    hosts = []
    for account in az("list", "--query", "[?kind=='OpenAI']"):
        deployments = az("deployment", "list", "-n", account["name"], "-g", account["resourceGroup"])
        for item in deployments:
            props = item["properties"]
            if (item["name"] == MODEL and props["model"]["version"] == VERSION
                    and props["provisioningState"] == "Succeeded" and item["sku"]["name"] == "GlobalStandard"):
                hosts.append(urlparse(account["properties"]["endpoint"]).hostname)
    if len(hosts) != 1 or not hosts[0]:
        raise RuntimeError("无法唯一确定 Astra 部署，请设置 AZURE_OPENAI_HOST。")
    return hosts[0]


def cloud(text, context):
    with astra_inference(HELD_SYSTEM if "holding" in context else STAGED_SYSTEM) as (_, infer):
        return infer(text, context)


class Demo:
    def __init__(self, infer=None):
        self.infer = infer
        self.token = None
        self.session = self.shown = self.pose = None

    def handle(self, req, send):
        action = req.get("action")
        if action not in ("reset", "scene", "ask", "cancel", "confirm"):
            raise ValueError("未知操作。")
        pose = (*fixture(req["scene"]), solids(req["scene"].get("things", [])))
        cam = camera(req.get("view"))
        speed = req.get("speed", 1)
        if speed not in (1, 2, 3):
            raise ValueError("请选择 1、2 或 3 倍速。")
        if action == "reset":
            use_ai = req.get("astra", False)
            if use_ai and not self.infer:
                raise ValueError("服务未启用 Astra，请以 --astra 启动。")
            held = req.get("held_check", False)
            if held not in (True, False):
                raise ValueError("持物预测开关只能是开或关。")
            # The precheck is fixed per session so a confirmed plan is always executed under the same check.
            self.session = MugSession(self.infer if use_ai else None, pose[1], contextual=use_ai,
                                      tray=TrayScene(pose[2]), continuous_heading=True, staged=True, held_check=held, tolerant=True, clutter=True)
            self.pose = self.shown = None
        elif not self.token or self.token != req.get("token"):
            raise ValueError("页面状态已过期。请重置场景后重新发出指令。")
        s = self.session
        if s.closed or s.turns >= MAX_TURNS:
            raise ValueError("会话已结束，请重置场景。")
        # One response authorizes at most one follow-up, including across tabs and resets.
        self.token = secrets.token_urlsafe(18)
        edited = pose != self.pose
        if edited and s.held is not None:
            self.shown = s.plan = None
            send(dict(token=self.token, status="changed", ready=False, closed=False, holding=True,
                      restriction=s.restriction, previews={}, turns_left=MAX_TURNS-s.turns,
                      message="持杯时不能改布景，已撤回待执行动作。请把布景数值改回原值后继续，或重置场景。"))
            return
        withdrawn = edited and self.shown is not None
        if edited:
            self.pose = pose
            s.config["fixture"]["source_xy_m"], s.yaw, s.tray.xy_m, s.things = pose
            s.advice = None
            if withdrawn:
                self.shown = s.plan = None
                s.last_status = "changed"
        if edited or action == "scene":
            send(dict(image=scene_image(s, cam)))
        if action in ("reset", "scene") or (action == "confirm" and withdrawn):
            if edited:
                note = "场景已调整，原计划已撤回。请重新说明要求。" if withdrawn else "请说明要怎样搬杯子。"
                try:
                    row = dict(observation=s.observe(), status="changed" if withdrawn else "idle", message=note)
                except ValueError as exc:
                    prefix = "原计划已撤回。" if withdrawn else ""
                    row = dict(status="unobserved", message=f"{prefix}无法确认场景，请调整位置。{exc}")
            else:
                row = dict(status="view")
        elif action == "confirm":
            with ExitStack() as stack:
                renderer = None
                start = last = None

                def step(model, data, phase):
                    nonlocal renderer, start, last
                    if renderer is None:
                        renderer = stack.enter_context(mujoco.Renderer(model, height=400, width=640))
                        start = time.monotonic() - data.time / speed
                    if last is not None and data.time - last < speed / 18:
                        return
                    last = data.time
                    frame = image(renderer, data, cam)
                    time.sleep(max(0, start + data.time / speed - time.monotonic()))
                    send(dict(image=frame, phase=phase, seconds=data.time,
                              height_mm=float(data.body("task_cylinder").xpos[2] * 1000)))

                s.on_step = step
                try:
                    row = s.confirm(self.shown)
                finally:
                    s.on_step = None
        else:
            text = "取消" if action == "cancel" else req["text"].strip()
            if text == "确认执行":
                raise ValueError("请使用当前计划的确认执行按钮。")
            row = s.turn(text)
            if named(s):
                send(dict(image=scene_image(s, cam)))
        self.shown = s.plan
        if self.shown and s.turns >= MAX_TURNS:
            self.shown = s.plan = None
            row.update(status="expired", message="会话已到轮数上限，已撤回计划。请重置后重新说明。")
        previews = row.get("context", {}).get("previews", {}).get(row.get("zone"))
        if previews is None:
            previews = {p["part"]: p for p in row.get("previews", [])}
        result = {k: row[k] for k in ("status", "message", "observation", "part", "proposal") if k in row}
        result.update(token=self.token, revision=s.revision, ready=self.shown is not None,
                      holding=s.held is not None and not s.closed, goal=self.shown.zone if self.shown else row.get("goal", row.get("zone")),
                      closed=s.closed or s.turns >= MAX_TURNS, restriction=s.restriction, held_check=s.held_check,
                      turns_left=MAX_TURNS - s.turns, take=named(s), previews=previews, model=row.get("model", {}).get("text"),
                      usage=row.get("model", {}).get("usage"))
        report = row.get("report")
        if s.held is not None and not s.closed:
            result.update(held_part=s.pick.part, height_mm=float(s.held.body("task_cylinder").xpos[2]*1000))
        if report and "tray" in report:
            result.update(error_mm=report["evaluation_only_radial_error_to_b_m"] * 1000,
                          support_n=report["tray"]["support_n"], released=report["released_on_support"])
        send(result)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Never record user input or headers.

    def headers_for(self, content):
        self.send_response(200)
        self.send_header("Content-Type", content)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()

    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.send_error(403)
        if self.path == "/config":
            self.headers_for("application/json")
            self.wfile.write(json.dumps(dict(astra=bool(self.server.demo.infer), fields=FIELDS, build=self.server.build,
                                             things=dict(fields=THING_FIELDS, most=MAX_THINGS))).encode())
            return
        files = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                 "/style.css": ("style.css", "text/css")}
        if self.path not in files:
            return self.send_error(404)
        name, content = files[self.path]
        self.headers_for(content + "; charset=utf-8")
        self.wfile.write((WEB / name).read_bytes())

    def do_POST(self):
        if (self.path != "/action" or self.headers.get("Host") != self.server.host
                or self.headers.get("Origin") != "http://" + self.server.host
                or self.headers.get_content_type() != "application/json"):
            return self.send_error(403)
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or len(length) > 5 or not 0 < int(length) <= 8192:
            return self.send_error(400)
        self.connection.settimeout(30)
        body = self.rfile.read(int(length))
        if not self.server.guard.acquire(blocking=False):
            return self.send_error(409)
        try:
            self.headers_for("application/x-ndjson; charset=utf-8")

            def send(event):
                self.wfile.write((json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n").encode())
                self.wfile.flush()

            try:
                self.server.demo.handle(json.loads(body), send)
            except ConnectionError:
                self.server.demo.token = None
            except Exception as exc:
                if isinstance(exc, subprocess.TimeoutExpired) or isinstance(exc, TimeoutError):
                    message = "服务响应超时，未重试。"
                elif isinstance(exc, RuntimeError) and str(exc).startswith(("Azure ", "请检查", "Astra ")):
                    message = str(exc)
                elif isinstance(exc, ValueError):
                    message = str(exc)
                else:
                    message = f"本地仿真或模型服务异常（{type(exc).__name__}）。"
                send(dict(status="error", message=message + " 会话中断，请重置后重试。"))
        finally:
            self.server.guard.release()


def build_id():
    digest = hashlib.sha256()
    for folder, pattern in [(WEB.parent, "*.py"), (WEB, "*.*"), (WEB.parents[2] / "config", "*.json")]:
        for path in sorted(folder.glob(pattern)):
            if path.is_file():
                digest.update(path.name.encode())
                digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def console_port(first, astra):
    current = build_id()
    for port in range(first, min(first + 8, 65536)):
        # On Windows a refused connection can take longer than the HTTP timeout.
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                pass
            else:
                return port, False
        conn = HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            conn.request("GET", "/config")
            response = conn.getresponse()
            if response.status == 200:
                config = json.loads(response.read(8192))
                if isinstance(config, dict) and config.get("build") == current and config.get("astra") is astra:
                    return port, True
        except (HTTPException, OSError, ValueError):
            continue
        finally:
            conn.close()
    raise RuntimeError("未找到可用端口，请指定其他 --port。")


def serve(port, *, astra, launch):
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.build = build_id()
        server.demo = Demo(cloud if astra else None)
        server.guard = threading.Lock()
        server.host = f"127.0.0.1:{server.server_port}"
        url = "http://" + server.host + "/"
        print("SO-101 · " + url + "  Ctrl+C 停止服务", flush=True)
        if launch:
            webbrowser.open(url)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--astra", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if args.reuse:
        args.port, running = console_port(args.port, args.astra)
        if running:
            url = f"http://127.0.0.1:{args.port}/"
            print(url, flush=True)
            if not args.no_browser:
                webbrowser.open(url)
            raise SystemExit(0)
    if args.astra and not os.environ.get("AZURE_OPENAI_HOST"):
        os.environ["AZURE_OPENAI_HOST"] = discover_host()
    serve(args.port, astra=args.astra, launch=not args.no_browser)
