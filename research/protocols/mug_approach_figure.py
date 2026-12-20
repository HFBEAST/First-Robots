"""Render a verified independent execution from recorded joint and mug states, with no physics rerun."""
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from first_robots import mug
from research.protocols.pick_place_evidence import ROOT, verified_result

PHASES = {
    "fixture_settle": "初始静置", "via": "高处中转", "pregrasp": "到达侧面入口",
    "descend": "避开杯把进入抓点", "close": "夹紧杯身", "lift": "抬离桌面", "transfer": "转运",
    "lower": "放到托盘上", "release": "松开夹爪", "withdraw": "侧向退出",
    "clear": "抬高夹爪", "retreat": "回到托盘上方", "final_settle": "静置验收",
}


def render(*, near=False, reverse=False, transfer=None):
    if transfer is not None:
        run, obs = verified_result("EXP-20261220-068-mug-scene-transfer", [])
        label = {"tray_x": "托盘移近 10 mm", "angle_a": "杯把转至 98°"}[transfer]
        sample = obs[transfer]
        row = sample["rows"][sample["last"]]
        tray = row["tray"]
        path = ROOT / f"research/reports/20261220-mug-{transfer}.mp4"
        title = f"068   {label}   /   撤爪位移 {row['withdrawal_mm']:.2f} mm"
    elif reverse:
        run, obs = verified_result("EXP-20261220-066-mug-reverse-exit", [])
        row, = [obs[k] for k in ("halfway_exit", "middle_exit") if obs[k]["decision"] == "landed"]
        tray = row["tray"]
        path = ROOT / "research/reports/20261220-mug-reverse-exit.mp4"
        title = f"066   {row['yaw']}° 夹杯身放进托盘   /   沿入口方向撤爪"
    elif near:
        run, obs = verified_result("EXP-20261220-061-mug-reachable-entry", [])
        row = obs["adaptive"]
        tray = row["tray"]
        path = ROOT / "research/reports/20261220-mug-reachable-entry.mp4"
        title = "061   杯心 X 340 mm   /   自主选择可达入口"
    else:
        run, obs = verified_result("EXP-20261218-058-mug-tray-clearance", [])
        row = obs["conditions"]["yaw_90"]
        tray = row["tray_xy_m"]
        path = ROOT / "research/reports/20261218-mug-tray-clearance.mp4"
        title = "90°   避开杯把，夹住杯身放进托盘"
    ex = row["execution"]
    frames = ex["frames"]
    if not ex["landed"] or ex["reached"] != list(PHASES) or len(frames["qpos"]) != len(frames["time_s"]):
        raise ValueError("Missing verified phase or frame")
    task = dict(run["execution"]["parameters"]["task"], tray_xy_m=tray, tile=None)
    task["cylinder"]["initial_center_world_m"] = frames["qpos"][0][6:9]
    model, data = mug.scene(ROOT / task["model"], task, row.get("yaw", 90))
    camera = mujoco.MjvCamera()
    views = [([.255, -.055, .105], .60, 216, -30), ([.347, -.06, .06], .475, 180, -84)]
    large = ImageFont.truetype("msyhbd.ttc", 31)
    small = ImageFont.truetype("msyh.ttc", 23)
    command = ["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x640", "-r", "20", "-i", "-", "-c:v", "libx264", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    times = np.asarray(frames["time_s"])
    indices = [int(np.argmin(abs(times - t))) for t in np.linspace(0, times[-1], 396)]
    with mujoco.Renderer(model, height=480, width=640) as renderer, subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i in indices:
            data.qpos[:] = frames["qpos"][i]
            mujoco.mj_forward(model, data)
            if (near or reverse or transfer) and mug.contacts(model, data, "body")["forbidden_penetrations"]:
                raise ValueError(f"Playback interference at {i}")
            canvas = Image.new("RGB", (1280, 640), "#102837")
            pen = ImageDraw.Draw(canvas)
            for j, (focus, distance, azimuth, elevation) in enumerate(views):
                camera.lookat[:] = focus
                camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
                renderer.update_scene(data, camera)
                canvas.paste(Image.fromarray(renderer.render()), (640*j, 76))
            pen.text((24, 15), title, font=large, fill="white")
            pen.text((755 if reverse or transfer else 810, 23), "SO-101    /    MuJoCo 独立执行回放    /    2×", font=small, fill="#b9dce5")
            pen.rectangle((0, 556, int(1279 * times[i] / times[-1]), 561), fill="#4ce1bd")
            name = frames["phase"][i]
            pen.text((24, 578), PHASES[name], font=large, fill="#72f0d1")
            center = data.body("task_cylinder").xpos[:2] * 1000
            pen.text((410, 585), f"杯心 XY   {center[0]:.1f},  {center[1]:.1f} mm", font=small, fill="white")
            pen.text((960, 585), f"仿真时间    {times[i]:05.2f} s", font=small, fill="white")
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    render()
