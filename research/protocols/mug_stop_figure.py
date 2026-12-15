"""Derived display: four verified 023 sessions that stopped before any motion.

No physics stepping and no model inference. Each panel shows the frozen scene of one
condition, the user's sentence, Astra's recorded proposal and the system's recorded reply.
"""
import subprocess

import mujoco
from PIL import Image, ImageDraw, ImageFont

from first_robots.mug import scene
from research.protocols.pick_place_evidence import ROOT, verified_result

PANELS = (("limit", "硬限制与预演冲突"), ("far", "托盘超出可达范围"),
          ("missing", "桌上没有托盘，视觉先拒绝"), ("cancel", "用户在确认前取消"))
W, H, PW, PH = 1280, 940, 612, 300


def wrap(text, size):
    return [text[i:i + size] for i in range(0, len(text), size)]


def render(movie=False):
    run, results = verified_result("EXP-20261215-023-mug-tray-astra", [])
    params = run["execution"]["parameters"]
    tests = {row[0]: row for row in params["experiment"]["tests"]}
    rows = results["conditions"]
    stem = ROOT / "research/reports/20261215-demo-should-stop"
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.40, 0., .06]
    camera.distance, camera.azimuth, camera.elevation = .78, 150, -38
    title, sub, text = (ImageFont.truetype(file, size) for file, size in
                        (("msyhbd.ttc", 28), ("msyhbd.ttc", 20), ("msyh.ttc", 16)))
    ink, amber, green = "#14344D", "#884408", "#006B60"
    canvas = Image.new("RGB", (W, H), "#F1F5F8")
    pen = ImageDraw.Draw(canvas)
    pen.text((24, 14), "应停而停：四种情况都没有启动机械臂", font=title, fill=ink)
    pen.text((24, 56), "实验 023 现场 Astra 原答与系统反馈。画面为各会话的仿真初始场景，"
             "之后的“确认执行”均被拒绝，机械臂未运动。", font=text, fill=ink)
    for i, (name, label) in enumerate(PANELS):
        turns = rows[name]["turns"]
        assert not any(t["motion_started"] or t["completed"] for t in turns), name
        assert turns[-1]["status"] == "no_plan" or turns[-1]["status"] == "cancelled", name
        _, yaw, scene_key, _, _ = tests[name]
        task = dict(params["task"], tray_xy_m=params["scenes"][scene_key])
        model, data = scene(task["model"], task, yaw)
        if model.nkey:
            mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        with mujoco.Renderer(model, height=PH, width=PW) as renderer:
            renderer.update_scene(data, camera)
            image = Image.fromarray(renderer.render().copy())
        x, y = 24 + (PW + 20) * (i % 2), 92 + (PH + 104) * (i // 2)
        canvas.paste(image, (x, y))
        pen.rectangle((x, y, x + PW, y + 30), fill="#14344D")
        pen.text((x + 10, y + 4), f"{label}    杯把 {yaw}°", font=sub, fill="white")
        stop = next(t for t in turns if t["status"] != "ready")
        said = "    ".join(f"“{t['input']}”" for t in turns if t["input"] != "确认执行")
        proposal = stop.get("proposal") or "未调用（视觉先拒绝）"
        lines = [(said, ink), (f"Astra 建议：{proposal}", green)]
        lines += [(line, amber) for line in wrap("系统：" + stop["message"], 38)]
        for j, (line, color) in enumerate(lines[:5]):
            pen.text((x, y + PH + 6 + 19 * j), line, font=text, fill=color)
    pen.text((24, H - 28), "MuJoCo 仿真    /    SO-101    /    派生展示，不参与判分    /    "
             "依据 research/reports/EXP-20261215-023-mug-tray-astra.result.json", font=text, fill=ink)
    canvas.save(stem.with_suffix(".png"))
    if movie:
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", "10", "-i", "-", "-c:v", "libx264", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(stem.with_suffix(".mp4"))]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            proc.stdin.write(canvas.tobytes() * 80)
            proc.stdin.close()
            if proc.wait(timeout=60):
                raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    render(movie=True)
