"""Derived clip for 034: same instruction, mug turned to 30 / 90 / 180 degrees. Read-only replay, no mj_step.

Run from a checkout with PYTHONPATH=src;. and FFmpeg on PATH:
    python -X utf8 -B -m research.protocols.mug_turn_demo_figure
Add --session for the 038 fixed-tray Astra clip. Writes derived PNG and MP4 only.
"""
import argparse
from contextlib import ExitStack
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from first_robots.mug import scene
from research.protocols.mug_revision import checked_trace
from research.protocols.pick_place_evidence import ROOT, verified_result

RUN = "EXP-20261216-034-mug-turn-demo"
PART = {"handle": "杯把", "body": "杯身"}
PHASE = {"fixture_settle": "杯子静置", "close": "夹紧", "lift": "抬升", "transfer": "移向托盘", "lower": "下放", "release": "松爪",
         "retreat": "退回", "final_settle": "确认托盘承重"}
W, H, PW, PH = 1224, 640, 392, 330


def render(movie=True, *, session=False):
    run, obs = verified_result("EXP-20261216-038-mug-heading-session" if session else RUN, [])
    params = run["execution"]["parameters"]
    task0, ref = params["task"], params if session else params["reference_experiment"]
    stem = ROOT / "research/reports" / ("20261216-mug-heading-session" if session else "20261216-mug-turn-demo")
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.30, 0., .08]
    camera.distance, camera.azimuth, camera.elevation = .62, 180, -42
    title, sub, text = (ImageFont.truetype(f, s) for f, s in (("msyhbd.ttc", 28), ("msyhbd.ttc", 20), ("msyh.ttc", 17)))
    canvas = Image.new("RGB", (W, H), "#F1F5F8")
    pen = ImageDraw.Draw(canvas)
    ink, green, amber = "#14344D", "#006B60", "#884408"
    if session:
        pen.text((24, 14), f"“{ref['experiment']['instruction']}”", font=title, fill=ink)
        pen.text((26, 60), "托盘和杯心固定，只转动杯子。双深度观测 → 物理预演 → Astra 提议 → 确认后复查并执行", font=text, fill=ink)
        pen.text((962, 23), "SO-101    /    SESSION 038", font=text, fill=green)
    else:
        pen.text((24, 14), "只转动杯子：系统给出具体朝向，再用预演决定怎么夹，或者不动", font=title, fill=ink)
        pen.text((26, 60), "双深度连续朝向估计 → 夹杯把 / 夹杯身各预演一次 → 只执行通过的抓法。无模型调用。", font=text, fill=ink)
    with ExitStack() as stack:
        views = []
        for i, name in enumerate(("yaw_30", "yaw_90", "yaw_180")):
            if session:
                row = obs["live"][name]
                first, last = row["turns"]
                yaw = ref["experiment"]["cases"][i][1]
                trace = checked_trace(run, row["trace"], []) if "trace" in row else None
                assert last["completed"] == (trace is not None)
                tray_xy = ref["tray_xy_m"]
            else:
                row = obs["conditions"][name]
                yaw = row["commanded_yaw_deg"]
                passing = [p for p, c in row["parts"].items() if c["preview_passed"]]
                assert len(passing) <= 1 and all(row["parts"][p].get("execution_passed") for p in passing)
                trace = checked_trace(run, row["parts"][passing[0]]["trace"], []) if passing else None
                tray_xy = row["tray_xy_m"]
            task = dict(task0, tray_xy_m=tray_xy, tile=None)
            center = list(ref["source_xy_m"]) + [task0["cylinder"]["initial_center_world_m"][2]]
            task["cylinder"] = dict(task["cylinder"], initial_center_world_m=trace["cylinder_center_m"][0] if trace else center)
            model, data = scene(task["model"], task, yaw)
            if trace is None:
                data.qpos[:6] = task0["initial_qpos_rad"]
            renderer = stack.enter_context(mujoco.Renderer(model, height=PH, width=PW))
            x = 24 + (PW + 4) * i
            pen.text((x, 100), f"杯把转到 {yaw}°    估计 {row['heading_deg']:.1f}°", font=sub, fill=ink)
            if session:
                if trace is None:
                    pen.text((x, 128), "两种抓法下探都会碰撞，未启动", font=sub, fill=amber)
                else:
                    pen.text((x, 128), f"夹{first['proposal']}落盘    偏差 {row['placement_error_mm']:.2f} mm", font=sub, fill=green)
            elif passing:
                pen.text((x, 128), f"预演：夹{PART[passing[0]]}通过 → 执行并落盘", font=sub, fill=green)
            else:
                pen.text((x, 128), "预演：两种抓法都会碰撞 → 不启动", font=sub, fill=amber)
            views.append((model, data, renderer, trace, x))
        times = max((v[3]["time_s"] for v in views if v[3] is not None), key=len)
        if session:
            assert obs["live"]["keep_handle"]["turns"][0]["status"] == "blocked"
            pen.text((24, 550), "指令对照    180° 同一场景加上“不要碰杯把”，夹身又会碰撞，系统停止并建议调整杯子朝向。", font=sub, fill=amber)
            pen.text((24, 594), "MuJoCo 仿真轨迹回放   /   3 倍速   /   单一空杯，固定虚拟双深度，无真机操作", font=text, fill=ink)
        else:
            pen.text((24, 560), "研究侧协议：当前产品会话仍只接受 0°/90°/180°，连续朝向估计器是未采纳的可选项。", font=text, fill=amber)
            pen.text((24, 594), "MuJoCo 仿真  /  034 复现 032，门禁字段全部相同  /  无噪声虚拟深度、单一杯型，不代表真机",
                     font=text, fill=ink)

        def draw(t):
            frame = canvas.copy()
            tag = ImageDraw.Draw(frame)
            for model, data, renderer, trace, x in views:
                if trace is not None:
                    k = min(int(np.searchsorted(trace["time_s"], t)), len(trace["time_s"]) - 1)
                    data.qpos[:] = trace["qpos"][k]
                    caption = PHASE.get(str(trace["phase"][k]), "接近杯子")
                else:
                    caption = "机械臂未启动"
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera)
                frame.paste(Image.fromarray(renderer.render().copy()), (x, 162))
                tag.text((x, 498), f"{t:05.2f} s    {caption}", font=text, fill=ink)
            return frame

        lift = views[0][3]
        draw(float(lift["time_s"][np.flatnonzero(lift["phase"] == "transfer")[-1]])).save(stem.with_suffix(".png"))
        if movie:
            cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "20",
                   "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                   str(stem.with_suffix(".mp4"))]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
                for t in np.arange(times[0], times[-1], .15):
                    proc.stdin.write(draw(float(t)).tobytes())
                proc.stdin.write(draw(float(times[-1])).tobytes() * 30)
                proc.stdin.close()
                if proc.wait(timeout=120):
                    raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", action="store_true")
    render(movie=True, session=parser.parse_args().session)
