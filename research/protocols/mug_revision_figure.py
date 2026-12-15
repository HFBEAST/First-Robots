"""Render only verified states from 013/014. Paused frames do not simulate a hold."""
import json
from pathlib import Path
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from research.protocols.mug import scene

ROOT = Path(__file__).resolve().parents[2]


def render(movie=False):
    reports = ROOT / "research/reports"
    plan = json.loads((reports / "EXP-20261215-013-mug-plan-revision.result.json").read_text("utf8"))
    motion = json.loads((reports / "EXP-20261215-014-mug-motion-revision.result.json").read_text("utf8"))
    assert plan["status"] == motion["status"] == "passed_pending_human_review"
    rows = motion["observations"]["conditions"]
    assert [rows[k]["outcome"] for k in ("control", "redirect_before", "cancel_loaded")] == [
        "placed_甲", "placed_乙", "cancelled"]
    cut = motion["observations"]["points"]["boundary"] - 1
    paths = plan["observations"]["previews"]
    task = paths["甲-handle"]["facts"]["task"]
    model, data = scene(ROOT / task["model"], task, 180)
    traces = []
    for name in ("甲-handle", "乙-handle"):
        with np.load(ROOT / paths[name]["trace"], allow_pickle=False) as raw:
            traces.append({k: raw[k] for k in ("time_s", "qpos", "cylinder_center_m")})
    a, b = traces
    assert np.array_equal(a["qpos"][:cut+1], b["qpos"][:cut+1])
    assert np.array_equal(a["cylinder_center_m"][cut], rows["cancel_loaded"]["received"]["center"])
    assert np.array_equal(b["cylinder_center_m"][-1], rows["redirect_before"]["last"]["center"])
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.335, 0, .083]
    camera.distance, camera.azimuth, camera.elevation = .55, 153, -37
    large, title, small = (ImageFont.truetype(file, size) for file, size in (
        ("msyhbd.ttc", 31), ("msyhbd.ttc", 23), ("msyh.ttc", 19)))
    colors = ["#2353A1", "#017864", "#92480C"]
    canvas = Image.new("RGB", (1504, 624), "#F3F6F9")
    pen = ImageDraw.Draw(canvas)
    pen.text((22, 15), "同一只杯子，抬起后收到不同指令", font=large, fill="#102D43")
    pen.text((22, 66), "蓝色落区为甲，绿色落区为乙。仿真时间 14.505 秒时，甲、乙两条轨迹仍具有相同的执行历史。", font=small, fill="#365066")
    headings = ["01   保持原指令，放到甲区", "02   改到乙区，仍只夹杯把", "03   整单取消，停止回放"]
    endings = ["甲区内释放，已确认台面支撑", "乙区内释放，已确认台面支撑", "最后一帧，杯子悬空，尚未放下"]
    for i, name in enumerate(headings):
        pen.text((20 + i*492, 114), name, font=title, fill=colors[i])
    pen.text((20, 580), "SO-101   /   MuJoCo     013–014      画面来自仿真记录。取消栏冻结在最后一帧，不代表实机已制动或持续持稳。", font=small, fill="#445F70")

    with mujoco.Renderer(model, height=344, width=480) as renderer:
        def view(trace, index):
            data.qpos[:] = trace["qpos"][index]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera)
            for sign, rgb in [(1, [.17, .45, 1., .64]), (-1, [.03, .84, .47, .58])]:
                marker = renderer.scene.geoms[renderer.scene.ngeom]
                mujoco.mjv_initGeom(marker, type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=np.array([.07, .001, 0.]),
                    pos=np.array([.355, sign*.10, .002]), mat=np.eye(3).ravel(), rgba=np.array(rgb))
                renderer.scene.ngeom += 1
            return Image.fromarray(renderer.render().copy())

        still = view(a, cut)

        def draw(index):
            frame = canvas.copy()
            label = ImageDraw.Draw(frame)
            left = view(a, index)
            for i, shot in enumerate([left, left if index <= cut else view(b, index), left if index <= cut else still]):
                x = 20 + 492*i
                frame.paste(shot, (x, 158))
                time = a["time_s"][min(index, cut) if i == 2 else index]
                caption = "共同执行原计划" if index < cut else endings[i]
                if i < 2 and cut <= index < len(a["time_s"])-1:
                    caption = ("继续执行原计划", "切换到乙区计划")[i]
                label.text((x, 517), f"{time:.3f} s    {caption}", font=small, fill=colors[i])
            return frame

        draw(len(a["time_s"])-1).save(reports / "20261215-mug-revision.png")
        if movie:
            frames = list(range(1800, cut, 20)) + [cut]*24 + list(range(cut+1, len(a["time_s"]), 20))
            with subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                   "-s", "1504x624", "-r", "20", "-i", "-", "-c:v", "libx264", "-crf", "18",
                                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(reports / "20261215-mug-revision.mp4")],
                                  stdin=subprocess.PIPE) as proc:
                for idx in frames:
                    proc.stdin.write(draw(idx).tobytes())
                proc.stdin.write(draw(len(a["time_s"])-1).tobytes()*40)
                proc.stdin.close()
                if proc.wait(timeout=60):
                    raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    render(movie=True)
