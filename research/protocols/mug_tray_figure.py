"""Render saved joint states, never control the robot or rerun an experiment."""
from contextlib import ExitStack
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from first_robots.mug import scene
from first_robots.depth import CameraCalibration, DepthFrame, unproject_pixels
from first_robots.perception import depth_foreground
from research.protocols.pick_place_evidence import ROOT, verified_result


def depth_figure():
    """Reproject archived foreground samples to a shared tabletop view."""
    _, result = verified_result("EXP-20261215-020-mug-tray-vision", [])
    h1, h2, small = (ImageFont.truetype(path, size) for path, size in
                     (("msyhbd.ttc", 32), ("msyhbd.ttc", 23), ("msyh.ttc", 19)))
    canvas = Image.new("RGB", (1496, 712), "#F3F6F9")
    pen = ImageDraw.Draw(canvas)
    pen.text((26, 15), "两个视角，能否指向同一只托盘？", font=h1, fill="#102D43")
    pen.text((26, 72), "两台相机的实测仿真深度分别投影到同一桌面。黄点高于 28 mm，青色为低处前景，深色为空白或不可见。", font=small, fill="#496074")
    cases = [("gold", "盘心 Y 约 +120 mm"), ("opposite", "盘心 Y 约 −120 mm"),
             ("missing", "两路均未识别"), ("one_tray_view", "仅一路看到托盘"), ("disagree", "两路位置矛盾")]
    for v in range(2):
        pen.text((16, 267 + 246*v), f"相机 {v+1}", font=small, fill="#102D43")
    for n, (key, title) in enumerate(cases):
        x = 96 + 278*n
        row = result["conditions"][key]
        color = "#00685A" if "estimate" in row else "#994113"
        pen.text((x, 118), title, font=h2, fill=color)
        with np.load(ROOT / row["frames"]) as raw:
            for v in range(2):
                camera = f"fixed_depth_0{v+1}"
                cal = CameraCalibration(**{k: raw[camera + "_" + k].tolist() if raw[camera + "_" + k].ndim == 0
                                           else raw[camera + "_" + k] for k in CameraCalibration.__annotations__})
                a, b = [DepthFrame(camera, cal.scene_version, "mujoco_depth_render", raw[camera + suffix])
                        for suffix in ("_before", "_after")]
                mask, _ = depth_foreground(a, b, cal)
                cloud = unproject_pixels(b, cal, np.column_stack(np.nonzero(mask)[::-1]))
                u, w = np.rint((cloud[:, :2] - [.355, 0])*[520, -520] + [133, 117]).astype(int).T
                pixels = np.full((234, 266, 3), [17, 40, 61], dtype=np.uint8)
                pixels[w, u] = np.where(cloud[:, 2:] > .028, [255, 190, 64], [82, 220, 201])
                canvas.paste(Image.fromarray(pixels), (x, 160 + v*246))
    pen.text((26, 661), "020    /    世界坐标 X 向右、Y 向上。最后两列由不同场景的留存帧配对，模拟观测缺失或冲突。", font=small, fill="#496074")
    canvas.save(ROOT / "research/reports/20261215-mug-tray-depth.png")


def render(movie=False):
    reports = ROOT / "research/reports"
    _, result = verified_result("EXP-20261215-021-mug-tray", [])
    rows = result["conditions"]
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.302, 0, .071]
    camera.distance, camera.azimuth, camera.elevation = .64, 166, -44
    h1, h2, small = (ImageFont.truetype(path, size) for path, size in
                     (("msyhbd.ttc", 32), ("msyhbd.ttc", 23), ("msyh.ttc", 19)))
    bg, ink, green = "#F3F6F9", "#102D43", "#00685A"
    canvas = Image.new("RGB", (1520, 664), bg)
    pen = ImageDraw.Draw(canvas)
    pen.text((26, 17), "把带把手的杯子放到托盘里", font=h1, fill=ink)
    pen.text((26, 74), "两台固定深度相机测量托盘中心，机械臂确认后夹住杯把。绿色为可承重的托盘。", font=small, fill=ink)
    pen.text((1224, 28), "SO-101    /    MuJoCo    021", font=small, fill=green)
    pen.text((26, 613), "仿真轨迹回放   /   观测与预演阶段未展示   /   三次独立执行，同一条离线指令", font=small, fill="#496074")
    phases = dict(fixture_settle="静置", pregrasp="接近杯子", descend="下探", close="夹住杯把",
                  lift="抬升", transfer="移向托盘", lower="放下", release="松爪", retreat="退回", final_settle="静置验收")
    with ExitStack() as stack:
        examples = []
        for n, key in enumerate(("gold", "opposite", "shift")):
            row = rows[key]
            last = row["turns"][-1]
            assert last["completed"] and last["part"] == "杯把"
            with np.load(ROOT / row["trace"]) as raw:
                trace = {k: raw[k] for k in ("qpos", "time_s", "phase", "tray_support_force_n")}
            task = row["task"]
            model, data = scene(task["model"], task, 180)
            renderer = stack.enter_context(mujoco.Renderer(model, height=356, width=480))
            x = 24 + 496*n
            a, b = np.array(last["observation"]["tray"]["center_xy_m"]) * 1000
            pen.text((x, 124), f"0{n+1}    观测中心  ({a:.1f}, {b:+.1f}) mm", font=h2, fill=green)
            examples.append((x, model, data, renderer, trace, min(row["independent_margin_mm"])))
        times = examples[0][4]["time_s"]
        assert all(np.array_equal(e[4]["time_s"], times) for e in examples)

        def draw(idx):
            frame = canvas.copy()
            label = ImageDraw.Draw(frame)
            for x, model, data, renderer, trace, margin in examples:
                data.qpos[:] = trace["qpos"][idx]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera)
                frame.paste(Image.fromarray(renderer.render().copy()), (x, 168))
                caption = f"{times[idx]:05.2f} s    {phases[trace['phase'][idx]]}"
                if idx == len(times)-1:
                    force = trace["tray_support_force_n"][idx]
                    caption = f"已松爪    内壁余量 {margin:.1f} mm    支撑 {force:.3f} N"
                label.text((x, 543), caption, font=small, fill=ink)
            return frame

        end = draw(len(times)-1)
        end.save(reports / "20261215-mug-tray.png")
        if movie:
            command = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                       "-s", "1520x664", "-r", "20", "-i", "-", "-c:v", "libx264", "-crf", "18",
                       "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(reports / "20261215-mug-tray.mp4")]
            with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
                for idx in np.searchsorted(times, np.arange(times[0], times[-1], .15)):
                    proc.stdin.write(draw(idx).tobytes())
                proc.stdin.write(end.tobytes()*40)
                proc.stdin.close()
                if proc.wait(timeout=60):
                    raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    depth_figure()
    render(movie=True)
