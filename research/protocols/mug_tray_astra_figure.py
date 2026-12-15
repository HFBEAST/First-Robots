"""Replay the two corresponding, verified trajectories without model inference."""
from contextlib import ExitStack
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from first_robots.mug import scene
from research.protocols.mug_revision import checked_trace
from research.protocols.pick_place_evidence import ROOT, verified_result


def render(movie=False):
    run, results = verified_result("EXP-20261215-023-mug-tray-astra", [])
    parent, _ = verified_result(run["baseline"]["reference"], [])
    params = run["execution"]["parameters"]
    rows = results["conditions"]
    stem = ROOT / "research/reports/20261215-mug-tray-astra"
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.33, .047, .10]
    camera.distance, camera.azimuth, camera.elevation = .49, 128, -33
    title, sub, text = (ImageFont.truetype(file, size) for file, size in
                        (("msyhbd.ttc", 30), ("msyhbd.ttc", 23), ("msyh.ttc", 19)))
    canvas = Image.new("RGB", (1224, 676), "#F1F5F8")
    pen = ImageDraw.Draw(canvas)
    ink, green = "#14344D", "#006B60"
    assert rows["body"]["turns"][0]["input"] == rows["handle"]["turns"][0]["input"]
    pen.text((24, 16), "“" + rows["handle"]["turns"][0]["input"] + "”", font=title, fill=ink)
    pen.text((28, 70), "同一指令、同一托盘。只转动杯子，Astra 根据双深度观测与抓取预演选择部位。", font=text, fill=ink)
    pen.text((980, 28), "SO-101   /   实验 023", font=text, fill=green)
    with ExitStack() as stack:
        views = []
        for i, name in enumerate(("handle", "body")):
            request, result = rows[name]["turns"]
            assert result["completed"] and request["proposal"] == result["part"]
            x = 24 + 596*i
            angle, part = request["yaw"], result["part"]
            pen.text((x, 116), f"杯把朝向 {angle}°     建议夹{part}", font=sub, fill=green)
            trace = checked_trace(parent, rows[name]["verified_trace"], [])
            task = dict(params["task"], tray_xy_m=params["scenes"]["gold"])
            task["cylinder"] = dict(task["cylinder"], initial_center_world_m=trace["cylinder_center_m"][0])
            model, data = scene(task["model"], task, angle)
            renderer = stack.enter_context(mujoco.Renderer(model, height=366, width=580))
            views.append((model, data, renderer, trace))
        times = views[0][3]["time_s"]
        assert np.array_equal(times, views[1][3]["time_s"])
        assert rows["limit"]["turns"][0]["status"] == "blocked"
        pen.text((24, 570), "右侧场景再要求“绝对不能抓杯身”，夹杯把会碰撞，系统拒绝启动。", font=sub, fill="#884408")
        pen.text((24, 627), "MuJoCo 仿真    /    023 现场建议与执行    /    画面取自逐项相同的 022 轨迹    /    仅展示执行阶段", font=text, fill=ink)

        def draw(index):
            frame = canvas.copy()
            tag = ImageDraw.Draw(frame)
            for j, (model, data, renderer, trace) in enumerate(views):
                x = 24 + 596*j
                data.qpos[:] = trace["qpos"][index]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera)
                frame.paste(Image.fromarray(renderer.render().copy()), (x, 158))
                phase = trace["phase"][index]
                caption = {"close": "夹紧", "lift": "抬升", "transfer": "移向托盘", "lower": "下放",
                           "release": "松爪", "retreat": "退回", "final_settle": "确认托盘承重"}.get(phase, "接近杯子")
                tag.text((x, 528), f"{times[index]:05.2f} s    {caption}", font=text, fill=ink)
            return frame

        draw(np.flatnonzero(views[0][3]["phase"] == "lift")[-1]).save(stem.with_suffix(".png"))
        if movie:
            cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "1224x676", "-r", "20", "-i", "-", "-c:v", "libx264", "-crf", "18",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(stem.with_suffix(".mp4"))]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
                for idx in np.searchsorted(times, np.arange(times[0], times[-1], .15)):
                    proc.stdin.write(draw(idx).tobytes())
                proc.stdin.write(draw(-1).tobytes()*30)
                proc.stdin.close()
                if proc.wait(timeout=60):
                    raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    render(movie=True)
