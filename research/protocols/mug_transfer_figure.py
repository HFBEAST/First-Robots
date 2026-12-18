"""059 independent executions. Only render recorded frames from the verified manifest."""
from copy import deepcopy

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from first_robots import mug
from research.protocols.pick_place_evidence import ROOT, verified_result


def render():
    manifest, obs = verified_result("EXP-20261218-059-mug-frozen-transfer", [])
    samples = [("translate_y", "杯和盘 Y +15"), ("cup_farther", "杯 X +15"),
               ("tray_left", "盘 X −15"), ("tray_right", "盘 X +15"), ("yaw75", "杯把 75°")]
    canvas = Image.new("RGB", (1480, 1300), "#f2f6f8")
    pen = ImageDraw.Draw(canvas)
    large = ImageFont.truetype("msyhbd.ttc", 29)
    font = ImageFont.truetype("msyh.ttc", 21)
    dark = "#102837"
    pen.text((25, 14), "059   /   冻结规划策略后，七个变化场景中五个完成独立仿真", font=large, fill=dark)
    pen.text((25, 63), "未启动的两例    杯 X −15 mm 无可达入口    ·    杯把 105° 转运前预测固定爪会碰杯把", font=font, fill="#94420c")
    for i, title in enumerate(["相对原场景 / mm", "侧向进入", "抬起杯身", "撤离后静置", "实际结果 / mm"]):
        pen.text(([25, 265, 580, 895, 1205][i], 112), title, font=font, fill=dark)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [.349, -.053, .072]
    cam.distance, cam.azimuth, cam.elevation = .50, 180, -79
    for i, (key, title) in enumerate(samples):
        row = obs["rows"][key]
        result = row["execution"]
        assert result["landed"]
        frames = result["frames"]
        task = deepcopy(manifest["execution"]["parameters"]["task"])
        task["tray_xy_m"] = row["tray"]
        task["cylinder"]["initial_center_world_m"] = frames["qpos"][0][6:9]
        model, data = mug.scene(ROOT / task["model"], task, row["yaw"])
        y = 154 + 220*i
        pen.text((25, y+55), title, font=font, fill=dark)
        pen.text((25, y+97), f"观测 {row['observation']['heading_deg']:.2f}°", font=font, fill="#385f74")
        with mujoco.Renderer(model, height=208, width=304) as renderer:
            for j, phase in enumerate(("descend", "lift", "final_settle")):
                ids = np.flatnonzero(np.asarray(frames["phase"]) == phase)
                index = ids[len(ids)//2] if j == 0 else ids[-1]
                data.qpos[:] = frames["qpos"][index]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, cam)
                canvas.paste(Image.fromarray(renderer.render()), (260+j*315, y))
        assert np.allclose(data.body("task_cylinder").xpos, result["checkpoints"][-1]["cylinder_center_world_m"])
        for j, (label, value) in enumerate([("距目标", result["error_mm"]), ("距盘心", row["center_error_mm"]),
                                             ("松爪后位移", row["withdrawal_mm"])]):
            pen.text((1205, y+40+42*j), f"{label}   {value:.2f}", font=font, fill="#006959" if not j else dark)
    pen.text((25, 1259), "SO-101   /   MuJoCo   ·   原布景杯心 (355, 0)，盘心 (355, −120)，杯把 90°。各列取自已记录姿态，俯视图仅供回看。", font=font, fill=dark)
    canvas.save(ROOT / "research/reports/20261218-mug-frozen-transfer.png")


if __name__ == "__main__":
    render()
