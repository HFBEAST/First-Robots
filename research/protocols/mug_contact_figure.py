"""Render two registered contact trials at actual phase endpoints; no rerun."""
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from research.protocols.mug import scene

ROOT = Path(__file__).resolve().parents[2]


def render():
    rid = "EXP-20261215-001-mug-contact"
    data = json.loads((ROOT / f"research/reports/{rid}.result.json").read_text("utf-8"))
    rows = [r for r in data["observations"]["conditions"] if r["report"]["completed"]]
    if [r["id"] for r in rows] != ["0-body", "180-handle"]:
        raise ValueError("Unexpected controls")
    font = ImageFont.truetype("msyhbd.ttc", 24)
    sub = ImageFont.truetype("msyh.ttc", 20)
    chart = Image.new("RGB", (1500, 866), "#F6F8FA")
    pen = ImageDraw.Draw(chart)
    for i, row in enumerate(rows):
        task = row["facts"]["task"]
        model, d = scene(ROOT / task["model"], task, row["yaw"])
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [.335, .046, .092]
        cam.distance, cam.azimuth, cam.elevation = .455, 101, -24
        y = 64 + 408 * i
        label = "杯体    |    杯把朝外  0°" if i == 0 else "杯把    |    杯把朝向机械臂  180°"
        pen.text((22, y - 46), label, font=font, fill="#143549")
        pen.text((840, y - 44), "杯底中心距 B 区中心    %.2f mm" % (row["report"]["evaluation_only_radial_error_to_b_m"] * 1000), font=sub, fill="#143549")
        with np.load(ROOT / row["trace"], allow_pickle=False) as raw, mujoco.Renderer(model, height=300, width=480) as renderer:
            for j, (phase, title) in enumerate([("close","闭爪接触"), ("transfer","搬运末端"), ("final_settle","释放并撤离")]):
                idx = np.where(raw["phase"] == phase)[0][-1]
                d.qpos[:] = raw["qpos"][idx]
                mujoco.mj_forward(model, d)
                renderer.update_scene(d, cam)
                marker = renderer.scene.geoms[renderer.scene.ngeom]
                mujoco.mjv_initGeom(marker, type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    size=np.array([.07, .001, 0.]), pos=np.array([.355, .1, .002]),
                    mat=np.eye(3).ravel(), rgba=np.array([.1,.9,.3,.45]))
                renderer.scene.ngeom += 1
                x = 18 + 492 * j
                chart.paste(Image.fromarray(renderer.render().copy()), (x,y))
                pen.text((x,y+9+300), f"{title}   {float(raw['time_s'][idx]):.1f} s", font=sub, fill="#294759")
    pen.text((20,825), "MuJoCo   /   EXP-20261215-001      蓝色为杯体，橙色为杯把，绿色为杯底放置区。图像来自已记录的仿真轨迹。", font=sub, fill="#516D7A")
    chart.save(ROOT / "research/reports/20261215-mug-contact.png")


if __name__ == "__main__":
    render()
