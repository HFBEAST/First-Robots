"""Show the validated lift phase for both replies without contacting Azure."""
from experiment_management.run import sha256_bytes
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from first_robots import mug
from research.protocols.pick_place_evidence import ROOT, verified_result


def render():
    run, results = verified_result("EXP-20261215-019-mug-astra-session", [])
    parent, conditions = verified_result(run["baseline"]["reference"], [])
    shots = results["conditions"]
    image = Image.new("RGB", (1140, 648), "#F2F6F9")
    pen = ImageDraw.Draw(image)

    def label(x, y, text, size=20, color="#183855", bold=False):
        font = ImageFont.truetype("msyhbd.ttc" if bold else "msyh.ttc", size)
        pen.text((x, y), text, font=font, fill=color)

    label(26, 18, "同一句话，杯把转向后怎么抓？", 32, bold=True)
    assert shots["front"][0]["input"] == shots["back"][0]["input"]
    label(28, 72, "用户说“" + shots["front"][0]["input"] + "”     甲区靠窗，抓取部位由 Astra 建议。")
    for index, (key, ref, angle, part) in enumerate([("front", "gold", 180, "杯把"), ("back", "reverse", 0, "杯身")]):
        decision, final = shots[key]
        assert decision["proposal"] == part and decision["yaw"] == angle and final["completed"]
        path = final["verified_trace"]
        assert path == conditions["conditions"][ref]["trace"]
        assert any(a["path"] == path and a["sha256"] == sha256_bytes((ROOT / path).read_bytes())
                   for a in parent["artifacts"])
        task = run["execution"]["parameters"]["task"]
        model, data = mug.scene(ROOT / task["model"], task, angle)
        with np.load(ROOT / path, allow_pickle=False) as trace:
            data.qpos[:] = trace["qpos"][np.flatnonzero(trace["phase"] == "lift")[-1]]
        mujoco.mj_forward(model, data)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = [.326, 0, .146]
        camera.distance, camera.azimuth, camera.elevation = .405, 120, -22
        x = 26 + 554 * index
        label(x, 118, f"{angle}°   夹{part}", 25, "#00695F", True)
        with mujoco.Renderer(model, height=328, width=534) as renderer:
            renderer.update_scene(data, camera)
            image.paste(Image.fromarray(renderer.render()), (x, 163))
        other = "杯身" if index == 0 else "杯把"
        label(x, 502, f"夹{other}下探受阻，改用{part}完成放置。")
    assert shots["restricted"][0]["status"] == "blocked"
    label(26, 552, "右图场景若要求“只能碰杯把”，系统会拒绝启动搬运。", 22, "#92480C", True)
    label(26, 602, "SO-101   /   MuJoCo     019 现场推理 · 画面取自与本次执行逐值相同的 018 仿真轨迹，展示抬起阶段。", 18)
    image.save(ROOT / "research/reports/20261215-mug-astra-session.png")


if __name__ == "__main__":
    render()
