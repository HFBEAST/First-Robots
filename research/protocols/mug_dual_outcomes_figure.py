"""Two synchronized outcomes from 085, 088, 090, 091, 096 or 102, using only the recorded simulation frames."""
from copy import deepcopy
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from first_robots import mug
from research.protocols.mug_approach_figure import PHASES
from research.protocols.mug_revision import require
from research.protocols.pick_place_evidence import ROOT, verified_result


def render(*, cross_scene=False, entry_range=False, transfer_case=None, paired_retreat=False, push_first=False):
    require(sum([cross_scene, entry_range, transfer_case is not None, paired_retreat, push_first]) <= 1, "Select one experiment")
    if push_first:
        from research.protocols.mug_push_audit import workers
        verified_result("EXP-20261222-103-mug-push-audit", [])
        manifest, rows = workers("EXP-20261222-102-mug-push-first", [])
        _, yaw, tray = manifest["execution"]["parameters"]["experiment"]["scenes"]["yaw_103"]
        row = dict(rows["yaw_103:shifted"], yaw=yaw, tray=tray)
        number = "102   试探优先，入口移向杯把一侧"
        path = ROOT / "research/reports/20261222-mug-yaw103-outcomes.mp4"
    elif paired_retreat:
        manifest, result = verified_result("EXP-20261222-096-mug-paired-retreat", [])
        cup, yaw, tray = manifest["execution"]["parameters"]["trial"]["physical"]
        row = dict(result["rows"]["early1"], yaw=yaw, tray=tray)
        number = f"096   优化版   杯 X{cup[0]*1000:.0f} mm"
        path = ROOT / "research/reports/20261222-mug-x352-early-outcomes.mp4"
    elif transfer_case is not None:
        manifest, result = verified_result("EXP-20261221-091-mug-range-transfer", [])
        exp = manifest["execution"]["parameters"]["experiment"]
        cup, yaw, tray = exp["cases"][transfer_case]
        row = dict(result["rows"][transfer_case]["plan"], yaw=yaw, tray=tray)
        number = f"091   杯 X{cup[0]*1000:.0f}   盘 X{tray[0]*1000:.0f} mm"
        path = ROOT / f"research/reports/20261221-mug-091-{transfer_case}.mp4"
    elif entry_range:
        manifest, result = verified_result("EXP-20261221-090-mug-entry-range", [])
        exp = manifest["execution"]["parameters"]["experiment"]
        _, yaw, tray = exp["physical"]
        row, number = dict(result["rows"][exp["case"]], yaw=yaw, tray=tray), "090"
        path = ROOT / "research/reports/20261221-mug-x352-outcomes.mp4"
    elif cross_scene:
        manifest, result = verified_result("EXP-20261221-088-mug-isolated-scenes", [])
        case, number = result["rows"]["yaw_minus"], "088"
        _, yaw, tray = case["physical"]
        row = dict(case["integrated"], yaw=yaw, tray=tray)
        path = ROOT / "research/reports/20261221-mug-95-outcomes.mp4"
    else:
        manifest, result = verified_result("EXP-20261221-085-mug-more-distances", [])
        row, number = result["rows"]["combined"], "085"
        path = ROOT / "research/reports/20261221-mug-dual-outcomes.mp4"
    actual, cancel = row["actual"], row["cancel"]
    require(actual["execution"]["landed"] and cancel["placed"], "Missing verified outcome")
    first, left, right = actual["lift_frames"], actual["end_frames"], cancel["frames"]
    require(first["qpos"][-1] == left["qpos"][0] == right["qpos"][0] and
            first["time_s"][-1] == left["time_s"][0] and left["time_s"] == right["time_s"], "Fork drift")
    for end in (left, right):
        require(list(dict.fromkeys(first["phase"] + end["phase"])) == list(PHASES), "Missing phases")
    task = deepcopy(manifest["execution"]["parameters"]["task"])
    task.update(tray_xy_m=row["tray"], tile=None)
    task["cylinder"]["initial_center_world_m"] = first["qpos"][0][6:9]
    model, data = mug.scene(ROOT / task["model"], task, row["yaw"])
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.278, -.057, .10]
    camera.azimuth, camera.elevation, camera.distance = 216, -36, .59
    bold = ImageFont.truetype("msyhbd.ttc", 30)
    body = ImageFont.truetype("msyh.ttc", 23)
    small = ImageFont.truetype("msyh.ttc", 21)
    mint, blue = "#67edc5", "#92caff"
    colors = (mint, blue)
    labels = ("A    搬运到托盘", "B    放回原处")
    explanations = (f"托盘承重   ·   距盘心 {row['center_error_mm']:.2f} mm",
                    f"桌面承重   ·   距起点 {cancel['error_mm']:.2f} mm")
    phases = dict(PHASES, transfer="返回抓取点上方", lower="放回桌面", retreat="回到起点上方")
    command = ["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x720", "-r", "20", "-i", "-", "-c:v", "libx264", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    finish = left["time_s"][-1]
    fork = first["time_s"][-1]
    indices = list(np.linspace(0, finish, round(finish*10)+1)) + [finish]*40
    with mujoco.Renderer(model, height=480, width=640) as renderer, subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for t in indices:
            canvas = Image.new("RGB", (1280, 720), "#0b1e2c")
            pen = ImageDraw.Draw(canvas)
            title = number if transfer_case or paired_retreat or push_first else f"{number}    同一抓取，两种结果"
            pen.text((24, 14), f"{title}    /    杯把 {row['yaw']}°", font=bold, fill="white")
            pen.text((845, 20), "SO-101    /    MuJoCo 独立仿真    /    2×", font=small, fill="#bfd0d9")
            for j, end in enumerate((left, right)):
                f = first if t <= fork else end
                i = int(np.argmin(abs(np.asarray(f["time_s"])-t)))
                data.qpos[:] = f["qpos"][i]
                mujoco.mj_forward(model, data)
                require(not mug.contacts(model, data, "body")["forbidden_penetrations"], "Unexpected playback contact")
                renderer.update_scene(data, camera)
                x = 640*j
                canvas.paste(Image.fromarray(renderer.render()), (x, 132))
                pen.rectangle((x, 68, x+639, 131), fill=("#143839", "#16354e")[j])
                pen.text((x+24, 80), labels[j], font=bold, fill=colors[j])
                phase = (PHASES, phases)[j][f["phase"][i]]
                pen.text((x+605, 98), phase, font=body, fill="white", anchor="rm")
                xy = data.body("task_cylinder").xpos[:2]*1000
                line = explanations[j] if t == finish else f"杯心 XY    {xy[0]:.1f},  {xy[1]:.1f} mm"
                pen.text((x+24, 633), line, font=body, fill=colors[j])
            pen.line((640, 68, 640, 662), fill="#40586a", width=2)
            pen.rectangle((0, 616, round(1279*t/finish), 620), fill=mint)
            label = "两次抬升轨迹一致" if t <= fork else "从相同抬起状态分别执行"
            if t == finish:
                label = "两次均已松爪、撤回并通过静置验收"
            pen.text((24, 678), label, font=small, fill="#bfd0d9")
            pen.text((1248, 694), f"仿真时间   {t:05.2f} s", font=small, fill="#bfd0d9", anchor="rm")
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    render()
