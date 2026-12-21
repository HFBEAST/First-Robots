"""Render a verified independent execution from recorded joint and mug states, with no physics rerun."""
import hashlib
import subprocess

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from first_robots import mug
from research.protocols.pick_place_evidence import ROOT, read_json, verified_result

PHASES = {
    "fixture_settle": "初始静置", "via": "高处中转", "pregrasp": "到达侧面入口",
    "descend": "避开杯把进入抓点", "close": "夹紧杯身", "lift": "抬离桌面", "transfer": "转运",
    "lower": "放到托盘上", "release": "松开夹爪", "withdraw": "侧向退出",
    "clear": "抬高夹爪", "retreat": "回到托盘上方", "final_settle": "静置验收",
}


def render(*, near=False, reverse=False, transfer=None, stopped=False, resumed=False, alternative=None, holding=False):
    if holding:
        rid = "EXP-20261221-081-mug-staged-controls"
        run = read_json(ROOT / f"research/runs/{rid}.json")
        source = ROOT / f"research/reports/{rid}.result.json"
        item, = [a for a in run["artifacts"] if ROOT / a["path"] == source]
        if run["results"]["passed"] or item["sha256"] != "sha256:" + hashlib.sha256(source.read_bytes()).hexdigest():
            raise ValueError("Expected the preserved 081 stop")
        row = read_json(source)["observations"]["rows"]["combined"]
        tray = row["tray"]
        path = ROOT / "research/reports/20261221-mug-holding-stop.mp4"
        title = "081   组合场景 98°   /   抬起后复核放盘与放回"
    elif alternative is not None:
        run, obs = verified_result("EXP-20261220-075-mug-rejected-routes", [])
        sample = obs[alternative]
        if alternative == "near":
            slot = sample["extra"][-1]
            row = slot["adaptive"]
            label = f"近基座 90°  /  入口 {slot['index'] + 1}"
        elif alternative == "yaw105":
            initial = sample["control"]["before"]["control"]
            row = initial["rows"][initial["last"]]
            label = f"原位 105°  /  抓高 {row['execution']['site_m'][2]*1000:.0f} mm"
        else:
            raise ValueError("No independent execution for this case")
        check = sample["checks"][-1]
        if not (sample["decision"] == "landed" and check["passed"] and check["count"] == 8
                and row["execution"]["path"] == check["path"] != sample["checks"][0]["path"]):
            raise ValueError("Missing verified alternative")
        tray = row["tray"]
        path = ROOT / f"research/reports/20261220-mug-alt-{alternative}.mp4"
        title = f"075  {label}  /  撤爪位移 {row['withdrawal_mm']:.2f} mm"
    elif resumed:
        run, obs = verified_result("EXP-20261220-074-mug-resume-entries", [])
        sample = obs["combined"]
        selected = sample["extra"][-1]
        row = selected["alternative"]["reverse"]["base_exit"]
        if selected["index"] != sample["selected_index"] or row["decision"] != "landed":
            raise ValueError("No verified resumed execution")
        tray = row["tray"]
        path = ROOT / "research/reports/20261220-mug-resume-entries.mp4"
        title = f"074   组合场景   /   入口 {selected['index']+1}   /   撤爪位移 {row['withdrawal_mm']:.2f} mm"
    elif stopped:
        run, replay = verified_result("EXP-20261220-070-mug-withdrawal-replay", [])
        _, original = verified_result(run["execution"]["parameters"]["experiment"]["predecessor"], [])
        row = dict(original["combined"]["rows"]["baseline"], execution=replay["111"])
        tray = row["tray"]
        path = ROOT / "research/reports/20261220-mug-withdrawal-stop.mp4"
        title = "069   组合场景   /   杯把 98°   /   撤爪受阻"
    elif transfer is not None:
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
    if holding:
        frames = row["lift_frames"]
        valid = (row["decision"] == "holding" and "end_frames" not in row and "execution" not in row
                 and row["lift"]["held"] and list(dict.fromkeys(frames["phase"])) == list(PHASES)[:6]
                 and row["preview"]["blocking"][0][:2] == ["handle_grip", "tray_y1"]
                 and row["actual_back"]["blocking"][0][:2] == ["handle_grip", 36])
    else:
        ex = row["execution"]
        frames = ex["frames"]
        valid = ex["landed"] and ex["reached"] == list(PHASES)
    if stopped:
        valid = (not ex["landed"] and ex["reason"] == "forbidden_actual_penetration:withdraw"
                 and ex["blocking"][0][:2] == ["handle_grip", "tray_y1"]
                 and ex["reached"] == list(PHASES)[:9] and frames["phase"][-1] == "withdraw")
    if not valid or len(frames["qpos"]) != len(frames["time_s"]):
        raise ValueError("Missing verified phase or frame")
    task = dict(run["execution"]["parameters"]["task"], tray_xy_m=tray, tile=None)
    task["cylinder"]["initial_center_world_m"] = frames["qpos"][0][6:9]
    model, data = mug.scene(ROOT / task["model"], task, row.get("yaw", 90))
    camera = mujoco.MjvCamera()
    views = [([.255, -.055, .105], .60, 216, -30), ([.347, -.06, .06], .475, 180, -84)]
    large = ImageFont.truetype("msyhbd.ttc", 31)
    title_font = ImageFont.truetype("msyhbd.ttc", 26) if alternative or holding else large
    small = ImageFont.truetype("msyh.ttc", 23)
    command = ["ffmpeg", "-loglevel", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x640", "-r", "20", "-i", "-", "-c:v", "libx264", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    times = np.asarray(frames["time_s"])
    indices = [int(np.argmin(abs(times - t))) for t in np.linspace(0, times[-1], 396)]
    if stopped or holding:
        # Stop at the recorded event and keep it visible for two seconds.
        indices = [int(np.argmin(abs(times - t))) for t in np.linspace(0, times[-1], round(times[-1]*10)+1)]
        indices.extend([len(times)-1] * 40)
    with mujoco.Renderer(model, height=480, width=640) as renderer, subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i in indices:
            data.qpos[:] = frames["qpos"][i]
            mujoco.mj_forward(model, data)
            if (near or reverse or transfer or resumed or alternative or holding) and mug.contacts(model, data, "body")["forbidden_penetrations"]:
                raise ValueError(f"Playback interference at {i}")
            at_stop = (stopped or holding) and i == len(times)-1
            if stopped:
                hits = mug.contacts(model, data, "body")["forbidden_penetrations"]
                if bool(hits) != at_stop or (hits and hits[0][:2] != ex["blocking"][0][:2]):
                    raise ValueError(f"Recorded contact differs at {i}")
            canvas = Image.new("RGB", (1280, 640), "#102837")
            pen = ImageDraw.Draw(canvas)
            for j, (focus, distance, azimuth, elevation) in enumerate(views):
                camera.lookat[:] = focus
                camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
                renderer.update_scene(data, camera)
                canvas.paste(Image.fromarray(renderer.render()), (640*j, 76))
            pen.text((24, 15), title, font=title_font, fill="white")
            pen.text((755 if stopped or reverse or transfer or resumed or alternative or holding else 810, 23), "SO-101    /    MuJoCo 独立执行回放    /    2×", font=small, fill="#b9dce5")
            pen.rectangle((0, 556, int(1279 * times[i] / times[-1]), 561), fill="#4ce1bd")
            name = frames["phase"][i]
            if at_stop:
                pen.rectangle((0, 556, 1280, 639), fill="#872f24")
            if holding and at_stop:
                pen.text((24, 578), "持杯停止", font=large, fill="white")
                pen.text((224, 585), "预演受阻    放盘时杯把碰盘壁    /    放回时杯把碰夹爪", font=small, fill="white")
                pen.text((960, 585), f"仿真暂停    {times[i]:05.2f} s", font=small, fill="white")
                proc.stdin.write(canvas.tobytes())
                continue
            pen.text((24, 578), "杯把碰到盘壁，已停止" if at_stop else PHASES[name],
                     font=large, fill="white" if at_stop else "#72f0d1")
            center = data.body("task_cylinder").xpos[:2] * 1000
            pen.text((410, 585), f"杯心 XY   {center[0]:.1f},  {center[1]:.1f} mm", font=small, fill="white")
            pen.text((960, 585), f"仿真时间    {times[i]:05.2f} s", font=small, fill="white")
            proc.stdin.write(canvas.tobytes())
        proc.stdin.close()
        if proc.wait(timeout=60):
            raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    render()
