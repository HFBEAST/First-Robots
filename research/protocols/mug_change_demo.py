"""Build a self-contained, read-only 040 walkthrough using verified 039 poses."""
from base64 import b64encode
from html import escape
from io import BytesIO

import mujoco
import numpy as np
from PIL import Image

from first_robots.mug import scene
from research.protocols.mug_revision import checked_trace
from research.protocols.pick_place_evidence import ROOT, verified_result


def snapshots(run, row, yaw, frames):
    trace = checked_trace(run, row["trace"], [])
    params = run["execution"]["parameters"]
    task = dict(params["task"], tray_xy_m=params["tray_xy_m"], tile=None)
    task["cylinder"] = dict(task["cylinder"], initial_center_world_m=trace["cylinder_center_m"][0])
    model, data = scene(task["model"], task, yaw)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.32, -.04, .06]
    camera.distance, camera.azimuth, camera.elevation = .53, 180, -56
    with mujoco.Renderer(model, height=380, width=480) as renderer:
        for frame in frames:
            index = np.flatnonzero(trace["phase"] == "transfer")[-1] if frame == "transfer" else frame
            data.qpos[:] = trace["qpos"][index]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera)
            buf = BytesIO()
            Image.fromarray(renderer.render()).save(buf, format="PNG")
            yield b64encode(buf.getvalue()).decode("ascii")


def render():
    review, evidence = verified_result("EXP-20261216-040-mug-change-feedback", [])
    run, prior = verified_result(review["baseline"]["reference"], [])
    row = evidence["replay"]
    rotation = row["rotation"]
    first, changed, late = (rotation[k] for k in ("before", "changed", "stale"))
    new, done = row["turns"]
    start, end = (run["execution"]["parameters"]["experiment"]["cases"][k][1] for k in (0, -1))
    initial, = snapshots(run, prior["live"]["near_body"], start, [0])
    turned, carrying, final = snapshots(run, prior["live"]["rotated"], end, [0, "transfer", -1])
    steps = [
        ("提出任务", "先等用户确认", first, "夹身计划 1", initial, "转杯前的初始布景"),
        ("转杯后确认", "撤回原计划", changed, "没有可执行计划", turned, "托盘固定，杯把转向另一侧"),
        ("重述原句", "换抓法，再次询问", new, "夹把计划 2", turned, "预演通过，机械臂仍未启动"),
        ("旧确认迟到", "拒绝旧授权", late, "保留计划 2", turned, "确认绑定计划 1，不能启动计划 2"),
        ("确认新计划", "夹把落盘并松爪", done, f"落点偏差 {row['placement_error_mm']:.2f} mm", final,
         f"盘内余量 {row['wall_margin_mm']:.2f} mm，托盘承重 {done['report']['tray']['support_n']:.4f} N"),
    ]
    buttons, panels, rules = [], [], []
    for i, (label, title, event, state, photo, caption) in enumerate(steps, 1):
        checked = " checked" if i == 1 else ""
        buttons.append(f'<input id="s{i}" type="radio" name="step"{checked}><label for="s{i}">{i}　{label}</label>')
        rules.append(f"#s{i}:checked~#p{i}{{display:grid}}")
        extra = (f'<details><summary>查看搬运中的一帧</summary><img alt="转运阶段" src="data:image/png;base64,{carrying}"></details>'
                 if i == 5 else "")
        yaw = first["yaw"] if i == 1 else changed["yaw"]
        panels.append(f"""<article id="p{i}"><figure><img alt="{caption}" src="data:image/png;base64,{photo}">
<figcaption>{caption}</figcaption></figure><section><small>0{i} / 05　 ·　{event['status']}</small>
<h2>{title}</h2><p>{escape(event['message'])}</p><hr><b>{state}</b><p>执行前杯把估计　{yaw:.3f}°</p>
{extra}</section></article>""")
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>确认前转杯 · SO-101</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f1;color:#153635;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1040px;margin:4vh auto;padding:0 4vw}header,footer,small,figcaption{color:#476666;font-size:14px}
h1,h2{line-height:1.3;margin:16px 0}h1{font-size:clamp(26px,4vw,40px)}h2{font-size:28px}
blockquote{background:#d9ebe5;margin:20px 0;padding:12px 20px;border-left:4px solid #087267}
fieldset{border:0;padding:0;margin:0;min-width:0}legend{margin-bottom:10px;font-size:14px}
input{position:absolute;opacity:0;width:1px}label{display:inline-block;padding:9px 14px;background:white;border:1px solid #acc4bf;border-radius:8px;cursor:pointer;margin:0 8px 8px 0}
input:checked+label{background:#164a46;color:white}input:focus-visible+label{outline:3px solid #ba6b02}
article{display:none;background:white;margin:10px 0 16px;border-radius:14px;grid-template-columns:1.1fr 1fr;overflow:hidden}
figure{margin:0;background:#e2eae8}img{width:100%;display:block}figcaption{padding:10px 14px}
section{padding:clamp(18px,3vw,36px)}b,summary{color:#00695c}summary{cursor:pointer}hr{border:0;border-top:1px solid #d8e3e0;margin:24px 0}
@media(max-width:680px){article{grid-template-columns:1fr}label{padding:6px 9px}}
""" + "".join(rules) + """</style><main><header>FIRST-ROBOTS　/　SO-101　　039 + 040　·　离线回放</header>
<h1>确认之前，杯子被转了一下</h1>
<blockquote>""" + escape(first["input"]) + """</blockquote>
<fieldset><legend>选择事件，查看当时的反馈和计划</legend>""" + "".join(buttons + panels) + """</fieldset>
<footer>固定托盘 · 33.625° → 183.125° · 双路虚拟深度 · 单杯仿真<br>
场景按 039 的初始姿态与轨迹渲染。040 使用存档原答复查，修正撤回提示。确认由测试程序模拟。页面不调用模型或控制设备。</footer></main></html>"""
    (ROOT / "research/reports/20261216-mug-change-feedback.html").write_text(page, encoding="utf8", newline="\n")


if __name__ == "__main__":
    render()
