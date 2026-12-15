"""Derived display of the verified 032 heading-to-grasp map. No physics stepping, no model.

Run from a checkout with PYTHONPATH=src;. : python -X utf8 -B -m research.protocols.mug_grasp_map_figure
Overwrites only research/reports/20261215-mug-heading-grasp-map.png.
"""
import math

from PIL import Image, ImageDraw, ImageFont

from research.protocols.pick_place_evidence import ROOT, verified_result

RID = "EXP-20261215-032-mug-heading-grasp-map"
COLORS = {"body": (46, 125, 196), "handle": (230, 140, 30), "none": (205, 205, 205)}
LABELS = {"body": "夹杯身可行", "handle": "夹杯把可行", "none": "两种都未通过预演"}


def font(size):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
    except OSError:
        return ImageFont.load_default()


def render():
    _, results = verified_result(RID, [])
    rows = results["conditions"]
    img = Image.new("RGB", (1120, 820), "white")
    d = ImageDraw.Draw(img)
    cx, cy, r0, r1 = 330, 400, 90, 270
    for row in rows.values():
        yaw = row["commanded_yaw_deg"]
        ok = [p for p in ("body", "handle") if row["parts"][p]["preview_passed"]]
        kind = ok[0] if ok else "none"
        # Screen: world +X up (away from the robot base), world +Y left.
        start, end = -90 - yaw - 7.5, -90 - yaw + 7.5
        d.pieslice([cx - r1, cy - r1, cx + r1, cy + r1], start, end, fill=COLORS[kind], outline="white", width=2)
        a = math.radians(-90 - yaw)
        tx, ty = cx + (r1 + 26) * math.cos(a), cy + (r1 + 26) * math.sin(a)
        d.text((tx, ty), f"{yaw}°", fill="black", font=font(15), anchor="mm")
    d.ellipse([cx - r0, cy - r0, cx + r0, cy + r0], fill="white")
    d.text((cx, cy - 12), "杯把指向", fill="black", font=font(20), anchor="mm")
    d.text((cx, cy + 16), "（俯视）", fill="gray", font=font(16), anchor="mm")
    d.line([cx, cy + r1 + 50, cx, cy + r1 + 85], fill="black", width=3)
    d.text((cx, cy + r1 + 98), "机械臂底座方向（−X）", fill="black", font=font(16), anchor="mm")
    d.text((30, 24), "032 杯把朝向—可行抓法（仿真，空托盘，杯心 0.355, 0）", fill="black", font=font(24))
    y = 120
    for kind in ("body", "handle", "none"):
        d.rectangle([700, y, 730, y + 24], fill=COLORS[kind])
        d.text((740, y + 12), LABELS[kind], fill="black", font=font(18), anchor="lm")
        y += 44
    s = results["statistics"]
    notes = [f"24 个朝向中 {24 - len(s['no_feasible_grasp'])} 个有可行抓法",
             f"预演通过 {s['executed']} 个组合，执行失败 {len(s['execution_failed'])} 个",
             f"落点误差：杯身 ≤{s['max_placement_error_mm']['body']:.1f} mm，杯把 ≤{s['max_placement_error_mm']['handle']:.1f} mm",
             "30°–150° 托盘在 −Y 侧，其余在 +Y 侧",
             "无噪声仿真，研究侧，非产品默认"]
    for n, text in enumerate(notes):
        d.text((700, 290 + n * 34), text, fill="black", font=font(16))
    path = ROOT / "research/reports/20261215-mug-heading-grasp-map.png"
    img.save(path)
    return path


if __name__ == "__main__":
    print(render())
