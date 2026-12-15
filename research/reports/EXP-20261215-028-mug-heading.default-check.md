# 028 运行后核对 · 默认 estimate_mug 未变

开发核对，不属于正式运行。212ffeb 主检出、项目仿真解释器、`PYTHONPATH=src;.`，2026-12-15 22:32 +09:00 运行。把 `c7890df` 的 `mug_vision.py` 原文加载为独立模块，与重构后的函数对同一深度帧比较，第二列为输出逐字段相同。

```python
"""Compare refactored estimate_mug with the pre-change source of commit c7890df on the same depth frames."""
import importlib.util, json, subprocess, sys, tempfile
from pathlib import Path
src = subprocess.run(["git", "show", "c7890df:src/first_robots/mug_vision.py"], capture_output=True, check=True).stdout
path = Path(tempfile.mkdtemp()) / "old_mug_vision.py"
path.write_bytes(src)
spec = importlib.util.spec_from_file_location("first_robots.old_mug_vision", path)
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
from first_robots.mug_vision import capture_mug_depth, estimate_mug
t = json.load(open("config/sim_pick_place.json", encoding="utf-8"))
def run(f, p, **k):
    try: return f(p, **k)
    except ValueError as e: return "rej:" + str(e)
for xy, y in (([0.33, 0.03], 4), ([0.355, 0], 45), ([0.355, 0], 180), ([0.355, 0], 0), ([0.355, 0], 90)):
    p = capture_mug_depth(t, xy, y); a, b = run(estimate_mug, p), run(old.estimate_mug, p)
    print(y, a == b, a if isinstance(a, str) else a["yaw"])
t["tray_xy_m"] = [0.355, 0.12]
p = capture_mug_depth(t, [0.355, 0], 180)
print("tray_180", run(estimate_mug, p, with_tray=True) == run(old.estimate_mug, p, with_tray=True))
```

输出：

```text
4 True 0
45 True rej:杯把方向不在当前支持范围内
180 True 180
0 True 0
90 True 90
tray_180 True
```
