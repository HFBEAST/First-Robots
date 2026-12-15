# First-Robots

当前研究单台 SO-101 如何根据中文指令、双路深度和运动约束选择搬运动作，或解释为何不能执行。
先在单臂仿真中验证，再考虑真实设备与多机器人协作。

近期以转职作品和面试准备为先，发表视实验结果与进度决定。

**同一句话，两种抓法**　[观看夹杯把与夹杯身的托盘搬运](research/reports/20261215-mug-tray-astra.mp4) · [Astra 现场判断、追问与拒绝](research/reports/20261215-mug-tray-astra.md)。运行 `mug --astra --tray-xy 0.355 0.120`，坐标用于搭建仿真场景，动作目标由相机估计。

**托盘换位置，杯子跟着放**　[三组仿真回放](research/reports/20261215-mug-tray.mp4) · [双相机观测与失效反馈](research/reports/20261215-mug-tray.md) · [离线运行](docs/overview.md#单杯对话)。同一句指令，观测决定目的地。确认前托盘移动或消失，旧计划立即撤回。

**试用单杯对话**　用 `mug --astra` 让 Azure Astra 结合中文要求、上轮任务、两台固定虚拟深度相机的估计和仿真预演建议抓法。明确确认后才执行。当前只支持单个已知杯型的空杯。云端模式按调用计费，保留离线入口及圆柱指令。

[运行与限制](docs/overview.md#单杯对话) · [改口搬到乙区的演示](research/reports/20261215-mug-session.gif) · [11 段验收对话](research/reports/20261215-mug-session.md) · [早期抓法对照](research/reports/20261215-mug-decisions.md) · [跨 Agent 交接](research/HANDOFF.md)

[三个月转职研究计划](docs/roadmap.md) · [技术知识库](docs/技术知识库/README.md) · [演示与追问](docs/技术知识库/12-演示与追问.md) · [暂缓方向与恢复条件](docs/backlog.md)

首次进入项目时依次阅读：

1. `project.json`
2. `docs/overview.md`
3. `docs/architecture.md`
4. `docs/status.md`

查看当前状态：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run.ps1 status
```

激活装有 `requirements-simulation.txt` 依赖的 Python 虚拟环境后，可试用中文仿真入口。

```powershell
./scripts/run.ps1 instruct --instruction "把圆柱放到B区"
./scripts/run.ps1 instruct --instruction "把圆柱放到"
```

第一条尝试搬运并复核结果，第二条询问目的地。默认入口只用固定抓法。
[抓法选择与回放](research/reports/20261214-instruction-and-grasp-selection.md)记录研究中的两候选对照。
[固定高度与自主选择的配对实验](research/reports/20261214-height-comparison.md)给出 12 个新位置的实测、停止案例与计算代价。

执行产品验证：

```powershell
python -m unittest discover -s tests -v
```

研究是 `research/` 中可整体拆卸的证据旁车。产品源码、运行配置、脚本和测试不得读取它。
正式研究结论必须拥有通过校验的 run，并保持人工采纳状态独立。
