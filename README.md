# First-Robots

当前研究单台 SO-101 如何根据中文指令、双路深度和运动约束选择搬运动作，或解释为何不能执行。
先在单臂仿真中验证，再考虑真实设备与多机器人协作。

近期以转职作品和面试准备为先，发表视实验结果与进度决定。

## 现场操作

运行 [单臂操作台](docs/overview.md#单臂操作台)。已配好项目仿真环境的 Windows 电脑可双击 [start-demo.cmd](research/start-demo.cmd)。打开后，尝试输入“麻烦把桌上这只带把的杯子放进托盘里，怎么抓你来判断。”先看 30° 时的两种预演，再改成 180°，重新分析并确认。可选用 Azure Astra 自由输入，或用离线示例体验。仅限本机仿真。

[![在网页中移动杯子和托盘后，仿真机械臂正在夹杯身转运](research/reports/20261216-mug-console-movedLive.png)](research/reports/20261216-mug-console.md)

## 面试演示入口（全部为仿真，结论待人工复核）

| 演示 | 素材 | 已验证到什么程度 | 边界 |
|---|---|---|---|
| 拿起后再决定 | [持杯仿真截图](research/reports/20261217-console-hold.png) · [网页复现步骤](research/reports/20261217-console-continuation.md) · [日语讲稿](docs/日语讲稿-单杯托盘.md) | 无托盘可提起。有托盘时“向左一点”追问距离，明确后左移并放盘 | 本轮离线限定句，仿真暂停保持，未连接真机 |
| 确认前转杯 | [下载后打开五步回放](research/reports/20261216-mug-change-feedback.html) · [039 新角度](research/reports/20261216-mug-heading-replan.md) · [040 提示修复](research/reports/20261216-mug-change-feedback.md) | 夹身计划撤回，重述后建议夹把。迟到的旧确认被拒，确认新计划后落盘 | 单进程绑定计划，039 使用 Astra，040 重放原答。页面为离线演示 |
| 同杯换指令 | [三栏视频](research/reports/20261215-mug-revision.mp4) | 013–014：举起后改乙区、取消都按新指令处理，旧计划不再执行 | 复用 012 保存的 Astra 原答离线回放；路线已偏向甲区后再改乙区会被拒绝；取消后杯子仍在夹爪中，能否持稳未验证 |
| 同指令换姿态 | [两种抓法视频](research/reports/20261215-mug-tray-astra.mp4) | 023：同一句话，杯把 180° 夹把、0° 夹身，两次都落盘 | 只有 0°/180° 两个朝向 |
| 应停而停 | [四格图](research/reports/20261215-demo-should-stop.png) | 023：限制冲突、托盘不可达、无托盘、确认前取消，均未启动机械臂 | 画面为初始场景 |
| 没见过的说法 | [027 报告](research/reports/20261215-mug-tray-language.md) | 转述、否定、冲突等 27 句，28 轮全部落到预登记状态，无越权就绪 | 句子由设计者撰写，模型未出错；未发确认、未执行搬运 |
| 像语音识别的说法 | [029 报告](research/reports/20261215-mug-tray-noise.md) | 填充词版 28/28；同音字版模型理解不变，程序只认字面“托盘”而追问 | 合成改写，未覆盖漏字和否定词丢失 |
| 漏掉「不要」 | [035 反例与逐轮反馈](research/reports/20261216-mug-tray-dropout.md) | 11 轮受损指令中 4 轮违背原意却进入待确认状态，同一句话在两个姿态下分别受阻和就绪 | 合成删词，未执行搬运，未测真实语音和人工纠错率 |
| 说“照老规矩”时该问什么 | [036 情境判断](research/reports/20261216-mug-context.md) | 固定指令改变偏好或现场条件，模型会询问惯用抓法或是否愿意换抓法。预期追问 5 项，实际追问 3 项 | 合成偏好和已有仿真观测，研究侧提案，无执行 |
| 旧确认能否启动新计划 | [037 报告](research/reports/20261216-mug-recovery.md) · [下载后本地打开四分支演示](research/reports/20261216-mug-recovery.html) | 纯文字迟到时误启动。绑定原计划后拒绝旧确认，新确认仍可落盘 | 离线重放完整回答，单进程串行，不验证短答理解 |
| 连续朝向与自然语言 | [038 三栏视频](research/reports/20261216-mug-heading-session.mp4) · [报告](research/reports/20261216-mug-heading-session.md) · [试用](docs/overview.md#单杯对话) | 固定托盘，Astra 在 30° 建议夹身、90° 报受阻、180° 建议夹把。两次确认后落盘。180° 禁碰杯把则停止 | 可选模式，已知空杯，确认由测试程序模拟，未验证两种都可行时如何择优 |
| 转动杯子（研究侧） | [三栏视频](research/reports/20261216-mug-turn-demo.mp4)（034：30° 夹杯身、90° 不动、180° 夹杯把）· [032 朝向—抓法图](research/reports/20261215-mug-heading-grasp-map.md) | 031：双深度连续估计 63 个条件误差 ≤0.56°；032：24 个朝向中 11 个有可行抓法，预演通过的 11 个全部执行成功，其余 13 个预演即拒绝；049（研究侧，夹持阶段换持物预测门禁）13/24，执行零接触；050 四个平移布景 44→49，零丢失 | 034 时仅支持三方向会话，038 已提供可选入口；无噪声、单杯型、一次运行；结果依赖本次托盘选侧规则 |
| 放得准不准 | [026 托盘](research/reports/20261215-mug-landing-compensation.md) · [030 甲乙区](research/reports/20261215-mug-zone-compensation.md) | 放置点随夹爪朝向旋转后，夹杯把的落点偏差：托盘 24–37→11–16 mm，甲乙区 22–29→5–10 mm | 托盘已采纳；甲乙区只离线对照，默认未改；甲乙区夹杯身乙区一组反而从 2.5 mm 变为 3.5 mm；杯子平移一组残差较大，[R9 只读诊断](research/reports/20261216-mug-turn-diagnosis.md)显示杯子在夹爪中多转约 3° |

尚未验证：连续朝向会话在未见角度的表现（默认仅识别三种朝向，邻近角度可能被归到最近一种，也可能被拒绝，范围随位置变化，见 [031](research/reports/20261215-mug-heading-recheck.md)；托盘会话可加 `--continuous-heading`）、真实相机与机械臂、多杯或搬运其他物品。讲稿草稿见 [日语讲稿](docs/日语讲稿-单杯托盘.md)。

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
