# 可选研究旁车

本目录保存可复现研究所需的实验计划、实验专用配置、种子、运行记录、报告和产物。
产品代码、运行配置、脚本和测试不得导入或读取本目录。

首先看 [当前状态](../docs/status.md)。旧实验按问题查 [方法处置与旧证据导航](reports/method-disposition.md)，
不要求逐条复盘或重跑。已删除内容的哈希和 Git 恢复点位于 `retirements/`；旧 manifest 不被改写。

## 近期研究安排

[026 放置点朝向补偿对照](reports/20261215-mug-landing-compensation.md) · [逐组结果](reports/EXP-20261215-026-mug-landing-compensation.result.json)。离线，无模型调用。

[024–025 盘中有方块时的落点选择](reports/20261215-mug-tray-placement.md) · [逐组结果与回放](reports/EXP-20261215-025-mug-tray-placement.result.json)。含夹杯把落点偏差和用量估算。[偏差拆分诊断](reports/20261215-mug-handle-landing-offset.md)只读已有轨迹。

[022–023 Astra 托盘选择、改口与取消](reports/20261215-mug-tray-astra.md) · [夹杯把与杯身的对照视频](reports/20261215-mug-tray-astra.mp4)。现场用量及估算见报告。

[020–021 视觉托盘与落盘验收](reports/20261215-mug-tray.md) · [两路深度图](reports/20261215-mug-tray-depth.png) · [三个放置位置的轨迹](reports/20261215-mug-tray.mp4)。仅离线限定指令，无模型推理。

[019 Astra 与双深度现场决策](reports/20261215-mug-astra-session.md) 已完成，六次请求均有记录。复核使用原答。旧模型对照留档，不再例行运行。

[016 语言验证](reports/20261215-mug-unseen.md) · [017 双深度与 018 联合控制](reports/20261215-mug-camera.md)。先核对三字段原答与决策差异。018 只重放已核对的原答。

当前主线为[带把杯的指令与部位选择](experiments/mug.plan.md)。跨 Agent 续研从[交接说明](HANDOFF.md)进入，
从[结构化检查点](handoff.json)核对实际状态。启动前先查现有运行，保留失败与未查条件。
[001–005 配对结果](reports/20261215-mug-decisions.md)含接触图、实际命中、误判、数据和各轮来源。
[006–009 澄清对话](reports/20261215-mug-clarification.md)含缺图反例、补充前后对照、原文及字段错误。
[010–011 目的地授权](reports/20261215-mug-zone-comparison.md)对照本地与云端两种提示。仅复查已有结果，六次 Azure 授权已用完。
[012 改口与冲突](reports/20261215-mug-scenarios.md)含两条旧题复核和 24 条新回复。26 次调用已完成，复查使用原始记录。
[013–014 改口后的物理回放](reports/20261215-mug-revision.md)含派发前、运动中两组结果和三栏视频。只使用已保存的回复。
[015 单杯对话与仿真执行](reports/20261215-mug-session.md)使用本地 Qwen 现场推理和产品会话接口。已知姿态，派发前确认。

[转职研究计划](../docs/roadmap.md)安排接下来三个月的优先级。[固定高度与抓法选择原方案](experiments/grasp-selection-comparison.plan.md)
已完成 006–009 的[仿真对照、数据表与新进程复现](reports/20261214-height-comparison.md)。
延后的课题和资料保留在原处，另见[恢复条件](../docs/backlog.md)。
每次复盘将可复用的选择依据、计算、反例和资料链接整理到[技术知识库](../docs/技术知识库/README.md)。

## 已有研究顺序与证据

1. 固定目标的 SO-101 执行器运动；
2. 已知位置圆柱的接触抓取、A→B 搬运、释放和终态复核；
3. 用虚拟相机估计替换已知坐标，再接入有限自然语言任务；
4. 每轮改变一个相关变量，之后进行真机标定与受控任务验证。

正式里程碑保存计划与不可覆盖的执行记录；普通开发调试在同一阶段保留尝试和微调说明。
只有影响当前实验判据的前提才阻塞该阶段；相互独立的模块允许使用明确记录的理想化输入。

当前接触基线为 20261007-005/006，相机坐标前提为 20261008-001，固定场景中心估计为 20261008-002；
003/004 已用估计驱动原接触任务并通过新进程重复；005 已验证固定对象/B 的离线有限句式绑定与拒绝。
006 已重新采集双深度进行 X 单变量检查：0.300 m 基线通过，0.290 m 在低位侧抓 IK 停止，
0.310 m 未执行。007 已通过独立几何终点查询：原 X300 目标有合法水平姿态，原 X290 目标在支持
模型/固定滚转的精确水平要求下全部分支被排除；不是任意抓法或路径判定。008 已将六个关键位置
姿态预检前移到运动之前：X300 仍完成原任务且十组轨迹完全一致；X290 在 descend 前提处阻塞，
零物理推进/零迭代 IK，后四项明确未检查。这是拒绝门禁验证通过，不是 X290 搬运成功。
20261214-001 至 005 继续检查高度几何、中文反馈、75 mm 接触搬运、新进程重复和运动前选择。
两种抓法的选择仅保留在研究目录。见[逐项证据、回放与后续计划](reports/20261214-instruction-and-grasp-selection.md)。
[最小失败复盘](reports/EXP-20261008-006-cylinder-x-variation.review.md) 区分上游通过、执行失败及误命名回放；
实时闭环与 LLM 尚未执行。
后续资料队列不是这一阶段的阻塞项，不要求重跑历史脚本。

## 复核 2026-12-14 的结果

本机沿用原有的仿真环境。下面两条命令在项目根目录的 PowerShell 中运行，
不覆盖已有正式实验。其他机器可使用装有 `requirements-simulation.txt` 依赖的环境。

```powershell
. .\research\.venvs\mrbtp-demo-py312\Scripts\Activate.ps1
.\scripts\run.ps1 instruct --instruction "把圆柱放到B区"
```

复核输入时使用各自 manifest 的提交与工作目录。001 先于中文入口改动，需从该提交核对
`cli.py`、`visual_grasping.py` 和 `test_status.py`。各检出目录可能有 LF/CRLF 差异，
正式哈希以运行时字节为准。五轮共 297 条输入引用和 12 项产物已逐一核对，产物没有差异。
默认入口在 X290 的反馈及两候选选择结果分别见 002 和 005，不能用默认命令替代 005。

## 保留的后续资料队列

1. 复现 MRBTP-demo 的最小多机器人行为树，确认共享目标与异构动作模型如何协作；
2. 复现 RoCoBench 的一个多机械臂任务，记录提示词能力描述、碰撞反馈和失败边界；
3. 复现 TAMPURA grasping notebook，确认信息动作和不确定性状态；
4. 在本项目协议稳定后，建立 SO-101 单臂主动探索和三臂接力的正式对照实验。

以上均为待执行事项，不是已完成或已采纳结论。每次正式运行必须使用独立 `experiment_id`
和不可覆盖的 run manifest；人工复核状态与技术校验分开。

删除研究旁车前，必须把已采纳结论浓缩到 `docs/decisions/`，并运行
`experiment-management verify-detachable .`。
