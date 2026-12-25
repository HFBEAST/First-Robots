# 架构

## 设计原则

产品运行时以类型化契约连接语言、感知、规划和控制。所有安全相关判断保留在确定性模块中；
Agent 只能查询证据、提出候选动作和解释结果。研究代码通过适配器评价产品接口，产品不读取研究目录。

## 当前单臂执行路径

```text
known-coordinate baseline / bounded instruction -> registered symbolic intent
  -> one dual-depth snapshot -> source-site binding (later: live observation)
  -> six-endpoint preflight -> bounded deterministic IK
  -> joint/actuator limits + sampled collision gate
  -> MuJoCo position actuators + per-step state/contact checks
  -> trajectory + observed terminal state -> Chinese outcome feedback
```

`src/first_robots/simulation.py` 提供独立的运动与回放接口；默认模型位于 `assets/so101`，运行配置位于
`config/sim_reach.json`。运行时不依赖 `research/`。研究运行器调用产品公开接口并保存配置、代码与模型
哈希、轨迹、结果和审图。已知坐标输入属于控制基线；冻结视觉估计通过独立适配器替换源端目标。

`src/first_robots/grasping.py` 提供自由圆柱场景、五轴侧夹位姿求解和确定性阶段执行：接近、下降、闭爪、
抬升、搬运、下降、释放、撤离。`config/sim_pick_place.json` 固定当前任务输入。对象是有质量的自由体，
执行中只写关节执行器命令；回放函数才重新赋值记录的物体状态。预期夹爪/支撑接触与禁用接触分开检查；
阶段前提失败停止下游执行。语言层最终调用经过验证的技能接口；当前流程不需要 LLM 或多 Agent。

`src/first_robots/depth.py` 定义产品侧 `DepthFrameSource.capture(camera_name)`、米制前向深度和
右/下/前光学坐标合同，提供名义虚拟采集与 pixel→world 变换。当前只验证观察前提，不生成动作。
硬件适配器将来提供同类帧及独立标定，不调用 MuJoCo。旧 `research/protocols/` 合同只供历史复现，
不作为产品运行时的第二事实源。离屏深度关闭多重采样，单位、frame/version 和无效样本显式拒绝。

`src/first_robots/perception.py` 提供同姿态空场景/当前深度差分和单个直立圆柱的确定性中心拟合。
XY 来自深度表面，Z 来自支撑平面与已知半高先验；缺失双源、多个分量或退化拟合显式拒绝。
不提供真实传感器噪声阈值。`visual_grasping.py` 将验证后的双深度快照估计绑定到三个源端抓取目标，
再调用原有接触控制；无效感知先于运动拒绝。`config/sim_depth_grasp.json` 固定相对偏移与 frame/version，
不从物体初始化真值计算目标。目的地及运动门禁不变；当前是前馈快照接口，不是实时视觉闭环。

`language.py` 是离线有限中文祈使句基线：完整句式匹配后解析注册对象/区域，输出严格五字段意图。
未知、缺失或歧义目标不生成意图；独立校验器拒绝版本错误、未注册 ID 及坐标/安全覆盖等额外字段。
`visual_grasping.simulate_instruction_pick_place` 只允许当前圆柱→B 技能，再走原感知/控制门禁。
`ground` CLI 只预览，不执行。此圆柱入口保持确定性语法。

`visual_grasping.simulate_scene_instruction` 使用同一派发函数，传入延迟采集函数。
只有意图和技能匹配后，`capture_scene_depth` 才创建独立虚拟场景，静置并复核支撑和禁用接触，
在相同关节姿态下渲染空场和当前场景。原接口仍可直接传入冻结快照。版本或观测失败在控制前
返回错误详情。搬运报告的 `motion_started` 只反映任务控制器中的物理推进，不含观测准备。

`feedback.instruction_feedback` 根据原因码、阶段和终态检查生成中文反馈，不发起动作。
观测失败、预检受阻、模型无法判断、执行失败及需要澄清分别呈现。报告成功须有控制调用、
运动、完成、B 区容纳和释放支撑证据。默认入口只运行原抓法，研究中的第二候选未接入产品。

`reachability.analyze_horizontal_side_pose` 是独立的水平侧抓终点查询：从支持的 SO-101 模型提取
连杆/轴/工具偏移，枚举水平姿态几何分支，再用 FK 和原数值判据复核。返回可达、精确水平终点
不可达或未确定；不支持的模型、数值边界和 FK 矛盾不输出确定的否定。它不运动，不读取研究，
不替代碰撞/路径/夹持验证；不是所有机械臂通用的解析 IK。

`preflight_pick_place_endpoints` 与控制器共享 `grasping.PICK_PLACE_PHASES`，在任何物理推进前检查
六个位置姿态，使用对应阶段的开/闭爪命令。全部具有精确水平终点见证才返回 ready；首个阻塞或
未确定项停止，显式列出未检查阶段。控制器记录 `preflight` 和 `motion_started`，后者不同于公开
控制函数被调用。这个保守前提不判断容差邻域或替代抓法；ready 后仍使用原迭代 IK、采样路径、
实际接触和终态门禁，不直接执行解析候选，也不保证搬运成功。

## 单杯会话

`first_robots.mug_demo` 以本机 HTTP 提供单操作者网页。仅允许固定页面文件与同源 JSON 请求，每次只处理一个操作。新请求携带上一次响应的随机标识，服务端保留展示过的计划对象，再调用 `MugSession.confirm`。重置、改布景和旧页面不会把旧授权转给新计划。视角独立于布景与决策。Astra 只在会话需要语言判断时调用。

执行期间，`grasping._simulate_scene` 在物理检查后透过可选回调提供仿真步。网页端按仿真时间采样，读出 MuJoCo 图像、阶段与杯心高度。服务以逐行 JSON 返回帧和最后的验收消息。预演不传执行帧，默认命令行无回调。画面不作为视觉决策输入。

托盘模式可选 `--continuous-heading`。此时 `MugSession` 用 `estimate_handle_heading` 从两路深度估计浮点朝向，计划和预演保留原精度。确认时重新观测，场景变化则撤回。执行世界按实际布景构建，动作依据观测生成。默认三方向估计保持不变。

操作台另开 `MugSession(tolerant=True)`。此时夹取参数取自 `config/sim_mug.json` 的 `tolerant_grasp`，观测改用 `mug_pose.estimate_pose`：先用空桌校平每台相机，再用加权最小二乘把已知杯子和托盘形状贴合到两路点云。它返回的字段与 `estimate_handle_heading` 相同，并在形状、相机一致性、盘底和多余物体检查不过时抛出原因。命令行与冻结的研究脚本不开此项。

操作台还打开 `clutter=True`，须与 `tolerant` 同用。观测改用 `mug_things.estimate_scene`：高出桌面、又不属于杯子和托盘的点按小格记下高度，合成 `things`。预演世界把它们放成固定立柱，执行世界用布景里的真实物体。两种抓法都不通过时，`advise` 先在空桌上预演，查出沿途会碰到的东西，选人动手最少的一种，再把其余东西放回完整预演，通过才说出口。`things` 不进入发给模型的上下文。

`mug --tray-xy X Y` 和 `--missing-tray` 默认使用离线限定指令。加 `--astra` 时只预演托盘的两种抓法。模型返回动作、托盘目标变化、部位限制和建议，程序再核对。缺盘、精确取消和执行确认不发模型请求。`TrayScene` 只提供物理布景。`estimate_mug` 从背景和当前深度分离杯子与浅盘，`tray.locate` 以已知盘型分别估计两路盘心。`Plan` 固定观测值，预演在估计场景进行，确认时复查杯与盘，成功后在独立物理场景按估计坐标执行。盘底几何投影余量、盘面支撑和松爪共同决定结果。托盘模式的 `region_b_contains_cylinder` 表示杯底在实际内壁范围内。原区域模式保留半径判据。相机未持续跟踪运动。

甲乙区模式 `mug --astra` 在 `MugSession` 中按双深度估计分别预演甲乙区域的夹把和夹身方案。每轮只把当前用户文字、上轮结构化状态、测量值和预演摘要传给 `mug_astra`。四字段分别表示本轮动作、区域变更、部位限制变更与合并后建议。前三项沿用会话规则，第四项须满足当前限制和预演证据。建议不一致时不换抓法，撤回并追问。用户明确确认后再观察、核对计划版本和位姿、独立执行及复核。模型不能下发控制量或确认。Azure 失败中止，无并行模型或隐式回退。停用 `--astra` 即关闭云端调用。

可选 `mug --vision` 通过 `mug_vision.capture_mug_depth` 采集空桌和有杯深度。`estimate_mug` 只读深度与标定。两路几何方向一致时用估计位置预演，确认时重新观测。估计变化或失败就丢弃计划。仿真执行保留场景初始位置，仅控制目标来自估计。下文为已知姿态基线。

`mug` 入口使用 `config/sim_mug.json` 的单桌面、甲乙区域与夹持参数。由命令行指定朝向，未经过圆柱检测器。`mug_language.local_model` 在独立进程加载本地权重，每次只接收当前一句话，输出动作、区域变更、部位变更。`MugSession` 保存当次进程内的请求、限制、区域和版本。没有跨会话自然语言记忆。取消、未识别或格式错误撤销旧计划。模型无法发出执行确认。

`mug.trial` 构建自由刚体空杯并检查允许的接触。与圆柱共用 `grasping._simulate_scene` 的关节、可达性、路径、夹持、释放检查。无限制时按杯把、杯身顺序预演，首个通过者入选。只允许一处时绝不回退到另一处。确认后创建独立仿真再次执行，结果和 GIF 均取自执行轨迹。已知初态在同步会话内固定，未实现执行中取消。`instruct` 不依赖本地模型。关停新功能只需不用 `mug`，旧入口仍可独立运行。

## 后续多机器人组件草案

| 组件 | 职责 |
|---|---|
| Shared Belief Store | 保存物体、人员、障碍、机器人和资源的带来源、时间、置信度、版本的事实 |
| Capability Registry | 保存每台机器人的静态规格、动态状态、技能契约和正式证据范围 |
| Grounding Agent | 把自然语言转成符号目标并识别缺失信息 |
| Exploration Planner | 在信息不足时选择受预算约束的观察或试探动作 |
| Team Coordinator | 形成联合任务骨架、分配机器人并预约物体与交接区域 |
| Robot Capability Agent | 查询本机可见性、IK、碰撞、负载、抓取和交接可行性 |
| Robot Executor | 执行通过门禁的类型化技能，并流式报告阶段与后置条件 |
| Evidence Reviewer | 判断成功、重规划、不可观测、不可行、执行失败或无法评估 |
| Memory Curator | 从正式运行提出新的能力版本；不覆盖原始记录或自动批准结论 |

## 依赖与数据流

```text
instruction
  -> Grounding Agent
  -> Shared Belief Store <-> perception / observations
  -> Team Coordinator <-> Capability Registry / per-robot Capability Agents
  -> versioned joint plan + resource reservations
  -> per-robot Executors -> deterministic safety and control
  -> execution events / observations
  -> Evidence Reviewer -> replan or terminal assessment
  -> append-only experience -> reviewed capability update proposal
```

`research/` 可以生成故障场景、对照配置和正式 run，但只能通过产品公开接口观察和调用产品。

## 对外入口

- `scripts/run.ps1` 提供状态、虚拟 reach/pick-place、ground 预览、instruct 指令仿真和 mug 会话，支持 UTF-8 管道。
- `scripts/governance.ps1`：薄治理入口，转发到安装的 Experiment-Management CLI。
- `src/first_robots/cli.py`：当前最小产品入口；后续不得承担可复用业务逻辑。

## 首批待冻结协议

`BeliefFact`、`RobotCapability`、`SkillContract`、`PlanStep`、`ExecutionEvent`、
`TerminalAssessment`。这些草案留供后续多机器人研究，当前单臂运动和抓取不依赖全部协议冻结。
