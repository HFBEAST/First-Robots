# 项目概览

## 目标

First-Robots 的当前目标是在现实桌面场景中，用一台 SO-101、两台固定深度相机和一台腕部 RGB 相机，
理解自然语言指令后，根据观测、技能和运动约束判断能否定位、抓取并移动目标物体。
信息不足时追问，无法执行时说明限制，执行后复核结果。首个任务是将已知直立圆柱从 A 放到 B 区。

先完成简单 MuJoCo 场景中的机械运动与接触抓取，再接入虚拟视觉和语言，扩展受控变量，最后进行真机
标定与受控任务验证。多机器人接力和协同留作后续方向，不作为当前单臂任务的前置条件。

## 近期工作

主线为 Astra 结合虚拟双深度和接触仿真的单杯搬运。历史 [Qwen 与抓法对照](../research/reports/20261215-mug-decisions.md)留档。只在需要离线展示或隔离具体问题时再启用本地模型。
单杯入口在现场计算预演，不读取历史答案。保留圆柱指令和双深度入口。换 Agent 时读取[共享交接](../research/HANDOFF.md)。

按[三个月转职研究计划](roadmap.md)优先交付可复现、可解释的单臂作品。[抓取高度和停止对照](../research/reports/20261214-height-comparison.md)
已完成仿真评价，可用于日语面试准备。真实感知与真机任务按设备条件分开安排。发表随结果和写作余量决定。
长期目标中的硬件数量和布局仍可调整，详见[深度相机选型](技术知识库/01-深度相机数量.md)。
每次复盘把可复用的方法、替代方案与反例整理进[技术知识库](技术知识库/README.md)，
低优先级方向保留在[暂缓清单](backlog.md)中。

## 用户与边界

- 主要用户：机器人研究者、系统开发者和实验人工复核者。
- 当前阶段：单臂仿真；固定目标运动、已知坐标及冻结双深度快照驱动的圆柱接触搬运已通过正式技术校验。
  已有有限中文指令仿真入口和结果反馈。两个抓取高度的自主选择仅在研究中验证。
  单杯入口支持 Astra 和历史本地模型，通用语言理解、实时视觉闭环和真机能力仍待验证。
- 当前研究平台目标：先在 MuJoCo 中使用 SO-101 / SO-ARM101 模型验证，再逐级转向真机。
- LLM 用于语言 grounding、方案提议和解释；不直接负责关节控制或安全判定。
- 控制基线可以显式使用已知目标坐标；视觉任务必须用相机估计替换该输入，并保留真值用于独立评价。
- 研究旁车是可选证据支持；删除它不能破坏产品测试或运行入口。

## 单臂操作台

**本机已配置的 Windows 研究环境**　双击 [start-demo.cmd](../research/start-demo.cmd)。已有服务时会打开本机页面，重新载入会开始新会话。首次启动时需有 Azure CLI 登录及部署访问权。云端启动失败可以按提示改走离线。只想离线时直接按下面的方式启动。

**独立产品环境**　在项目根目录用 PowerShell 激活已安装 `requirements-simulation.txt` 的 Python 3.12 虚拟环境，按需选择一行运行。没有激活时也可追加 `-Python` 和解释器路径。产品入口与网页独立于研究材料。

```powershell
./scripts/demo.ps1 -Astra
./scripts/demo.ps1
```

从本机 8765 起查找，最多检查 8 个端口。只复用源码、界面、配置指纹和运行模式匹配的服务，遇到旧版或不同模式会另开端口。请用启动器实际打开的地址。可用 `-NoBrowser` 或 `-Port 8766`，在启动窗口按 Ctrl+C 停止服务。只供一个用户和一个标签页操作。刷新、重置、切换模式都会清空会话。每轮上限 16 个会话操作，完成后重置再试。

1. **设置布景。** 用滑块或数字框调整杯子与托盘中心的 X、Y（毫米）和杯把朝向（度），数字输入后按 Tab 生效。可以换侧、移除托盘、选择全景、近景或俯视。“桌上其他东西”可加盒子或圆罐，最多 4 件。编辑范围只限定布景，可能摆出受阻或无法观测的场景。
2. **分析指令。** Azure 模式可输入中文、补充条件或改口。Enter 发送，Shift+Enter 换行。发送前检查内容，Azure 按用量计费，仅发送文字和结构化仿真上下文。程序从当前进程的 `AZURE_OPENAI_HOST` 读取主机，未指定时查找唯一匹配的 Astra 部署。令牌与主机留在服务进程。遇到登录过期时双击 [sign-in.cmd](../research/sign-in.cmd)，在浏览器里登录后再重试，一次最多用 12 小时（[原因](技术知识库/69-为什么总要重新登录.md)）。离线模式只接受示例句和本地操作。
3. **看依据。** 对比布景与双深度估计，查看夹身和夹把预演、抓法限制、模型建议及反馈。展开对话可见符号原答和用量。预演受阻时先读原因。能找到可行朝向时，会提示往哪边转、转多少，照做后说“重新观察”即可（[依据](../research/reports/20261223-console-turn-advice.md)）。桌上其他东西挡路时，会说该拿走哪几件并标红，其余不用动。离线预演找到可行方案就会结束，未预演不代表失败。
4. **确认执行。** 改变布景会撤回计划。只切换视角不会撤回。输入新草稿时需先重新分析或清空草稿。确认只能点当前计划按钮，服务端还会复查观测。可在确认前选 1、2 或 3 倍速。执行时查看阶段、杯心高度、时间和最终落点偏差。实际帧率受主机性能影响。执行期间无法改口或紧急停止，关闭网页也不是停止指令。
5. **分步持杯。** 说“把杯子拿起来”只提起并保持夹持，仿真停在持杯状态。之后每次给一个方向和一个距离（如“向上移 2 厘米”），或说“放回原位”“放进托盘”。每一步都从冻结的持杯状态单独预演，并要点当前计划按钮确认。含糊的距离会触发追问，已覆盖的复合句会被拦截，未见表达仍可能漏判。持杯时布景和模式锁定，仍可切换观察视角。无托盘也能单独提起。离线模式可点示例按钮填入这几句。[CHG-010](../changes/CHG-20261216-010-mug-staged-hold.json)
6. **可选：持物预测。** “物理预演”右侧的选择框默认为“原预检”。改选“持物预测（可选）”会重置会话，之后夹紧、抬升、移动杯子、放下四个阶段的预检改为：从当前状态，用摩擦 ×0.5/×1.5、杯重 ×0.5/×2 的四个仿真副本各推进一遍，任一副本碰撞就在动作前停止并说明阶段。它能预见原预检看不到的“夹紧时推杯撞盘壁”“搬运中杯子扫到障碍”，也能放行原预检误拦的抬升（例如 285°、托盘在 Y +120 mm）。每次执行约多 2.3 s，偶尔会因偏离参数拒绝可行方案。持杯时锁定。依据见 [047](../research/reports/20261217-mug-held-prediction.md)–[050](../research/reports/20261217-mug-layout-holdout.md)，[CHG-014](../changes/CHG-20261217-014-held-check-console.json)。仅仿真，不是真机安全保证。

操作台夹在每个部位容错范围的中间，并用已知形状贴合深度点来识别杯子和托盘。形状对不上、两台相机不一致，或盘里有别的东西时会拒绝并说明原因（[CHG-016](../changes/CHG-20261224-016-console-tolerant-grasp.json)，[验收](../research/reports/20261224-console-tolerant.md)）。

桌上的其他东西不需要认识，只按高出桌面的部分当障碍预演。能避开就做，避不开才点名（[CHG-017](../changes/CHG-20261225-017-console-clutter.json)，[验收](../research/reports/20261225-console-clutter.md)）。完全被挡住的东西看不到，杯子周围要空出约 2 cm。

范围为已知单只空杯、一个浅托盘和两台固定虚拟相机。画面按实际仿真步渲染，右侧是执行前的深度快照。没有持续跟踪或真机连接。[验收记录](../research/reports/20261216-mug-console.md)

## 单杯对话

### 连续杯把朝向 · 可选托盘仿真

在项目根目录的 PowerShell 中激活装有仿真依赖的虚拟环境，运行以下命令。离线时先输入“把带把手的杯子放到托盘里”，看到可行计划后输入“确认执行”。

```powershell
./scripts/run.ps1 mug --continuous-heading --yaw 30 --tray-xy 0.355 -0.120
```

分别改成 90 和 180 可观察受阻和夹把。`--yaw` 只设定布景，连续模式接受大于等于 0 且小于 360 的角度。两台固定虚拟深度相机提供计划和确认时的观测。默认仍用 0、90、180 三方向模式。按下方 Azure 说明配置后可加 `--astra` 使用自然语言，会产生费用。[038 报告](../research/reports/20261216-mug-heading-session.md)保留了“请把桌上的杯子放进托盘里。”和禁碰杯把的对照。

命令行按串行到达顺序解释“确认执行”，只用于同步交互。若在同一进程的串行事件循环里延后处理确认，展示待确认建议时保存 `shown = session.plan`，收到对应确认时调用 `session.confirm(shown)`。请勿在收到确认时才读取计划。返回 `stale_confirmation` 表示该授权已失效，未消耗新计划。确认仍需复查视觉与既有门禁。此接口不支持跨进程传递或并发派发。

### 双深度找托盘 · 离线限定指令

在项目根目录的 PowerShell 中激活装有仿真依赖的环境。选择一行建立场景，依次输入“把带把手的杯子放到托盘里”和“确认执行”。可输入“取消”或“退出”。

```powershell
./scripts/run.ps1 mug --tray-xy 0.355 0.120
./scripts/run.ps1 mug --tray-xy 0.355 -0.120
./scripts/run.ps1 mug --tray-xy 0.320 -0.120
./scripts/run.ps1 mug --tray-xy 0.540 -0.120
./scripts/run.ps1 mug --missing-tray
```

前 3 行是可达的三个位置，第 4 行可见但转运端点受阻，第 5 行撤盘。XY 单位为米，只决定物理场景，预演与动作目标由相机估计。默认使用限定指令，不加载本地模型。加 `--astra` 使用自然语言。当前命令行每次启动固定一个场景。[021 的移盘与撤盘](../research/reports/20261215-mug-tray.md)通过同一会话的仿真场景接口在确认前切换位置。失效后必须重新观察和确认。

### 主线 · Astra 与双深度仿真

使用有资源访问权限的 Azure CLI 登录和部署名 `gpt-6.2-astra`。在项目根目录的 PowerShell 中激活安装了 `requirements-simulation.txt` 的环境，按实际资源名设置仅当前进程的主机变量。不要把账号、令牌或实际主机写入版本库。

```powershell
$env:AZURE_OPENAI_HOST = '<资源名>.openai.azure.com'
./scripts/run.ps1 mug --astra --yaw 180
./scripts/run.ps1 mug --astra --tray-xy 0.355 0.120 --yaw 0
```

`--astra` 自动启用双深度。`--yaw` 仅设置模拟杯子的朝向，程序依据两台相机估计位置与方向。每次普通输入先对当前模式的目的地预演夹把与夹身，再向 Azure 发送文字、上一轮任务状态、结构化观测和预演结果。模型收不到相机原图。按用量计费，单次最多生成 1536 token，无重试或自动切换。交互会话最多 16 轮，包含本地操作。只输入适合发送的内容。缺少观测、输入“确认执行”“取消”或“退出”无需调用模型。每次最多模拟搬运一单，执行开始后不能再改口。

加 `--tile X 厚度` 在盘内放一块 80 mm 方块，例如 `--tray-xy 0.355 0.120 --tile 0.305 0.004`，程序会换落点避开它，参见[盘中有方块](../research/reports/20261215-mug-tray-placement.md)。托盘模式可以说“麻烦把桌上那只杯子收到托盘里去。”在 0° 时再追加“绝对不能抓杯身”，观察可行抓法如何变化。只有明确输入“确认执行”才会开始搬运。参见[两种抓法与拒绝结果](../research/reports/20261215-mug-tray-astra.md)。

甲乙区模式依次输入“帮我把杯子挪一下，不能碰杯身。”、“先放到窗边的甲区吧。”、“我改主意了，换成靠门的乙区。”。核对最终抓法和目标后输入“确认执行”。可加 `--gif 新文件名.gif` 保存实际执行回放。此交互命令会产生新的计费请求，复查已完成的实验请直接看报告。

### 备用 · 离线展示

甲乙区任务不启用 `--astra` 时沿用本地模型。加 `--vision` 使用双深度，省略时用配置姿态。历史[联合实验](../research/reports/20261215-mug-camera.md)使用保存的模型输出。以下命令仅供有明确本地需求时使用。

在项目根目录执行。仿真环境安装 `requirements-simulation.txt`。本地模型使用 CUDA 和 BF16，已测 RTX 4080、Python 3.12.13、PyTorch 2.11.0+cu128、Transformers 4.57.3。模型进程与仿真进程可用不同解释器。权重不随 Git 分发，使用 [Qwen3-4B-Instruct-2507 的固定版本](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)，默认放在 `.venv/models/Qwen3-4B-Instruct-2507`，也可用 `--weights` 指定其他独立本地目录。无需云端密钥。

本机已有仿真环境，借用相邻项目的模型解释器。PowerShell 中可直接运行下列命令，换机器时替换两个解释器路径。

```powershell
$sim = './research/.venvs/mrbtp-demo-py312/Scripts/python.exe'
$llm = '../Qwen3-TTS/.venv/Scripts/python.exe'
$env:PYTHONPATH = 'src'
& $sim -X utf8 -m first_robots.cli mug --llm-python $llm --yaw 180 --gif cup-demo.gif
```

已激活独立的仿真虚拟环境时也可用 `./scripts/run.ps1 mug --llm-python $llm`。两个环境装在一起时可以省略 `--llm-python`。仿真运行不需要历史实验文件。GIF 选项可省略，指定时需用新文件名，绿色标记代表最终目标区域。

| 可逐行输入的内容 | 应观察到的行为 |
|---|---|
| 帮我把杯子挪一下。 | 追问甲区还是乙区，未启动 |
| 乙区 | 预演并显示部位、区域 |
| 确认执行 | 独立仿真、释放与台面支撑检查 |

另起一次会话，输入“把杯子放到甲区，只能抓杯把。”，随后输入“改到乙区。”或“取消”。`--yaw` 可选 180、0、90。尝试相同的“把杯子放到甲区。”，分别观察夹把、夹身、双受阻。区域识别只覆盖甲／窗和乙／门。每次最多 16 轮、每条最多 256 字符。请先核对计划再输入完整的“确认执行”。会话一次只执行一单，执行中不接收新输入。退出码 0 为搬运完成，2 为取消、退出或输入结束未执行，1 为运行、验收或导出失败。

## 如何运行与验证

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run.ps1 status
python -m unittest discover -s tests -v
python -m experiment_management validate-index .
```

仿真功能需在安装 `requirements-simulation.txt` 的 Python 环境中运行：

```powershell
$env:PYTHONPATH = 'src'
python -m first_robots.cli reach --config config/sim_reach.json
python -m first_robots.cli pick-place --config config/sim_pick_place.json
python -X utf8 -m first_robots.cli ground --instruction "把圆柱放到B区"
python -X utf8 -m first_robots.cli instruct --instruction "把圆柱放到B区"
python -X utf8 -m first_robots.cli instruct --instruction "把圆柱放到"
```

`reach` 输出实际运动和 IK 结果；数值设置属于虚拟开发基线，真实相机、关节零位与动力学需另行验证。
`pick-place` 执行受阶段门禁约束的圆柱接触搬运，输出接触力、物体位置和终态判定；B 是配置中的
合成区域，不是精确点放置或真机精度承诺。`ground` 无需仿真依赖，只预览离线有限句式到意图的绑定，
ready 返回 0，需要澄清/拒绝返回 2；它不触发机械运动。上述命令均不读取 `research/`。

`instruct` 在独立虚拟场景采集一次双深度快照，调用固定水平抓取技能，输出中文反馈、
原因码、是否调用控制器、是否启动搬运和是否完成。成功退出 0，澄清或拒绝退出 2，
观测、预检或执行失败退出 1。缺目的地会询问放置区域，补充时需要重发完整指令。
`--config` 可指定仿真任务配置，默认来自 `config/sim_depth_observation.json` 的
`task_configuration`。当前只支持单圆柱到 B 区，不能操作真机。

Windows 激活已安装仿真依赖的 venv 后也可运行
`./scripts/run.ps1 instruct --instruction "把圆柱放到B区"`。脚本以 UTF-8 启动 Python，优先使用已激活的
`VIRTUAL_ENV`，否则沿用 `py -3`。请在同一仿真环境中运行
`python -m unittest discover -s tests -v` 并核对跳过数，默认解释器可能缺少仿真依赖。

另有独立公开函数 `first_robots.reachability.analyze_horizontal_side_pose(model, target_world_m,
side_pose_ik, gripper_command_rad)`，供运动前的几何复核：返回支持模型下的精确水平终点可达、
不可达或未确定，以及分支/关节排除理由。模型参数参与计算，不硬编码实验位置；默认搬运现已
通过 `preflight_pick_place_endpoints` 在运动前检查六个位置姿态，阻塞/未确定则不推进物理。
通过预检不保证路径或夹持成功，原执行门禁仍保留。技术验证与限界见 [当前状态](status.md)。

索引校验需要安装 `experiment-management` v0.5。当前研究仍在进行。
`verify-detachable` 用于研究退出前的检查，要求索引已标记 `ready_to_detach`。
本轮仅在无研究数据的临时产品副本中执行测试，保留现有索引状态。
