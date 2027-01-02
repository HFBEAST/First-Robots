# 接续研究 · Codex / Claude / 人工

不需要前一个聊天。先看根目录 AGENTS.md、project.json 和列出的三份文档，再读[共享状态](handoff.json)与[杯子计划](experiments/mug.plan.md)。人类目标是转职可展示的中文指令与机器人任务判断。当前只允许仿真。结论留待人工复核。

## 给下一位 Agent 的开场指令

当前可直接从[操作台说明](../docs/overview.md#单臂操作台)恢复交互演示。网页进程不占用研究写入锁。开始交互前先确认是否有人正在演示，刷新页面会替换会话。工程验收记在 [CHG-009](../changes/CHG-20261216-009-mug-demo.json)。正式前序、报告、当前路线和交付形式由下方命令直接读取共享状态。

> 请在 First-Robots 根目录按 AGENTS.md 读取 project.json 和指定文档，按 research/HANDOFF.md 只读核对工作区和 research/handoff.json。核验通过后从 next 继续，冻结新实验后再执行。保留失败记录，禁止覆盖旧 ID、连接真机或自动采纳结论。同步更新知识库与共享检查点。若发现冲突，先说明冲突和证据。

## 107 后的接手卡（2026-12-23）

仅当 [共享状态](handoff.json) 的最后完成项仍为 107 且 `pending_id` 为空时按此接手。已有更新时以当前检查点为准。先核对现场并自行领取锁。

**当前成果**　[107](reports/20261223-mug-repair-retry.md)：七个新抽的被拒布景，物理搜索做成一个，固定规则“把杯把转到 93°”做成六个。按 PD-20261223-22 换题，**改法搜索到此结束，不再重试，也不放宽转角上限再比**。知识库见[第 53 篇](../docs/技术知识库/53-建议怎样才算可靠.md)。研究规划器未接入操作台，未采纳。

**研究准则**　PD-20261222-20 长期有效，所有者不应再重复提醒。开新实验前先答三问：对转职作品有没有直接帮助，有没有论文或现成工具可复用，投入与收益是否相称。同一问题连续两轮没有新结论就停。

**下一步**

0. **当前方向（PD-20261224-27）**：2 月 8 日前以研究为主，不做简历、讲稿、短片。[相机误差两轮](reports/20261224-camera-error-trust.md)已结束，禁止重跑，不开第三轮。[换杯型一轮](reports/20261224-new-cups.md)也已达标结束，禁止重跑。[干扰物一轮](reports/20261225-clutter.md)也已达标结束，禁止重跑，模块是 `protocols/clutter.py`。结果已按 PD-20261225-29 用到操作台（`MugSession(clutter=True)`，`src/first_robots/mug_things.py`，[验收](reports/20261225-console-clutter.md)），`protocols/console_things_check.py` 的两组也禁止重跑。[学来的动作模型一轮](reports/20261225-act-advice.md)（PD-20261225-30）也已完成，三条标准达到两条，禁止重跑种子 20261900。环境是 `research/.venvs/act-py312`，按 `configs/act-requirements.txt` 重装；模型和示范在 `research/external/act/`，不进 git；模块是 `protocols/act_*.py`。[画面里抹掉干扰物一轮](reports/20261225-act-erase.md)（PD-20261225-31）五条标准全部达到，禁止重跑种子 20262100，模块是 `protocols/act_erase.py`。[公开模型和公开题的外部对照](reports/20261225-libero-clutter.md)（PD-20261225-32）四条标准全部达到，禁止重跑种子 20262300。环境是 `research/.venvs/libero-py312`，按 `configs/libero-requirements.txt` 重装；模型和素材在 `research/external/libero/`，不进 git，素材没写许可，画面不要提交；模块是 `protocols/libero_world.py`（在 Windows 上接入）和 `libero_clutter.py`。跑一次约 65 分钟，仿真进程不要超过 12 个。下一步见 `handoff.json` 的 `next`。杯型模块是 `protocols/cup_types.py`，自动找夹取点是 `protocols/grasp_finder.py`。挪动后的夹取点、更深的合拢和抗噪识别已按 PD-20261224-28 用到操作台（`MugSession(tolerant=True)`，`src/first_robots/mug_pose.py`，[验收](reports/20261224-console-tolerant.md)）。自动寻找夹取点仍只在 `research/protocols`。已知缺口：东西挡住相机看盘底时，操作台只说请排除遮挡，不说是哪一件。
1. “拒绝、提示、照做、完成”已能在操作台现场演示（PD-20261223-23，[验收](reports/20261223-console-turn-advice.md)）。余下是录制短片。不要把 93° 用在操作台，它只对研究规划器有效。
2. SO-101 Bench 的[第 1 级试装](reports/20261223-so101-bench-trial.md)已通过，环境在 `research/external/`，用 `experiments/so101_bench_smoke.py` 复查，不要重复下载。“放不下”题组 [108](reports/20261224-bench-no-room-astra.md) 与 [109](reports/20261224-bench-no-room-loop.md)都已完成，题目结束，禁止重跑，不开第三轮。批量放置用 `experiments/so101_bench_execute.py`，每 9 次约 30 秒。Azure 登录要用 `az login --scope https://cognitiveservices.azure.com/.default`，只登录管理权限不够。[演示短片](reports/20261224-refusal-demo.md)已完成，重制用 `protocols/refusal_demo.py render`，不要重跑 `record`。下一步二选一，见 `handoff.json` 的 `next`。不下载动作模型或 SAM 3。

**接手须知**

- 098 以后的研究规划器会核对 `src/` 哈希。操作台提示和 CHG-016 改了 `src/`，需要重跑这些规划器时，在验证工作树检出 `e739f3e`。
- 操作台仍可手动设成杯子压着托盘边（杯心 y ≤ −9 mm），这种布景不成立，执行会在第 0 秒停止。演示时避开。[诊断](reports/20261224-near-tray-diagnosis.md)。抽布景先用 `protocols/turn_advice_check.py` 的 `gap_mm` 排除重叠。
- 规划器冻结使用 [mug_push_first](protocols/mug_push_first.py) 的 `push` 做法，不再细调。夹持余量专题暂缓。
- **随机崩溃来自本机 6 号性能核，不是软件。** 见[诊断](reports/20261223-cpu-core-fault.md)。启动仿真、测试或操作台前，在同一 PowerShell 执行 `(Get-Process -Id $PID).ProcessorAffinity = 0xFFFCFFF`，子进程会沿用。研究测试一律用 `python -B -X utf8 -m research.protocols.run_tests`（项目解释器，约 12 秒，自动避开坏核），不要自己拼命令。更新 BIOS 或换处理器后，用 [check_cpu_cores.py](experiments/check_cpu_cores.py) 确认再取消。非预期异常仍须重试并记为未知，不能记为“无效”或“不可行”。
- 复用 091–096 的旧入口前在同一终端设置 `$env:PYTHONPATH='src;.'`。

## Claude 与 Codex 互相接替

两边用同一套目录、环境和状态，任何一方都能从另一方停下的地方继续。2026-12-15 所有者确认。

- **主检出**：项目根目录的 master。共享状态只有本文件和 `handoff.json`，每阶段提交并推送，不另写私有状态。
- **研究推送常设授权**　2026-12-20 所有者确认（PD-20261220-17）。本项目后续研究计划、代码、证据、知识和交接按阶段常规推送至 origin/master，跨 Agent 和编号复用，无需逐轮再问。不得混入无关改动。
- **仿真解释器**：主检出的 `research/.venvs/mrbtp-demo-py312`（Python 3.12.11、mujoco 3.12.0、numpy 2.5.2、experiment-management 0.5.1），正式运行用它的绝对路径。为复现而新建的环境只用于复现报告，并写明差异。
- **正式运行检出**：共用 Codex 的验证工作树 `~/.codex/worktrees/single-arm-motion-verification/First-Robots`，分离 HEAD。运行前在其中 `git checkout --detach <冻结提交>`；若留有上一轮的未跟踪产物，先逐字节核对与主检出已提交内容一致再移除，不一致就保留现场并停止。该工作树缺失时，用 `git worktree add --detach` 在同一路径重建。运行后把产物复制回主检出，按 LF 规范化核对输入哈希再提交。
- **存放位置**（2026-12-23 所有者，PD-20261223-25：“这个项目相关的就全放这个项目下就行，如果没有其他复用价值的话，git可以忽略”）：外部代码、模拟器、素材和模型放 `research/external/`，已被 git 忽略。需要的版本、来源和校验值写进报告，方便重新下载。
- **接手必跑**　根目录 `python -B -X utf8 -m research.protocols.check_handoff`。以共享状态 continuity、已答 decision、当前 next 与实际 Git 为准。遇到冲突保留证据。不要套用旧的 default_if_no_answer。新长期要求当轮同步，并将需要每次显示的决定 ID 加入 continuity.decisions。
- **额度**　开始、长步骤前、提交前查本代理可见的短周期和周额度及重置时间（Codex 使用 get_usage_limits）。这是账号用量，不能预测某次中断。不可查时明确未知。余量偏低时优先交接，缩短步骤，不开长跑。不要把账号数据写进仓库。Azure 预算另计。
- **写入锁**　用 `python -B -X utf8 -m research.protocols.work_session status` 跨工作树查询。下文子命令替换 status。确认未占用且核查现场后 `claim --owner Claude --step "当前步骤及恢复点"`（使用实际代理名）。每次有效 10 分钟，写入前或约 5 分钟后用 `renew --ticket 本轮完整票据 --step "剩余步骤"`。票据不入库。每阶段保存证据、未完成项和下一步，提交并推送。暂停或收尾 `release --ticket 本轮完整票据`。
- **中断接管**　有效锁只读。过期不是执行许可。按“接手时”核对两处 Git、进程、未登记产物和原步骤，确认无并发写入才可 `recover --ticket 过期短ID --owner Codex --step "恢复步骤"`，旧记录自动归档。旧式纯文本锁沿用原有效期。长任务跨期时先查进程，禁止重跑。锁是本机协作约定，不能阻止不遵守流程的直接写入。

- **Astra 主机名**：只在运行命令的进程内用《无人值守研究》节的片段发现，不写入任何文件。
- **Astra 常设授权**（2026-12-16 所有者：“一直都可以使用 Astra，记录好费用就行”）：任何时段都可用于仿真研究和操作台验收，不再逐次请示。每次调用都把请求数、token 和估算日元写进结果文件和 `handoff.json` 的 `azure_budget`，操作台和手动调用也要登记。仍只发合成文字与结构化仿真状态，冻结后派发，不重试、不复用旧 ID。按自然月约 20,000 日元参考，接近时先复核再继续。
- **Azure 登录**（2027-01-01 所有者：“如何登录一次之后可以一直用……这个也要记入经验”）：要所有者登录时，只请他双击 `research/sign-in.cmd`，或点页面上的“重新登录 Azure”，**不要再让他敲 `az login`**。`az login` 走 Windows 弹窗，那里一直拿旧凭证，一次只管约 1 小时，有时弹窗根本不出来；脚本改走浏览器，不改电脑设置。取令牌也必须走同一条路：导入 `azure_sign_in` 的程序自动如此，其他脚本先设环境变量 `AZURE_CORE_ENABLE_BROKER_ON_WINDOWS=false`，否则登录好了仍会被拒绝。账号所在公司规定一次登录最多 12 小时（AADSTS70043，43200 秒），从本人登录那一刻算，程序自动续期不能延长，也不要想办法绕过。要用大模型的长任务，先运行 `python -B -X utf8 -m research.protocols.azure_sign_in` 看还有没有效；无人值守的任务不要安排到登录满 12 小时以后。原因见[笔记 69](../docs/技术知识库/69-为什么总要重新登录.md)。
- **第二次请所有者动手，先查为什么会重复**：同一件事要所有者做第二次时，先弄清它为什么会再来，再开口。登录这件事 2026-12-16 就看到了同一个错误码，却每次只说“请重新登录”，两周后所有者自己来问。
- **说“没用”“不值得”“因为……”之前，先试**（2027-01-01 所有者追问“没变是什么，为什么没变”）：所有者要过的事（PD-20261231-41“没有水的时候可以放宽”），只按“能不能多做成几个”估了一下就放下，还写了一个没试过的原因。以后先把那一样真的改掉跑一遍，再下结论；除了做没做成，还要看动作合不合情况。所有者提过的要求，没做成也要写明还欠着。
- **写“做不到”“够不着”，必须写两头**（2027-01-02 所有者追问“很多步是多少……难道我的分析有误”）：试到多少还行，多少才失败；没有见过失败，就写“还没试到头”。左右两边都要试。那天五条“界限”全是试到那里就停了，不是手臂的极限（[笔记 74](../docs/技术知识库/74-说做不到之前-先试到真的失败.md)）。上一条规则当时已经有了，却只靠自觉，所以现在由 `stage_questions.py` 在提交前检查。程序比人多用一倍步数时，先怀疑程序会的动作太少。
- **程序里每加一个“拒绝”的条件，先把它放开试一次**（2027-01-02，同一天又漏了四条，[笔记 75](../docs/技术知识库/75-桌上还有别的东西-先绕开再推开.md)）：上一条只在提交前检查报告里的话，写在程序常数里的限制看不见。做法：一个动作经常被拒绝时，单独拿出来，各个方向各试一次，把拒绝的原因数出来；排第一的如果是自己写的规则，不是碰撞、不是倒下，就先放开它。写“靠什么做成的”之前，也先拿数据数一遍。
- **设计办法之前，先把“原因”换掉试一次**（2027-01-02，[笔记 76](../docs/技术知识库/76-动一点点停下看一眼-先问为什么歪.md)）：几次坏结局里看到的原因，只说明那几次。把出问题的情况多拿一些出来，让这个原因不存在（比如让相机看得完全准），毛病还在，就是另有原因。试一次只要半分钟，先做它，再写办法、定条件。改完以后，再拿最早出问题的那几次核对，它们的原因可能和多数不一样。
- **写原因之前，从动作开头找第一处和计划不一样的地方**（2027-01-02，[笔记 77](../docs/技术知识库/77-出了毛病-从头找第一处不一样.md)）：重放时把每一步“应该在哪里”和“实际在哪里”并排打印，原因一定早于坏掉的那一刻。只重放过坏掉的那一刻，算看到了现象，不算查过原因；没有让它消失过，就写“原因未验证”，只有 1 次也一样。同时问一句：有什么接触没有量？“本来就要碰”的地方也要量。新加一条保护，就专门摆出会让它误判的情况去试，每一种抓法都要有。
- **长跑之前，用练习的种子把同一个程序从头到尾先跑一小遍；开始后五分钟内，确认它真的在动**（2027-01-02，一次空等 28 分钟，一次开跑两分钟就因为最后改的一行出错）：最后一次改动以后必须重新小跑，每一种杯子、每一种动作都要有；随机重试要有次数上限；后半段要用的布景在开跑前全部做好；每做完 20 次报一次进度；分成几部分时，每一部分开始后都看一眼。
- **同一件事只问所有者一次**（2026-12-16 所有者）：所有者在对话里做出的决定，由听到的一方当场写进 `autonomy.pending_decisions`（原话、时间、覆盖范围）或本节，提交推送。另一方接手时以记录为准，不再就同一事项向所有者提问或请求确认。只有记录未覆盖的新情况才提出新问题，并说明与已有决定的差别，例如换部署、接真机或改阈值。提问前先查 `pending_decisions` 和本节。

## 历史记录（已过期，勿执行）· 无人值守研究 · 2026-12-15 22:00 至 2026-12-16 09:00（日本时间）

项目所有者 2026-12-15 授权：在此时段内按[路线图](../docs/roadmap.md) W02 主线自主推进，不等人工审核。授权到 2026-12-16 09:00 自动失效，之后恢复正常人工确认。定时任务每小时启动一个新会话，按本节执行。

**核心原则。** 一切以第一目标为准：交付能在日本机器人软件、具身智能应用岗位面试中独立演示、讲清、复现的作品（中文指令与机器人任务判断）。犹豫时停下来重新评估：这一步是否让作品更可演示、更可解释、更可复现？证据是否足够？有没有更小、更直接的做法？可以据此调整下列顺序、缩小范围或跳过某项，但要在 `autonomy.log` 写明理由。不为补功能放宽门禁，不把单次结果说成普遍能力。

原夜间调度已结束。锁与接管流程见上方现行规则。

**按顺序做，每项先写计划再执行。** 已完成的项在 `handoff.json` 的 `autonomy.log` 里有记录，跳过即可。
1. 干净环境复现：在系统临时目录 `git clone` origin，优先在 WSL 发行版 ROS2-Embody 里建项目内虚拟环境，按 `requirements-simulation.txt` 固定版本安装（不用 sudo，不改系统包）；不可用时改用 Windows 新检出加现有解释器，并写明这一限制。按 [overview](../docs/overview.md) 原文命令跑测试和离线托盘三条路径：完成、缺盘或不可达、确认前取消。只记录与文档不符之处，修文档或代码前先说明原因。
2. 只读盘点深度相机：用 `Get-PnpDevice` 等只读命令列出 Orbbec 设备台数和状态，不打开数据流、不启动设备。写入路线图 W05 分支判断的依据。
3. 三段演示素材：在仿真中离线生成“同杯换指令”“同指令换姿态”“应停而停”三段 GIF 或 MP4，复用已冻结的模型原答或限定指令，不发新的付费请求。
4. W02 语言测试（所有者 2026-12-15 已授权本夜使用 Astra）：冻结新 ID，设计未见转述、否定与冲突的合成中文句子，按预登记场景派发，整晚合计不超过 100 次请求，不重试。主机名不写入任何文件或日志，只在运行命令的同一个 PowerShell 进程里自动发现：

   ```powershell
   $env:AZURE_OPENAI_HOST = (az cognitiveservices account list --query "[?kind=='OpenAI']" -o json | ConvertFrom-Json | Where-Object { (az cognitiveservices account deployment list -n $_.name -g $_.resourceGroup --query "[?name=='gpt-6.2-astra' && sku.name=='GlobalStandard'] | length(@)" -o tsv) -eq '1' } | Select-Object -First 1 | ForEach-Object { ([uri]$_.properties.endpoint).Host })
   if (-not $env:AZURE_OPENAI_HOST) { throw 'Astra deployment not found' }
   ```

   之后在同一命令里运行实验。`az account show` 失败或找不到部署就跳过并记录，不改用 Qwen。每次派发前确认部署版本仍为 2026-11-17，用量写入结果和 `azure_budget`。
5. 一页日语讲稿草稿：放在 `docs/`，只引用已验证的证据。

**第二轮队列（2026-12-15 22:25 所有者要求继续到 9:00，只用 Claude，研究成果优先于消耗）。** 第一轮五项已完成。按顺序做，依赖前项的只在前项通过后开始：

- R1 连续朝向感知：双深度估计任意杯把方向（例如每 15° 一个，共 24 个），只观测不运动。新估计器作为可选项加入，旧的三方向投票保持默认。报告逐角误差和失效角度，不采纳阈值。
- R2 任意朝向的抓取可行性图：R1 通过后，用估计的朝向预演夹把和夹身到托盘，画出“朝向—可行抓法”图，挑少数角度完整执行并核验。这是演示里“转动杯子”的依据。
- R3 更难的说法（Astra）：把 027 的句子按冻结的同音字和口语填充规则机械改写，模拟语音识别噪声，减少设计者偏差。预登记“允许追问，不允许不安全就绪”，单列模型错误与程序拦截。与 027 合计不超过 100 次请求。
- R4 甲乙区朝向补偿：离线验证补偿用于甲乙区的效果，旧公式逐数组对照。只报告，默认是否改变留给所有者。
- R5 作品页：更新 README 与 docs/status.md 的演示入口，只写已验证结论并标明边界。
- 自我审核：每份正式报告和作品页提交前，用一个全新上下文的只读子代理逐项核对数字与 JSON、找夸大结论，结果写入 autonomy.log。研究质量优先，需要时用 high effort。
- 08:00 后按第 8 条写夜间总结。
- **进度（2026-12-15 22:50 Claude）**：R1 的 028 因预登记门禁与旧代码不符而停止（PD-04），R2 依赖 R1 未开始；R3（029）、R4（030）、R5（README 演示入口）已完成并经独立复核。队列已无可做项，其余需所有者决定（PD-03 至 PD-06）。之后的定时会话在 08:00 前不开新实验，08:00 后只写夜间总结。

**第三轮队列（2026-12-15 23:00 主导会话改判）。** 第二轮把“改正门禁后用新 ID 重测”列为待决定（PD-04），并写下“08:00 前不开新实验”，导致后续会话空转。重新评估后认定：改正写错的预登记门禁、换新 ID 重测，属于协议缺陷修正，HANDOFF 本就要求“分配新 ID，先做最小复核”，不是阈值或默认行为采纳，在授权范围内。PD-05、PD-06 涉及放宽兜底或改默认，仍由所有者决定。队列做完前不得停在“等待决定”，确实无可做时按核心原则自行补充下一项并写明理由。

- R1b 连续朝向重测：新 ID，门禁改为重构后的 `estimate_mug` 与 `c7890df` 原文逐字段相同；正例数更正为 63；offgrid_a_4 标为已见，另换一个未见角度。其余判据原样沿用。
- R2 任意朝向抓取可行性图：R1b 通过后开始，依原定内容。
- R7 讲稿同步：把 029、030 和 R2 的已验证结论补进日语讲稿与演示索引，交子代理复核。
- R9 030 的 shift 组杯子多转约 3.3° 的原因：只读已有轨迹做诊断，不新跑。
- R8 漏字与否定词丢失（Astra）：例如“别碰把手”被转写成“碰把手”。预登记“不允许出现与原意相反的就绪”，单列模型错误与程序拦截；请求数不超过当晚剩余额度。
- R6 现场演示：用 Astra 现场录一段“同杯换指令”，替代第一段的离线回放；只在剩余额度足够时做。

**夜间也不做的事。** 不连接或驱动真机、不开相机数据流；不重跑或覆盖已完成 ID；不删除证据或他人文件（`.idea/`、`templates/test pro.py` 保持原状）；不强推、不改历史；不采纳阈值、默认行为或能力版本，需要决定的写进 `autonomy.pending_decisions`；不发消息、不购买、不改系统或账户设置；首个技术门禁失败就停止该分支，保留失败记录后转下一项。

**收尾。** 每个阶段有能学的东西（方法、弯路、反例、面试说法），同一次提交里写进[技术知识库](../docs/技术知识库/README.md)并加索引（PD-20261231-35）。**`autonomy.log` 的每条新记录都要答收尾六问**：`worth`、`bar`、`cause`、`learning`、`limit`（说做不到或要人配合时，写试过哪些别的办法，以及拒绝用的条件和合格线一不一致，PD-20261231-39；2027-01-02 起还要写两头：试到多少还行，多少才失败，没有试出失败就写“还没试到头”）、`manner`（动了手，就写过程里人会嫌弃什么、量了哪些，PD-20261231-41），写法由 `check_handoff` 显示，不答就不通过（PD-20261231-37，[原因](reports/20261231-why-slips.md)）。往旧报告里加内容也算一个阶段。被指出的错误如果是忘了、误判或没照规则做，要写明为什么和怎样避免，不能只改掉。每个阶段：跑 `py -3 -m unittest discover -s tests`（或项目解释器）、`check_handoff`、`validate-index`；更新 `handoff.json`（含 `autonomy.log` 一行：时间、做了什么、证据路径、未完成项）和相关文档；扫描新增内容中的密钥、主机名、邮箱和个人信息；提交并推送到 origin/master。结束时按现行规则释放本轮锁。

## 接手时

2026-12-16 补充。夜间总结中的 033 续跑建议已由 [035 计划](experiments/EXP-20261216-035-mug-tray-dropout.md) 取代。033 保留未执行，禁止派发。新配置的 predecessor 必须指向 active_runs 末项，语料和场景来源另列。当前任务以 handoff.json 为准。

1. 在项目根目录用 PowerShell 执行下列只读检查。对照 Git 历史、实际工作区与 JSON，确认没有另一个正在写同一轮的进程。IDE 和个人试验文件保留原状。若发现未提交的正式结果，先查它的 manifest 和原始报告，不重复派发。
2. 以记录与内容哈希为证据。若检查点落后，以最近已验证的结果重建。检查点领先则先找缺少的文件。新计划用了旧 run_id，或者前次中断留下同名产物，都不得覆盖。保留中断现场，查明原因，分配新 ID，先做最小复核。
3. 新 Agent 先用自己的话写下续接的单一问题、可用证据、未验证项及本轮停止条件。每阶段完成或中断后更新同一个 JSON，写 UTC 时间、阶段、证据路径、置信范围、未查项、下一步，补知识笔记，保存本地检查点。禁止各写一份独立状态。不要上传模型、私人路径或密钥。

```powershell
git status --short --branch
git log -4 --oneline
git worktree list
Get-Content research/handoff.json -Raw -Encoding utf8 | ConvertFrom-Json
& ./research/.venvs/mrbtp-demo-py312/Scripts/python.exe -X utf8 -m research.protocols.check_handoff
Get-ChildItem research/runs, research/reports, research/artifacts -Filter '*mug*'
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object CommandLine -Match 'run_mug' | Select-Object ProcessId
```

## 环境与验证

检查点命令需要 Git 检出及 Python 3.10+ 标准库，未安装本机虚拟环境时可改用 `python -X utf8 -m research.protocols.check_handoff`。
未通过的正式运行登记在 `failed_runs`，只核对 ID、`passed=false` 与产物哈希，不进入前序链。它核对顺序、已登记产物哈希、结果引用和潜在重跑冲突，显示本机写入锁，不检查后台进程、模型权重和所有源码。检查失败时先复查，严禁覆盖已存在的结果。

使用根目录原有 `research/.venvs/mrbtp-demo-py312/Scripts/python.exe`（Python 3.12.11、mujoco 3.12.0、numpy 2.5.2、experiment-management 0.5.1）。如果是另一台机器，按相同包和版本配置。校验可在含个人文件的原目录做，正式运行需干净且可追溯的检出。Windows 源文件换行可能影响哈希。不要清空工作区。

```powershell
$sim = (Resolve-Path ./research/.venvs/mrbtp-demo-py312/Scripts/python.exe).Path
& $sim -m experiment_management validate-index .
if ($LASTEXITCODE) { throw "Invalid experiment index" }
& $sim -m unittest discover -s tests
if ($LASTEXITCODE) { throw "Project tests failed" }
& $sim -B -X utf8 -m research.protocols.check_handoff --validate-checkout
if ($LASTEXITCODE) { throw "Invalid handoff, run or result pair" }
```

原校验器按运行时绝对路径查找文件，026 的临时目录已不存在。上面的命令先按当前检出核对哈希，再在 research 临时目录中仅替换清单副本的仓库路径，调用同一校验器并检查结果引用。保留原件和失败记录，临时副本自动清除。任一文件缺失或哈希变化均停止。云端无固定种子及确定性仿真的空种子警告仍须对照计划阅读。

推理可复用同级目录 `../Qwen3-TTS/.venv/Scripts/python.exe` 的 PyTorch 2.11.0+cu128、Transformers 4.57.3 与 CUDA。只借用解释器。
模型为 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)，固定修订 cdbee75f17c01a7cc42f958dc650907174af0554，
放在 `research/sources/Qwen3-4B-Instruct-2507`，未纳入 Git。没有 GPU 或权重时可先只读审核已有记录，禁止用人工或规则回答冒充模型输出。

## 执行入口

`pending_id` 为空表示没有已冻结待运行的任务。此时先读 `next`、`unverified` 与 `report`，针对下一项建立新的研究计划。
单独验证过的物理记录可以作为输入，不能用旧评分答案代替实时门禁。不可重复调用已完成的 ID。
在其他电脑上需携带当前提交与 research 下所有已跟踪文件。忽略目录内的环境与模型须单独配置。仅本地提交不会自动同步到其他电脑。

只有检查点列出待执行 ID 且现场没有同名运行或残留、前提通过时才使用。先在原项目设置绝对路径，再切换到已确认干净的验证检出。复核历史时只运行上面的校验命令。所有传入的文件必须与冻结提交一致。

```powershell
$sim = (Resolve-Path ./research/.venvs/mrbtp-demo-py312/Scripts/python.exe).Path
$state = Get-Content research/handoff.json -Raw -Encoding utf8 | ConvertFrom-Json
$id = $state.pending_id
if (!$id -or (Test-Path "research/runs/$id.json")) { throw "No unused pending ID" }
$stage = (Get-Content "research/configs/$id.json" -Raw -Encoding utf8 | ConvertFrom-Json).stage
if ($stage -notin 'contact','azure','scenarios','revision','motion_revision','vision','joint','astra_session','tray_vision','tray','tray_dialogue','tray_astra','tray_space','tray_placement','landing_compensation','tray_language','heading','heading_recheck','heading_grasp_map','tray_noise','heading_session','change_feedback','mug_recovery','mug_context','tray_dropout','turn_demo','zone_compensation','staged_astra','staged_prompt_fix','compound_guard','grasp_search','lift_diagnosis','held_prediction','gated_regrid','layout_holdout','descent_roll','entry_continuation','staged_commit','staged_backout','staged_reobserve') {
  $llm = (Resolve-Path ../Qwen3-TTS/.venv/Scripts/python.exe -ErrorAction Stop).Path
  $weightRoot = if ($stage -in 'session','unseen') { '.venv/models' } else { 'research/sources' }
  $weights = (Resolve-Path "$weightRoot/Qwen3-4B-Instruct-2507" -ErrorAction Stop).Path
}
# 到此已记录环境路径。现在切换到同一冻结提交的干净检出，然后运行余下命令。
& $sim -X utf8 -m research.protocols.check_handoff
if ($LASTEXITCODE -or (Get-Content research/handoff.json -Raw -Encoding utf8 | ConvertFrom-Json).pending_id -ne $id) { throw "Checkpoint mismatch" }
if (git status --porcelain) { throw "Use a clean verification checkout" }
$cfg = "research/configs/$id.json"
$stage = (Get-Content $cfg -Raw -Encoding utf8 | ConvertFrom-Json).stage
if ($stage -eq 'contact') {
  & $sim research/experiments/run_mug.py --config $cfg
} elseif ($stage -in 'language','replay') {
  & $sim research/experiments/run_mug_decision.py --config $cfg --llm-python $llm --weights $weights
} elseif ($stage -in 'intent','new_requests') {
  & $sim research/experiments/run_mug_intent.py --config $cfg --llm-python $llm --weights $weights
} elseif ($stage -in 'clarify','reference','dialogue') {
  & $sim research/experiments/run_mug_clarify.py --config $cfg --llm-python $llm --weights $weights
} elseif ($stage -eq 'zone') {
  & $sim research/experiments/run_mug_zone.py --config $cfg --llm-python $llm --weights $weights
} elseif ($stage -eq 'revision') {
  & $sim research/experiments/run_mug_revision.py --config $cfg
} elseif ($stage -eq 'motion_revision') {
  & $sim research/experiments/run_mug_motion_revision.py --config $cfg
} elseif ($stage -eq 'session') {
  & $sim -X utf8 -B research/experiments/run_mug_session.py --config $cfg --llm-python $llm --weights $weights
} elseif ($stage -eq 'unseen') {
  & $sim -X utf8 -B research/experiments/run_mug_unseen.py --config $cfg --llm-python $llm --weights $weights
} elseif ($stage -eq 'vision') {
  & $sim -X utf8 -B research/experiments/run_mug_vision.py --config $cfg
} elseif ($stage -eq 'joint') {
  & $sim -X utf8 -B research/experiments/run_mug_joint.py --config $cfg
} elseif ($stage -in 'tray_vision','tray','tray_dialogue','tray_space') {
  & $sim -X utf8 -B "research/experiments/run_mug_$stage.py" --config $cfg
} elseif ($stage -eq 'landing_compensation') {
  & $sim -X utf8 -B research/experiments/run_mug_landing_compensation.py --config $cfg
} elseif ($stage -eq 'heading') {
  & $sim -X utf8 -B research/experiments/run_mug_heading.py --config $cfg
} elseif ($stage -eq 'heading_grasp_map') {
  & $sim -X utf8 -B research/experiments/run_mug_heading_grasp_map.py --config $cfg
} elseif ($stage -eq 'heading_recheck') {
  & $sim -X utf8 -B research/experiments/run_mug_heading_recheck.py --config $cfg
} elseif ($stage -eq 'zone_compensation') {
  & $sim -X utf8 -B research/experiments/run_mug_zone_compensation.py --config $cfg
} elseif ($stage -eq 'tray_noise') {
  & $sim -X utf8 -B research/experiments/run_mug_tray_noise.py --config $cfg --allow-azure  # 同一进程先发现主机名
} elseif ($stage -eq 'turn_demo') {
  & $sim -X utf8 -B research/experiments/run_mug_turn_demo.py --config $cfg
} elseif ($stage -eq 'heading_session') {
  & $sim -X utf8 -B research/experiments/run_mug_heading_session.py --config $cfg --allow-azure  # 先核验部署与版本
} elseif ($stage -eq 'change_feedback') {
  & $sim -X utf8 -B research/experiments/run_mug_change_feedback.py --config $cfg
} elseif ($stage -eq 'mug_recovery') {
  & $sim -X utf8 -B research/experiments/run_mug_recovery.py --config $cfg
} elseif ($stage -eq 'mug_context') {
  & $sim -X utf8 -B research/experiments/run_mug_context.py --config $cfg --allow-azure  # 先核验部署与版本
} elseif ($stage -eq 'staged_astra') {
  & $sim -X utf8 -B research/experiments/run_mug_staged_astra.py --config $cfg --allow-azure  # 同一进程先发现主机名，常设授权
} elseif ($stage -eq 'staged_prompt_fix') {
  & $sim -X utf8 -B research/experiments/run_mug_staged_prompt_fix.py --config $cfg --allow-azure  # 同一进程先发现主机名，常设授权
} elseif ($stage -eq 'lift_diagnosis') {
  & $sim -X utf8 -B research/experiments/run_mug_lift_diagnosis.py --config $cfg
} elseif ($stage -eq 'held_prediction') {
  & $sim -X utf8 -B research/experiments/run_mug_held_prediction.py --config $cfg  # 离线，无模型
} elseif ($stage -eq 'gated_regrid') {
  & $sim -X utf8 -B research/experiments/run_mug_gated_regrid.py --config $cfg  # 离线，无模型
} elseif ($stage -eq 'descent_roll') {
  & $sim -X utf8 -B research/experiments/run_mug_descent.py --config $cfg
} elseif ($stage -eq 'staged_reobserve') {
  & $sim -X utf8 -B research/experiments/run_mug_staged_reobserve.py --config $cfg  # 离线，无模型
} elseif ($stage -eq 'staged_backout') {
  & $sim -X utf8 -B research/experiments/run_mug_staged_backout.py --config $cfg  # 离线，无模型
} elseif ($stage -eq 'staged_commit') {
  & $sim -X utf8 -B research/experiments/run_mug_staged_commit.py --config $cfg  # 离线，无模型
} elseif ($stage -eq 'entry_continuation') {
  & $sim -X utf8 -B research/experiments/run_mug_entry_continuation.py --config $cfg  # 离线，无模型
} elseif ($stage -eq 'layout_holdout') {
  & $sim -X utf8 -B research/experiments/run_mug_layout_holdout.py --config $cfg  # 离线，无模型，约 30 分钟
} elseif ($stage -eq 'grasp_search') {
  & $sim -X utf8 -B research/experiments/run_mug_grasp_search.py --config $cfg
} elseif ($stage -eq 'compound_guard') {
  & $sim -X utf8 -B research/experiments/run_mug_compound_guard.py --config $cfg  # 离线回放，不调用模型
} elseif ($stage -eq 'tray_dropout') {
  & $sim -X utf8 -B research/experiments/run_mug_tray_dropout.py --config $cfg --allow-azure  # 同一进程先发现主机名
} elseif ($stage -eq 'tray_language') {
  & $sim -X utf8 -B research/experiments/run_mug_tray_language.py --config $cfg --allow-azure  # 先按《无人值守研究》第 4 项在同一进程发现主机名
} elseif ($stage -in 'azure','scenarios','astra_session','tray_astra','tray_placement') {
  throw "See Azure authorization and budget below before a new paid run"
} else { throw "Read the new protocol first" }
```

权重文件清单与 SHA-256 见 [002 配置](configs/EXP-20261215-002-mug-language.json)。模型进程只接收消息和加载参数。
实际 CUDA 推理要使用同一 GPU 环境。原始响应在 result.json，物理轨迹在 artifacts，命令和依赖在 runs。
澄清实验技术通过只表示记录有效。006、007 的 `golden_passed=false` 是保留的模型错误，008 才通过原题，009 已复现。
在冻结提交复查历史输入，注意用运行时工作树的换行格式。007 的[准备记录](experiments/EXP-20261215-007-mug-reference.md)列出差异。
009 的原句和分支均已看过，下一轮只可作开发诊断，不能再作未知测试集。

### 015 单杯集成

[015](reports/20261215-mug-session.md) 已完成，公开入口为 [mug](../docs/overview.md#单杯对话)。仅用本地模型，禁止重跑已完成 ID。换机要单独配置权重和解释器。单杯仿真无需读取研究成果。复核时对照模型原答、最终任务版本和物理轨迹。GIF 仅供观察。主线和暂缓项分别见[计划](../docs/roadmap.md)与[恢复条件](../docs/backlog.md)。

### 013–014 离线结果

两轮已完成，先看[回放报告](reports/20261215-mug-revision.md)与[技术笔记](../docs/技术知识库/18-任务版本与运动中改口.md)。两次拒绝拼接和持杯取消时的最后一帧是后续对照。不要从图像重设位置来代替重演到该步。下一轮需保留原模拟状态，并验证旧计划没有恢复。

复查可直接播放报告中的 MP4。仅需重新生成展示文件时，在独立检出用上述仿真环境、Pillow、微软雅黑字体和 FFmpeg，设置 `$env:PYTHONPATH='src;.'` 后运行 `& $sim -X utf8 -B -m research.protocols.mug_revision_figure`。会覆盖派生的 PNG、MP4，不重跑实验、不调用模型。

### 020–021 托盘

[020–021](reports/20261215-mug-tray.md) 已完成，禁止重跑旧 ID。看 [23](../docs/技术知识库/23-托盘视觉定位与落盘验收.md) 和 [021 逐轮证据](reports/EXP-20261215-021-mug-tray.result.json)。021 只验证限定语法，后续对话见 022–023。托盘移位发生在确认之前，不可延伸到运动中。单独重制派生图和视频可在独立检出设置 `$env:PYTHONPATH='src;.'` 后运行 `& $sim -X utf8 -B -m research.protocols.mug_tray_figure`，依赖微软雅黑和 FFmpeg。只覆盖派生图和视频。

### 022–023 托盘语言与动作

[022–023](reports/20261215-mug-tray-astra.md) 已完成。核对[技术笔记 24](../docs/技术知识库/24-托盘对话与模型建议复核.md)与同一份交接 JSON。022 注入答复，023 使用现场 Astra。不要重复派发。重制对照画面使用 `& $sim -X utf8 -B -m research.protocols.mug_tray_astra_figure`，环境同上。仅在新的冻结配置和未使用的 ID 下，核对账号、租户、部署及预算后才可运行 `run_mug_tray_astra.py --config $cfg --allow-azure`。派发记录见 progress.jsonl。

### 024–025 盘中已有物品

[024–025](reports/20261215-mug-tray-placement.md) 已完成，禁止重跑旧 ID。025 在干净检出运行，文本输入哈希按该检出的 CRLF 登记，主检出 LF 内容一致。对照[技术笔记 25](../docs/技术知识库/25-托盘空位与全程避碰.md)的偏差小节。夹杯把实际落点偏 24–37 mm 自 021 起就有，左侧方块间隙仅 2.69 mm。[只读诊断](reports/20261215-mug-handle-landing-offset.md)已定位主因：放置点只平移抓取偏移，没随底座转角旋转。可用 `& $sim -X utf8 -m research.protocols.landing_offset_diagnosis` 复算。补偿方式和最小间隙需人工确认后才冻结新 ID。

### 026 朝向补偿

[026](reports/20261215-mug-landing-compensation.md) 已完成，禁止重跑。离线、无模型，在干净工作树运行，输入按 CRLF 登记。2026-12-15 所有者采纳为托盘任务默认（[变更记录](../changes/CHG-20261215-006-tray-landing-compensation.json)），甲乙区仍用固定偏移。021–025 的历史复查需在各自冻结提交进行，当前默认已不同。托盘线到此冻结，下一步回到 W02 主线，见[路线图](../docs/roadmap.md)。

### Azure 授权与预算

2026-12-16 起为常设授权，见《Claude 与 Codex 互相接替》节，下列按 ID 的单次授权仅供追溯。2026-12-15 更新。当前项目 Astra 仿真研究按自然月约 20,000 日元估算。常规合成任务不设统一六次上限，按预登记的场景和轮次派发，禁止重试或重复同一 ID。保留每次用量，记录费用估算范围。临近预算时先复核。只发送合成文字与结构化仿真状态，无原图、私人信息和真机。历史单轮限制仅供追溯。

019 已完成，当时的 6 次尝试均已返回。[结果与证据](reports/20261215-mug-astra-session.md)只读复查。Astra 是当前主线，不再常规重跑 Qwen。下文仅供追溯。

019 为单独的一轮 Astra 单杯仿真，最多 6 次，无重试。使用前检查当前账号、租户、部署版本和是否有同 ID 的进度。仅在尚未派发且授权有效时运行 `& $sim -X utf8 -B research/experiments/run_mug_astra_session.py --config $cfg --allow-six-requests`。出现 attempt 就计一次。已有进度或结果时只复查，不再运行。不自动改用 Qwen。

012 已全部完成，26 次请求均有回复。复核请查看 [012 报告](reports/20261215-mug-scenarios.md)，禁止重复派发。以下为历史运行方法。

012 使用本轮新的 Astra 授权，含控制最多 26 次。未启动且有有效授权时使用 `& $sim -X utf8 research/experiments/run_mug_azure.py --config $cfg --allow-scenario-requests`。若存在 `research/artifacts/<ID>/progress.jsonl`，先逐项核对 attempt 和 response，缺少回复的尝试也计入预算。保留现场，不复跑同一 ID。复核已完成研究只用上方只读命令。

011 单次授权仅覆盖六次合成对话推理。后续接手先读 `attempts`、`skipped` 与运行状态，禁止自动重复。授权不延伸至不同部署或新任务。
开始前核对当前 Azure CLI 账号、租户、目标部署和模型版本。仅在当前进程设置 `AZURE_OPENAI_HOST` 为用户指定的 Azure OpenAI 主机名，不含协议与路径。不得把主机、租户、账号、认证头写入记录。未执行且满足上述检查的已授权新任务才可用 `& $sim -X utf8 research/experiments/run_mug_azure.py --config $cfg --allow-six-requests`。
