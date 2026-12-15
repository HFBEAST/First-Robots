# 接续研究 · Codex / Claude / 人工

不需要前一个聊天。先看根目录 AGENTS.md、project.json 和列出的三份文档，再读[共享状态](handoff.json)与[杯子计划](experiments/mug.plan.md)。人类目标是转职可展示的中文指令与机器人任务判断。当前只允许仿真。结论留待人工复核。

## 给下一位 Agent 的开场指令

> 请在 First-Robots 根目录按 AGENTS.md 读取 project.json 和指定文档，按 research/HANDOFF.md 只读核对工作区和 research/handoff.json。核验通过后从 next 继续，冻结新实验后再执行。保留失败记录，禁止覆盖旧 ID、连接真机或自动采纳结论。同步更新知识库与共享检查点。若发现冲突，先说明冲突和证据。

## 接手时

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

检查点命令只需 Python 3.10+ 标准库，未安装本机虚拟环境时可改用 `python -X utf8 -m research.protocols.check_handoff`。
它核对顺序、已登记产物哈希、结果引用和潜在重跑冲突，不检查模型权重、进程锁和所有源码。检查失败时先复查，严禁覆盖已存在的结果。

使用根目录原有 `research/.venvs/mrbtp-demo-py312/Scripts/python.exe`（Python 3.12.11、mujoco 3.12.0、numpy 2.5.2、experiment-management 0.5.1）。如果是另一台机器，按相同包和版本配置。校验可在含个人文件的原目录做，正式运行需干净且可追溯的检出。Windows 源文件换行可能影响哈希。不要清空工作区。

```powershell
$sim = (Resolve-Path ./research/.venvs/mrbtp-demo-py312/Scripts/python.exe).Path
& $sim -m experiment_management validate-index .
if ($LASTEXITCODE) { throw "Invalid experiment index" }
& $sim -m unittest discover -s tests
if ($LASTEXITCODE) { throw "Project tests failed" }
$state = Get-Content research/handoff.json -Raw -Encoding utf8 | ConvertFrom-Json
foreach ($id in @($state.known_baseline) + @($state.active_runs)) {
  & $sim -m experiment_management validate "research/runs/$id.json"
  if ($LASTEXITCODE) { throw "Invalid run $id" }
  & $sim -m experiment_management validate-pair . "research/experiments/$id.execution.record.json"
  if ($LASTEXITCODE) { throw "Invalid pair $id" }
}
```

推理可复用同级目录 `../Qwen3-TTS/.venv/Scripts/python.exe` 的 PyTorch 2.11.0+cu128、Transformers 4.57.3 与 CUDA。只借用解释器。
模型为 [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)，固定修订 cdbee75f17c01a7cc42f958dc650907174af0554，
放在 `research/sources/Qwen3-4B-Instruct-2507`，未纳入 Git。没有 GPU 或权重时可先只读审核已有记录，禁止用人工或规则回答冒充模型输出。

## 执行入口

`pending_id` 为空表示没有已冻结待运行的任务。此时先读 `next`、`unverified` 与 `report`，针对下一项建立新的研究计划。
单独验证过的物理记录可以作为输入，不能用旧评分答案代替实时门禁。不可重复调用已完成的 ID。
在其他电脑上需携带当前提交与 research 下所有已跟踪文件。忽略目录内的环境与模型须单独配置。仅本地提交不会自动同步到其他电脑。

只有检查点列出待执行 ID 且现场没有同名运行或残留、前提通过时才使用。先在原项目设置绝对路径，再切换到已确认干净的验证检出。复核历史时只运行上面的校验命令。所有传入的文件必须与冻结提交一致。

```powershell
$id = $state.pending_id
if (!$id -or (Test-Path "research/runs/$id.json")) { throw "No unused pending ID" }
$stage = (Get-Content "research/configs/$id.json" -Raw -Encoding utf8 | ConvertFrom-Json).stage
if ($stage -notin 'contact','azure','scenarios','revision','motion_revision','vision','joint','astra_session','tray_vision','tray','tray_dialogue','tray_astra','tray_space','tray_placement','landing_compensation') {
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

[026](reports/20261215-mug-landing-compensation.md) 已完成，禁止重跑。离线、无模型，在干净工作树运行，输入按 CRLF 登记。`heading_compensation` 与 `tile_clearance_m` 默认关闭，改为默认需人工采纳。托盘线到此冻结，下一步回到 W02 主线，见[路线图](../docs/roadmap.md)。

### Azure 授权与预算

2026-12-15 更新。当前项目 Astra 仿真研究按自然月约 20,000 日元估算。常规合成任务不设统一六次上限，按预登记的场景和轮次派发，禁止重试或重复同一 ID。保留每次用量，记录费用估算范围。临近预算时先复核。只发送合成文字与结构化仿真状态，无原图、私人信息和真机。历史单轮限制仅供追溯。

019 已完成，当时的 6 次尝试均已返回。[结果与证据](reports/20261215-mug-astra-session.md)只读复查。Astra 是当前主线，不再常规重跑 Qwen。下文仅供追溯。

019 为单独的一轮 Astra 单杯仿真，最多 6 次，无重试。使用前检查当前账号、租户、部署版本和是否有同 ID 的进度。仅在尚未派发且授权有效时运行 `& $sim -X utf8 -B research/experiments/run_mug_astra_session.py --config $cfg --allow-six-requests`。出现 attempt 就计一次。已有进度或结果时只复查，不再运行。不自动改用 Qwen。

012 已全部完成，26 次请求均有回复。复核请查看 [012 报告](reports/20261215-mug-scenarios.md)，禁止重复派发。以下为历史运行方法。

012 使用本轮新的 Astra 授权，含控制最多 26 次。未启动且有有效授权时使用 `& $sim -X utf8 research/experiments/run_mug_azure.py --config $cfg --allow-scenario-requests`。若存在 `research/artifacts/<ID>/progress.jsonl`，先逐项核对 attempt 和 response，缺少回复的尝试也计入预算。保留现场，不复跑同一 ID。复核已完成研究只用上方只读命令。

011 单次授权仅覆盖六次合成对话推理。后续接手先读 `attempts`、`skipped` 与运行状态，禁止自动重复。授权不延伸至不同部署或新任务。
开始前核对当前 Azure CLI 账号、租户、目标部署和模型版本。仅在当前进程设置 `AZURE_OPENAI_HOST` 为用户指定的 Azure OpenAI 主机名，不含协议与路径。不得把主机、租户、账号、认证头写入记录。未执行且满足上述检查的已授权新任务才可用 `& $sim -X utf8 research/experiments/run_mug_azure.py --config $cfg --allow-six-requests`。
