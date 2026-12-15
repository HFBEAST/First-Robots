# 接续研究 · Codex / Claude / 人工

不需要前一个聊天。先看根目录 AGENTS.md、project.json 和列出的三份文档，再读[共享状态](handoff.json)与[杯子计划](experiments/mug.plan.md)。人类目标是转职可展示的中文指令与机器人任务判断。当前只允许仿真。结论留待人工复核。

## 接手时

1. 在项目根目录用 PowerShell 执行下列只读检查。对照 Git 历史、实际工作区与 JSON，确认没有另一个正在写同一轮的进程。IDE 和个人试验文件保留原状。若发现未提交的正式结果，先查它的 manifest 和原始报告，不重复派发。
2. 以记录与内容哈希为证据。若检查点落后，以最近已验证的结果重建。检查点领先则先找缺少的文件。新计划用了旧 run_id，或者前次中断留下同名产物，都不得覆盖。保留中断现场，查明原因，分配新 ID，先做最小复核。
3. 新 Agent 先用自己的话写下续接的单一问题、可用证据、未验证项及本轮停止条件。每阶段完成或中断后更新同一个 JSON，写 UTC 时间、阶段、证据路径、置信范围、未查项、下一步，补知识笔记，保存本地检查点。禁止各写一份独立状态。不要上传模型、私人路径或密钥。

```powershell
git status --short --branch
git log -4 --oneline
git worktree list
Get-Content research/handoff.json -Raw | ConvertFrom-Json
Get-ChildItem research/runs, research/reports, research/artifacts -Filter '*mug*'
Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" | Where-Object CommandLine -Match 'run_mug' | Select-Object ProcessId
```

## 环境与验证

使用根目录原有 `research/.venvs/mrbtp-demo-py312/Scripts/python.exe`（Python 3.12.11、mujoco 3.12.0、numpy 2.5.2、experiment-management 0.5.1）。如果是另一台机器，按相同包和版本配置。校验可在含个人文件的原目录做，正式运行需干净且可追溯的检出。Windows 源文件换行可能影响哈希。不要清空工作区。

```powershell
$sim = (Resolve-Path ./research/.venvs/mrbtp-demo-py312/Scripts/python.exe).Path
& $sim -m experiment_management validate-index .
& $sim -m unittest discover -s tests
$state = Get-Content research/handoff.json -Raw | ConvertFrom-Json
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

只有检查点列出待执行 ID 且现场没有同名运行或残留、前提通过时才使用。先在原项目设置绝对路径，再切换到已确认干净的验证检出。复核历史时只运行上面的校验命令。所有传入的文件必须与冻结提交一致。

```powershell
$llm = (Resolve-Path ../Qwen3-TTS/.venv/Scripts/python.exe).Path
$weights = (Resolve-Path research/sources/Qwen3-4B-Instruct-2507).Path
$id = $state.pending_id
if (!$id -or (Test-Path "research/runs/$id.json")) { throw "No unused pending ID" }
$cfg = "research/configs/$id.json"
if ((Get-Content $cfg -Raw -Encoding utf8 | ConvertFrom-Json).stage -eq 'contact') {
  & $sim research/experiments/run_mug.py --config $cfg
} else {
  & $sim research/experiments/run_mug_decision.py --config $cfg --llm-python $llm --weights $weights
}
```

权重文件清单与 SHA-256 见 [002 配置](configs/EXP-20261215-002-mug-language.json)。模型进程只接收消息和加载参数。
实际 CUDA 推理要使用同一 GPU 环境。原始响应在 result.json，物理轨迹在 artifacts，命令和依赖在 runs。
