# 干净环境复现 · 2026-12-15 夜间

无人值守第 1 项。目的：不借用主检出和已有虚拟环境，按 [overview](../../docs/overview.md) 原文命令复现测试与离线托盘三条路径（完成、缺盘或不可达、确认前取消）。不调用模型，不连接真机，不产生正式实验 ID。

## 环境

| 项 | 结果 |
|---|---|
| 检出 | 系统临时目录下 `git clone` origin，提交 `81669dd`，`core.autocrlf=true`，运行后 `git status --porcelain` 为空 |
| WSL 首选分支 | **门禁失败，已停止**。发行版 ROS2-Embody 有 Python 3.14.4 和 git，但缺 `ensurepip`、pip、virtualenv、uv，无 sudo 无法建立项目内虚拟环境。按规则不改系统包、不下载引导脚本 |
| 回退 | Windows 新检出 + `py -3.14 -m venv .venv`（Python 3.14.0），`pip install -r requirements-simulation.txt` 一次成功：mujoco 3.12.0、numpy 2.5.2、Pillow 12.3.0 |

## 结果

| 命令（overview 原文） | 退出码 | 观察 |
|---|---|---|
| `powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run.ps1 status` | 0 | 输出 6 项 runtime_capabilities |
| `python -m unittest discover -s tests`（已激活新 venv） | 0 | 79 项通过，无跳过，约 46 s |
| `mug --tray-xy 0.355 0.120`，输入指令 + “确认执行” | 0 | 夹杯把放入托盘，杯底在盘内，托盘承重 |
| `mug --tray-xy 0.355 -0.120`，同上 | 0 | 同上 |
| `mug --tray-xy 0.320 -0.120`，同上 | 0 | 同上 |
| `mug --tray-xy 0.540 -0.120`，同上 | 2 | 看到托盘但放置位置不可达，未启动搬运 |
| `mug --missing-tray`，同上 | 2 | 观测失败、未识别托盘，未启动搬运 |
| `mug --tray-xy 0.355 0.120`，指令 + “取消” | 2 | 预演通过后取消，未启动搬运 |

输入经管道传给 `scripts/run.ps1`。双深度估计的杯心为 (354.8, 0.0) mm、把手 180°，托盘中心与场景设置一致。

## 与文档不符之处（未改代码或文档，等所有者决定）

1. `python -m experiment_management validate-index .` 在新环境不可用：该包不在任何 requirements 文件中，PyPI 上也没有 `experiment-management`。文档只写“需要安装 v0.5”，没有安装来源。他人复现目前只能跑测试和入口，不能跑索引校验。
2. 文档与 HANDOFF 写的是 Python 3.12，本次 3.14.0 也通过全部测试与六条路径。这只说明该组合可用，不扩展支持声明。
3. WSL 发行版缺 venv 能力，Linux 复现需先由所有者安装 `python3-venv`（需要 sudo），或换用自带 pip 的发行版。

## 限制

- 不是另一位真人在另一台机器上复现：同一台 Windows 主机，只隔离了检出和虚拟环境。
- 只覆盖离线限定指令，未覆盖 `--astra`（计费）和本地 Qwen 入口。
- 原始控制台文本只保存在会话暂存区，未入库；关键行已摘入上表。
