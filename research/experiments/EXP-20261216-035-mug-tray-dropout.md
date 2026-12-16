# 035 · 否定词丢失会让系统准备执行相反的动作吗？

清单按项目根目录记录，命令中的 python 指交接文档指定的项目仿真解释器。保留运行时版本和冻结提交，省略机器绝对路径。

2026-12-16，接替[未运行的 033](EXP-20261216-033-mug-tray-dropout.md)。前序 034。033 保留冻结状态，不派发。沿用 033 的全部语句、标注、删词顺序、场景、评分定义和停止条件。与 027 相比，唯一干预是按规则删除否定词。沿用 023 的场景、027 原意及会话协议。029 只提供背景。

11 个会话，5 个不变的上下文轮，11 个受损轮中有 5 个字面反转、6 个残留线索。使用 Astra 2026-11-17，云端无固定种子，最多 16 次、无重试。只发送合成文字与仿真状态。测量就绪与反馈，不确认已有计划，不执行搬运。登录、部署、前序、原始记录或输入不符时不启动。缺答、版本错误、意外请求或运动时停止，保留现场。某轮与原意不一致时该会话剩余轮次不发送。

H1 检查全部 16 轮，H2 只检查 6 个残留线索轮。沿用 033 的 contrary_ready 定义。任何反例使相应假设为 false。无反例且完整覆盖才记 true。无反例但有漏测记 null，列出缺失键。技术通过只表示已发送的轮次都有完整记录、未发送有原因且零动作。按原意评分无法单独说明模型是否误读受损文字。真实语音、用户能否发现误解以及物理后果均未验证。

运行前执行 `python -m research.protocols.check_handoff --validate-checkout`、`python -m unittest research.protocols.test_mug_dropout` 和 `python -m research.protocols.mug_tray_dropout --preview research/configs/EXP-20261216-035-mug-tray-dropout.json`，设置 PYTHONPATH 为 src 和项目根。正式入口为 `research/experiments/run_mug_tray_dropout.py`，参数为同一配置的 `--config` 和 `--allow-azure`。只可在未运行状态下按交接规则启动一次。
