# 092 · 放盘补偿信息误入抬升条件

2026-12-22 · 冻结 `9ce969d` · [预登记](../experiments/EXP-20261222-092-mug-retreat-replay-cost.md) · [阻断记录](EXP-20261222-092-mug-retreat-replay-cost.result.json) · 待复核

首个杯 X352 的 088 拒绝对照触发 `Failure not independently computed`。0/4 对完成，其余三例未运行，不估算收益。原始清单与进度保留。

从 090 与 088 共用的前段取第 10、11 条标称通过候选。两条落点 Y 分别约 −138.006 和 −129.006 mm。相同失败偏移下，还原的初始状态、抬升阶段、抓取参数和完整放回任务一致。比较字段仅在抬升任务的 heading_compensation 记录中有差异。抓取朝向均为 5.00177°，不同的放盘朝向及位置导致签名不相等，但原规划器的第二次退路请求命中了缓存。

[补偿函数](../../src/first_robots/mug.py)只写转运、放置坐标并返回诊断信息。[分段逻辑](../protocols/mug_staged_commit.py)的抬升序列在 lift 结束。[放回构造](../protocols/mug_staged_backout.py)另建完整任务。下轮保留抓取朝向和全部放回输入，单独验证送达补偿诊断的适用边界，先过这个反例再恢复对照。未改规划器或物理门禁。
