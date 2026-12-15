# Orbbec 深度相机只读盘点 · 2026-12-15 夜间

无人值守第 2 项。只用 `Get-PnpDevice` 与 `Get-PnpDeviceProperty` 读取 Windows 设备登记，不打开数据流、不启动或重置设备、不装驱动。序列号和完整实例路径不入库。对照[既有硬件记录](../hardware/HW-20260903-001-orbbec-astra-pro-observation-stack.json)。

## 结果

| 登记项（VID 2BC5） | 类别 | 当前在线 | 最近接入 |
|---|---|---|---|
| PID 0403 复合设备 → ORBBEC Depth Sensor + ORBBEC Audio Device | Orbbec / MEDIA | 否 | 2026-09-03 08:28 |
| PID 0501 复合设备 → Astra Pro HD Camera（实例 A） | Camera | 否 | 2026-09-03 08:28 |
| PID 0501 复合设备 → Astra Pro HD Camera（实例 B） | Camera | 否 | 2026-09-02 23:55 |

- **当前连接的 Orbbec 设备：0 台。** 所有登记项 `Present=False`。在线的相机只有一台非 Orbbec 的普通网络摄像头。
- 历史上至少有 **1 台** Astra Pro 类设备：9 月 3 日同一时刻接入了一组深度（0403）和彩色（0501）。
- 第二个 0501 实例的实例号由 USB 端口位置生成，不是设备序列号，可能是同一台换了 USB 口，也可能是第二台。只读登记无法区分，也没有第二个深度（0403）登记，因此**不能据此认定有两台深度相机**。

## 对 W05 分支的含义

按[路线图](../../docs/roadmap.md)“设备分支”：一台可验证单路采集和单位，两台才做双路身份、同步和外参。本次盘点只能支持“最多确认 1 台、当前未连接”。在所有者接上设备并再做一次只读盘点之前，W05 默认走离线或仿真分支，不用复制帧补齐第二台。是否接设备、接几台由所有者决定（见 `autonomy.pending_decisions`）。

## 限制

- 设备登记只说明曾经枚举过，不证明深度流、标定或单位可用。
- 未检查 Linux/WSL 侧的 USB 透传。
