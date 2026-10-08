# 项目概览

## 目标

First-Robots 的当前目标是在现实桌面场景中，用一台 SO-101、两台固定深度相机和一台腕部 RGB 相机，
根据自然语言指令定位、抓取并移动目标物体。首个任务是将一个已知直立圆柱从固定 A 放到固定 B。

先完成简单 MuJoCo 场景中的机械运动与接触抓取，再接入虚拟视觉和语言，扩展受控变量，最后进行真机
标定与受控任务验证。多机器人接力和协同留作后续方向，不作为当前单臂任务的前置条件。

## 用户与边界

- 主要用户：机器人研究者、系统开发者和实验人工复核者。
- 当前阶段：单臂仿真；固定目标运动、已知坐标及冻结双深度快照驱动的圆柱接触搬运已通过正式技术校验。
  快照前馈和有限中文句式绑定有公开源码接口；实时视觉闭环/通用语言模型仍待接入，不是已采纳真机能力。
- 当前研究平台目标：先在 MuJoCo 中使用 SO-101 / SO-ARM101 模型验证，再逐级转向真机。
- LLM 用于语言 grounding、方案提议和解释；不直接负责关节控制或安全判定。
- 控制基线可以显式使用已知目标坐标；视觉任务必须用相机估计替换该输入，并保留真值用于独立评价。
- 研究旁车是可选证据支持；删除它不能破坏产品测试或运行入口。

## 如何运行与验证

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/run.ps1 status
py -3 -m unittest discover -s tests -v
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/governance.ps1 validate-index .
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/governance.ps1 verify-detachable .
```

仿真功能需在安装 `requirements-simulation.txt` 的 Python 环境中运行：

```powershell
$env:PYTHONPATH = 'src'
python -m first_robots.cli reach --config config/sim_reach.json
python -m first_robots.cli pick-place --config config/sim_pick_place.json
python -m first_robots.cli ground --instruction "把圆柱放到B区"
```

`reach` 输出实际运动和 IK 结果；数值设置属于虚拟开发基线，真实相机、关节零位与动力学需另行验证。
`pick-place` 执行受阶段门禁约束的圆柱接触搬运，输出接触力、物体位置和终态判定；B 是配置中的
合成区域，不是精确点放置或真机精度承诺。`ground` 无需仿真依赖，只预览离线有限句式到意图的绑定，
ready 返回 0，需要澄清/拒绝返回 2；它不触发机械运动。上述命令均不读取 `research/`。

另有独立公开函数 `first_robots.reachability.analyze_horizontal_side_pose(model, target_world_m,
side_pose_ik, gripper_command_rad)`，供运动前的几何复核：返回支持模型下的精确水平终点可达、
不可达或未确定，以及分支/关节排除理由。模型参数参与计算，不硬编码实验位置；默认搬运现已
通过 `preflight_pick_place_endpoints` 在运动前检查六个位置姿态，阻塞/未确定则不推进物理。
通过预检不保证路径或夹持成功，原执行门禁仍保留。技术验证与限界见 [当前状态](status.md)。

最后两条依赖已安装的 `experiment-management` v0.5 CLI 包。验证通过只证明项目索引和研究
可拆卸性，不代表任何机器人研究结论已经成立。
