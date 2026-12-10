# Franka Panda MugHang

**SuperMimic vs PPO · 7-DoF Franka Emika Panda · MuJoCo Warp**

[任务演示](#任务演示) · [PPO 对比](#supermimic-vs-ppo) · [工程适配](#panda-工程适配) · [快速运行](#快速运行) · [完整复现](docs/panda_mughang/REPRODUCE.md)

这个项目把原本使用六轴 ARX5 的 SuperMimic 操作框架迁移到七轴 Franka Panda，用低维状态观测学习抓杯、搬运、穿钩和释放挂稳。训练和评测在单张 **RTX 2080 Ti（11 GB）** 上运行。

> 在近似相同的 **2,885 万步仿真交互预算**下，SuperMimic v3 的原生挂稳成功率为 **36.26%**，PPO 为 **24.80%**。每个模型评测 **1,536 个配对回合**。

## 任务演示

![Franka Panda 在 MuJoCo 中从 T4 张爪预抓取初态开始，抓杯、搬运、穿钩并挂稳](docs/panda_mughang/media/t4_preview.gif)

**SuperMimic v5 @ 12.5k。** 第 0 帧的夹爪已张开并悬停在杯沿附近。策略随后完成抓杯到释放，演示在第 94 步触发原生挂稳并定格。该权重从 T4 起步在测试库完成 **31/64** 局，在独立验证库完成 **105/256** 局。[高清演示](docs/panda_mughang/media/t4_pregrasp.mp4) · [T0 自由初态成功回放（v5 @ 15k）](docs/panda_mughang/media/t0_free_start_replay.mp4) · [释放成功与失败并排回放](docs/panda_mughang/media/post_lift_comparison.mp4)

## SuperMimic vs PPO

在 Panda 的原四类验证库上逐行枚举 **512 个初态 × 3 个评测种子**。两组使用相同初态和物理随机化设置、近似相同的仿真交互预算，以及对齐的训练奖励口径。评测使用确定性策略和同一原生成功判据。[配对协议与逐局 JSON](docs/panda_mughang/results/paired_1536.json)

![1,536 局配对仿真评测。左侧为 PPO 24.80% 和 SuperMimic v3 36.26%，右侧展示 T0 至 T3 的分项结果](docs/panda_mughang/media/ppo_paired_1536.png)

| 方法 | 仿真交互 | 总成功率 | T0 自由初态 | T1 桌面持杯 | T2 空中持杯 | T3 已穿钩 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO @ 878 | 28.87M | 381/1,536 · 24.80% | 0 | 0 | 0 | **381** |
| **SuperMimic v3 @ 15k** | 28.85M | **557/1,536 · 36.26%** | 0 | **109** | **79** | 369 |

每类 384 局。v3 的总分比 PPO 高 **11.46 个百分点**，增益来自桌面与空中持杯起点。在自由初态上，两组在这套协议下均为 0/384。

<details>
<summary><strong>独立测试库 · 256 局结果与原始训练曲线</strong></summary>

在另一套 `test_bank.pt` 上，评测种子为 123，每个类别 64 局。PPO 为 **64/256（25.00%）**，v3 为 **91/256（35.55%）**，增加 **10.55 个百分点**。图中的交互步数为仿真环境交互。[该测试库的两个终点及逐局记录](docs/panda_mughang/results/ppo_v3_heldout_256.json)

![原始测试库对比图，包含 PPO 与 SuperMimic 的成功率、原生回报、持杯起点和分项结果](docs/panda_mughang/media/ppo_heldout_curves_256.png)

</details>

## Panda 工程适配

| 模块 | 适配内容 |
| --- | --- |
| 机器人和控制 | 七轴 Panda 绑定、`7×7` 质量矩阵、`6×7` 雅可比的操作空间控制、分关节力矩限幅与独立双指执行器 |
| 观测和采样 | 解析前向运动学、关节观测切片、IK 重置采样。解析观测与仿真观测最大差约 `2.17 × 10⁻⁶` |
| 单卡训练 | 768 个并行世界、`1536×5` 世界模型、FP32、Plain CUDA Graph，稳态显存约 9.5 GB |
| 状态库 | 四类起点按自由初态、桌面持杯、空中持杯和已穿钩组织。v5 增加经过物理验证的 T4 张爪预抓取起点 |

[Panda 绑定与模型](src/clab/robots/panda/) · [MugHang 任务](src/clab/tasks/mug_hang/) · [控制与运动学](src/clab/controllers/)

## 从失败诊断到最终版本

在 v3 的 64 路自由初态诊断中，37 路第一步就发出闭爪命令，只有 2 路接近杯沿 3 cm 内。加入张爪预抓取状态后，两轮受控实验分别检查了释放时机和初态覆盖。

| 对照 | 结果 | 结项决策 |
| --- | --- | --- |
| T4 释放门控复核 | 原生挂稳 **105/256 → 103/256**，有 94 局拦截后始终未放行 | 采用原策略释放 |
| 中程预抓取续训 | T0 张爪到杯沿 **10 → 30/256**，双指提杯 **12 → 11/256**，挂稳 **2 → 1/256** | 记录接近阶段的改善，冻结 v5 @ 12.5k |

所有报告数字来自仿真。配对评测的多种子用于覆盖评测随机性，续训对照使用一个训练种子。[最终实验总览图](docs/panda_mughang/media/final_results.png) · [结项报告与完整分项](docs/panda_mughang/REPORT.md)

## 快速运行

在 Linux 或带 NVIDIA GPU 支持的 WSL2 中运行。仓库提供模型网格、展示文件及 `uv.lock`。WSL2 的 GPU 由 Windows 主机驱动提供。[uv 安装](https://docs.astral.sh/uv/getting-started/installation/) · [NVIDIA CUDA on WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

```bash
uv python install 3.13
uv sync --locked --extra dev
uv run --locked pytest -q tests/test_mug_hang_binding_profiles.py
```

在 `nvidia-smi` 能看到 CUDA 设备的环境中，可以运行小规模端到端检查。它会生成小型训练与测试库，训练 3 轮，然后用原生成功判据评测。

```bash
bash scripts/panda_smoke.sh logs/panda_smoke
```

从头重建可使用仓库中的状态库采集、训练与配对评测脚本。复评已有权重需要相应 checkpoint 和状态库，公布的环境 YAML 可随权重一起使用。[完整复现指南](docs/panda_mughang/REPRODUCE.md) · [脚本](scripts/) · [训练环境配置](configs/panda_mughang/) · [结果与媒体目录](docs/panda_mughang/README.md)

## 上游与许可证

项目基于 emoPointer 的 SuperMimic manipulation，开发基线为 `eda7da480c6d92a68cc41c9628b7efdae08cae23`。原项目说明保存在 [英文 README](README.upstream.md) 与 [中文 README](README.zh-CN.md)。上游源码许可证见 [MIT LICENSE](LICENSE)。Panda 网格来自 MuJoCo Menagerie 的 `526cc497b73413ecd990200b926be9357c6e6b26`，模型 XML 针对 MugHang 做了适配，许可证随 [模型资产](src/clab/robots/panda/assets/MENAGERIE_LICENSE) 保留。[SuperMimic manipulation](https://github.com/emoPointer/supermimic_manipulation) · [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
