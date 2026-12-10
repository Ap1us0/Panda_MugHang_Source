# SuperMimic on Franka Panda · MugHang

把 SuperMimic 的六轴 ARX5 操作框架迁移到七轴 Franka Emika Panda，在 MuJoCo Warp 中训练抓杯、搬运、穿钩和松手挂稳。项目使用单张 RTX 2080 Ti（11 GB）、低维状态观测和经过物理验证的重置状态库。

![Panda 从张爪预抓取初态抓杯，搬运后挂稳](docs/panda_mughang/media/t4_preview.gif)

演示从 **T4 张爪预抓取初态**开始，夹爪已悬停在杯沿附近，之后的抓取和挂稳由策略完成。[高清演示](docs/panda_mughang/media/t4_pregrasp.mp4) · [自由初态成功回放](docs/panda_mughang/media/t0_free_start_replay.mp4) · [释放前后对照](docs/panda_mughang/media/post_lift_comparison.mp4)

## 结果

| 评测 | 结果 |
| --- | --- |
| 近似同交互预算，1,536 局原四类配对评测 | PPO **24.80%**，SuperMimic v3 **36.26%**，增加 **11.46 个百分点** |
| 代表模型 SuperMimic v5 @ 12.5k，从 T4 开始 | 测试集 **31/64**，独立验证集 **105/256** |
| 释放门控，256 局 T4 配对复核 | **105/256 → 103/256**，结项采用原释放策略 |
| 中程预抓取续训，配对 T0 诊断 | 张爪到杯沿 **10→30/256**，双指提杯 **12→11/256**，原生挂稳 **2→1/256** |

以上都是仿真结果。T0 从自由初态开始，T4 从张爪预抓取位置开始。对比设置、每类结果和停止训练的依据见 [结项报告](docs/panda_mughang/REPORT.md)。

## 安装与快速验证

在 Linux 或带 NVIDIA GPU 支持的 WSL2 中运行。这个仓库使用 Python 3.13 和 `uv.lock` 固定的依赖，网格和展示文件已随源码提供。WSL2 的 GPU 由 Windows 主机驱动提供。[uv 安装](https://docs.astral.sh/uv/getting-started/installation/) · [NVIDIA CUDA on WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

```bash
cd /path/to/Panda_MugHang_Source
uv python install 3.13
uv sync --locked --extra dev
uv run --locked pytest -q tests/test_mug_hang_binding_profiles.py
```

在 `nvidia-smi` 能看到 CUDA 设备的环境中，可以运行小规模端到端检查。它会生成小型训练与测试库，训练 3 轮，然后用原生成功判据评测。

```bash
bash scripts/panda_smoke.sh logs/panda_smoke
```

[完整复现指南](docs/panda_mughang/REPRODUCE.md)包含 Panda 的四类与五类配置、状态库生成、v3/v5/PPO 训练、配对评测和步骤 A/B。已冻结的训练权重需另行提供。基准 JSON、图片和视频均已随源码归档。

## 源码位置

- [Panda 机器人绑定、模型和执行器](src/clab/robots/panda/)
- [MugHang 任务、重置库和奖励](src/clab/tasks/mug_hang/)
- [解析运动学与操作空间控制](src/clab/controllers/)
- [复现实验脚本](scripts/)
- [原始训练环境配置](configs/panda_mughang/)
- [逐局评测记录与展示](docs/panda_mughang/README.md)

## 上游与许可证

项目基于 emoPointer 的 SuperMimic manipulation，开发基线为 `eda7da480c6d92a68cc41c9628b7efdae08cae23`。原项目说明保存在 [英文 README](README.upstream.md) 与 [中文 README](README.zh-CN.md)。上游源码许可证见 [MIT LICENSE](LICENSE)。Panda 网格来自 MuJoCo Menagerie 的 `526cc497b73413ecd990200b926be9357c6e6b26`，模型 XML 针对 MugHang 做了适配，许可证随 [模型资产](src/clab/robots/panda/assets/MENAGERIE_LICENSE) 保留。[SuperMimic manipulation](https://github.com/emoPointer/supermimic_manipulation) · [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
