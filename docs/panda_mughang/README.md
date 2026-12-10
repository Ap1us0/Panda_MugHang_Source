# Franka Panda MugHang

在 MuJoCo Warp 中将 SuperMimic 从 6 自由度 ARX5 迁移到 7 自由度 Franka Emika Panda，并在单张 RTX 2080 Ti（11 GB）上完成接触式挂杯训练、PPO 对照和失败诊断。策略使用低维状态观测，任务依次涉及抓杯、搬运、杯柄穿钩和释放挂稳。

![MugHang 最终评测总览，涵盖近似同预算基准、释放门控复核和自由初态漏斗](media/final_results.png)

## 项目贡献

- 适配七轴操作空间控制、解析前向运动学、关节观测和 IK 重置采样，增加 Panda 双指执行器和关节力矩限幅。
- 在 768 个并行仿真环境中使用 FP32 和 Plain CUDA Graph 训练 `1536×5` 世界模型，稳态显存约 9.5 GB。
- 构造并物理验证张爪预抓取初态，用配对评测和逐步轨迹定位自由初态的抓取瓶颈。

## 主要结果

| 实验 | 结果 |
| --- | --- |
| 近似同交互预算的算法基准 | 每个模型 1,536 局。PPO **24.80%**，SuperMimic v3 **36.26%**，差 **11.46 个百分点** |
| 冻结代表模型 v5 @ 12.5k | T4 张爪预抓取起点的原生挂稳在测试库为 **31/64**，独立验证库为 **105/256** |
| A · 释放门控复核 | T4 验证集 **105/256 → 103/256**，最终版本保留原策略释放 |
| B · 中程预抓取续训 | 相对同预算续训对照，T0 张爪到杯沿 **10 → 30/256**，双指提杯 **12 → 11/256**，挂稳 **2 → 1/256** |

所有结果来自仿真。基准对比使用相同评测起点和近似相同的仿真交互预算。续训使用一个训练种子，验证中的多个种子用于评估仿真随机性。中程预抓取扩大了接近杯沿的覆盖，T0 的抓取与端到端挂稳仍是后续问题。

正式代表权重标识为 `supermimic_v5/model_012500.pt`。在五类配对验证中，父模型的四类总分、五类总分和 T0 挂稳都高于两组续训终点，训练线在完成复核后冻结。

## 演示与证据

- [T4 预抓取演示](media/t4_pregrasp.mp4) 从张爪悬停的第 0 帧播到原生挂稳。
- [T0 自由初态成功回放](media/t0_free_start_replay.mp4) 展示 v5 @ 15k 的一条成功轨迹。
- [松手后成功与失败并排回放](media/post_lift_comparison.mp4) 对齐第一次提杯时刻，叠加钩杆距离和原生稳定计数。
- [完整结项报告](REPORT.md) 包含评测协议、每类结果、旧漏斗修正和版本冻结依据。
- [基准逐局数据](results/paired_1536.json) · [步骤 A 逐局数据](results/step_a_release_gate_256.json) · [步骤 B 逐局数据](results/step_b_curriculum_1280.json)

这里归档的是报告、逐局评测记录和演示。结果 JSON 中的训练库、权重和源日志路径保留为实验标识。若在 SuperMimic fork 中发布，可将本目录放在 `docs/panda_mughang/`，并从仓库首页链接到这里。

## 上游

项目建立在 emoPointer 的 SuperMimic manipulation 代码上，本地开发基线是 `eda7da480c6d92a68cc41c9628b7efdae08cae23`。Panda 仿真模型源自 MuJoCo Menagerie。[SuperMimic manipulation](https://github.com/emoPointer/supermimic_manipulation) · [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie)
