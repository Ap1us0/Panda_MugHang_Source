# Panda MugHang 安装与复现

命令在仓库根目录的 Bash 中执行。Windows 上可以用 GitHub Desktop 管理本地仓库，在 WSL2 Ubuntu 中运行训练。需要 NVIDIA GPU、能运行 `nvidia-smi` 的驱动环境、Git 和 uv。本仓库当前版本的网格及展示素材已作为普通 Git 文件存放。

```bash
nvidia-smi
uv python install 3.13
uv sync --locked --extra dev
uv run --locked clab --help
uv run --locked pytest -q tests/test_mug_hang_binding_profiles.py
bash scripts/panda_smoke.sh logs/panda_smoke
```

检查脚本会采集不同种子的训练和测试状态库、运行三轮训练并输出 `logs/panda_smoke/eval.json`。这是安装和数据链路检查，模型只有三轮训练，成功率没有性能含义。重复运行时传入新的输出目录。训练运行会将模型、`params/env.yaml` 等环境配置一起保存。

## Panda 配置

每次启动 Python 或 `clab` 前先选择对应配置。观测和控制在导入任务时绑定到该配置。

| 用途 | `CLAB_MUG_HANG_ROBOT` | `CLAB_MUG_HANG_PREGRASP` | `CLAB_PANDA_OPEN_POS` |
| --- | --- | --- | --- |
| v3 与 PPO 的原四类基准 | `panda` | `0` | `0.040` |
| v5、v6 和 T4 | `panda` | `1` | `0.032` |
| 运行上游 ARX5 权重 | `arx5` | `0` | 使用 ARX5 自身的控制设置 |

Panda 的开爪数值是单指关节位置目标，单位为米。评测默认从权重同级运行目录读取 `params/env.yaml`。独立取得 v3、PPO 或 v5 权重时，可用 `--training-env-config` 指向 [随仓库归档的训练环境配置](../../configs/panda_mughang/)；这些配置只替换了本机训练库路径。自己重训时以本次运行的 `params/env.yaml` 为准。

## 生成状态库

下面先重建四类数据，再以 32 mm 控制器复核训练、测试库并派生第五类。合成轨迹在仿真中做物理检查。依赖版本、硬件和 GPU 接触计算的差异可能改变最终接受的行。要逐行复核已发表的数字，应使用记录中的原始状态库及对应权重和环境 YAML。

```bash
mkdir -p banks/panda reports checkpoints
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1
export CLAB_MUG_HANG_ROBOT=panda CLAB_MUG_HANG_PREGRASP=0 CLAB_PANDA_OPEN_POS=0.040
collect=(--task mug_hang --device cuda:0 --cuda-graph-mode plain
         --num-envs 512 --nconmax 512 --njmax 2048)

uv run --locked clab resets collect "${collect[@]}" --split train --seed 42 \
  --per-type 1024 --output banks/panda/train_bank.pt
uv run --locked clab resets collect "${collect[@]}" --split test --seed 999 \
  --per-type 128 --output banks/panda/test_bank.pt
uv run --locked clab resets collect "${collect[@]}" --split validation --seed 2026 \
  --per-type 128 --output banks/panda/validation_2026.pt

export CLAB_MUG_HANG_PREGRASP=1 CLAB_PANDA_OPEN_POS=0.032
uv run --locked clab resets collect "${collect[@]}" --split train --seed 42 \
  --source-bank banks/panda/train_bank.pt --per-type 1024 \
  --output banks/panda/train_bank_v5_32mm.pt
uv run --locked clab resets collect "${collect[@]}" --split test --seed 999 \
  --source-bank banks/panda/test_bank.pt --per-type 128 \
  --output banks/panda/test_bank_v5_32mm.pt
uv run --locked clab resets collect "${collect[@]}" --split validation --seed 2026 \
  --per-type 128 --output banks/panda/validation_2026_v5.pt
```

## 重建训练配置

使用 768 个并行环境、FP32、Plain CUDA Graph 和 11 GB 显存配置。以下预算为完整训练，快速接口核验用前面的 smoke 命令。

```bash
common=(--task mug_hang --device cuda:0 --cuda-graph-mode plain --num-envs 768
        --nconmax 512 --njmax 2048 --wm-hidden 1536 1536 1536 1536 1536
        --policy-hidden 1024 512 256 --critic-hidden 256 128 --wm-batch-size 1024
        --policy-batch-size 2048 --buffer-steps 800 --amp none --no-pin-replay
        --world-model-only-iterations 600 --world-model-schedule epochs
        --reset-start-fraction 0.25 --exploration-fraction 0.15)

export CLAB_MUG_HANG_PREGRASP=0 CLAB_PANDA_OPEN_POS=0.040
uv run --locked clab train supermimic "${common[@]}" --seed 2 \
  --reset-bank banks/panda/train_bank.pt --output checkpoints/v3 \
  --iterations 15000 --learning-rate-decay-iterations 15000 --warmup-steps 64 \
  --world-model-epochs 4 --save-interval 2500

export CLAB_MUG_HANG_PREGRASP=1 CLAB_PANDA_OPEN_POS=0.032
uv run --locked clab train supermimic "${common[@]}" --seed 5 \
  --reset-bank banks/panda/train_bank_v5_32mm.pt --output checkpoints/v5 \
  --iterations 15000 --learning-rate-decay-iterations 15000 --warmup-steps 64 \
  --world-model-epochs 8 --save-interval 2500
```

对外代表权重是 v5 的 `model_012500.pt`。同预算基准使用 v3 的 `model_015000.pt` 和 PPO 的 `model_878.pt`。PPO 使用四类 Panda 配置、`--reward imagined`、1,024 环境和 `--seed 0`。原训练使用 150、449 和 878 三个续训端点，按实际执行轮数约 28.87M 次仿真交互。以下是同向训练和评测的入口，恢复路径取决于 CLI 打印的带时间戳运行目录。

```bash
export CLAB_MUG_HANG_PREGRASP=0 CLAB_PANDA_OPEN_POS=0.040
ppo=(--task mug_hang --reset-bank banks/panda/train_bank.pt --num-envs 1024
     --gpu-ids 0 --seed 0 --reward imagined --cuda-graph-mode plain
     --nconmax 184 --njmax 704 --log-root checkpoints/ppo)
uv run --locked clab train ppo "${ppo[@]}" --iterations 151 --save-interval 50
# 将下列变量替换为上一步命令打印的真实 checkpoint 路径。
uv run --locked clab train ppo "${ppo[@]}" --resume "$PPO_150" \
  --iterations 300 --save-interval 100
uv run --locked clab train ppo "${ppo[@]}" --resume "$PPO_449" \
  --iterations 430 --save-interval 150
```

## 评测入口

普通测试从测试库采样。下例复用 T4 演示对应的 v5 五类权重口径。

```bash
export CLAB_MUG_HANG_PREGRASP=1 CLAB_PANDA_OPEN_POS=0.032
uv run --locked clab eval policy --task mug_hang --algorithm supermimic \
  --checkpoint checkpoints/v5/model_012500.pt --reset-bank banks/panda/test_bank_v5_32mm.pt \
  --training-env-config configs/panda_mughang/v5_env.yaml \
  --num-envs 256 --episodes-per-type 64 --seeds 123 --split-label held_out \
  --cuda-graph-mode plain --output reports/v5_12500_test.json
```

配对脚本则依照**类别和库行号**枚举全部初态。它记录初态与质量、惯量、摩擦哈希，并可用 `--reference` 核对逐局键及哈希。自由初态漏斗在下一步动作前对仍存活的首个回合采样，排除自动重置帧。

```bash
export CLAB_MUG_HANG_PREGRASP=0 CLAB_PANDA_OPEN_POS=0.040
uv run --locked python scripts/panda_paired_eval.py --algorithm supermimic \
  --checkpoint checkpoints/v3/model_015000.pt --reset-bank banks/panda/validation_2026.pt \
  --seeds 123 124 125 --output reports/v3_paired.json
uv run --locked python scripts/panda_paired_eval.py --algorithm ppo \
  --checkpoint "$PPO_878" --reset-bank banks/panda/validation_2026.pt \
  --seeds 123 124 125 --reference reports/v3_paired.json --output reports/ppo_paired.json
```

## 步骤 A 和步骤 B

**步骤 A** 在 T4 上对同一 v5 权重分别运行原策略和 12 mm × 3 步释放门控。原始实验使用每个种子的 128 个 T4 初态，共 256 局。下面的脚本提供该对照入口。归档 JSON 另外保留了原实验的逐局未放行分类。

```bash
export CLAB_MUG_HANG_PREGRASP=1 CLAB_PANDA_OPEN_POS=0.032
t4=(--checkpoint checkpoints/v5/model_012500.pt --reset-bank banks/panda/validation_2026_v5.pt
    --categories 4 --seeds 124 125)
uv run --locked python scripts/panda_paired_eval.py "${t4[@]}" --output reports/a_original.json
uv run --locked python scripts/panda_paired_eval.py "${t4[@]}" --release-gate \
  --reference reports/a_original.json --output reports/a_gated.json
```

**步骤 B** 只替换 T4 训练库。派生时对 T0–T3 张量做一致性检查，两个短训分支使用上文的 `common` 和同一个父模型。

```bash
uv run --locked python scripts/derive_mid_t4.py --source banks/panda/train_bank_v5_32mm.pt \
  --output banks/panda/train_bank_v6_mid.pt
v6=(--resume checkpoints/v5/model_012500.pt --seed 5 --iterations 2000
    --learning-rate-decay-iterations 18000 --warmup-steps 256 --world-model-epochs 8
    --save-interval 1000)
uv run --locked clab train supermimic "${common[@]}" "${v6[@]}" \
  --reset-bank banks/panda/train_bank_v5_32mm.pt --output checkpoints/v6_ctrl
uv run --locked clab train supermimic "${common[@]}" "${v6[@]}" \
  --reset-bank banks/panda/train_bank_v6_mid.pt --output checkpoints/v6_mid

paired=(--reset-bank banks/panda/validation_2026_v5.pt --seeds 124 125)
uv run --locked python scripts/panda_paired_eval.py "${paired[@]}" \
  --checkpoint checkpoints/v5/model_012500.pt --output reports/b_parent.json
for arm in ctrl mid; do
  uv run --locked python scripts/panda_paired_eval.py "${paired[@]}" \
    --checkpoint "checkpoints/v6_$arm/model_014500.pt" \
    --reference reports/b_parent.json --output "reports/b_$arm.json"
done
```

历史数据见 [1,536 局基准](results/paired_1536.json)、[步骤 A](results/step_a_release_gate_256.json)、[步骤 B](results/step_b_curriculum_1280.json) 和 [结项报告](REPORT.md)。步骤 A/B 是离线研究对照，冻结版 v5 使用原始释放策略。
