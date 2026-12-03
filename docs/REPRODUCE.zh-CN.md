# 复现实验

本文档介绍安装、数据与世界模型、论文中使用的确切设置，以及每个实验的运行命令。论文公式与代码的对应关系见
[IMPLEMENTATION.md](IMPLEMENTATION.md)（英文）。

- [1. 安装](#1-安装)
- [2. 数据与世界模型](#2-数据与世界模型)
- [3. 实验设置](#3-实验设置)
- [4. 运行实验](#4-运行实验)
  - [PushObj](#pushobj)
  - [PushT](#pusht)
  - [Maze](#maze)
  - [Rope](#rope)
- [5. 输出文件](#5-输出文件)

## 1. 安装

```bash
conda create -n ecp python=3.10 -y
conda activate ecp
pip install -r requirements.txt
```

- 请安装与本机 CUDA 驱动匹配的 `torch` / `torchvision`。
- 点迷宫需要 MuJoCo 2.1 二进制文件（`mujoco-py`）；PushT / PushObj 与 Rope 不需要。
- Rope 需要编译好的 PyFleX，并先 `source` 其 `env.sh`。Rope 世界模型通过 `torch.hub` 加载 DINOv2 ViT-S/14 编码器（首次使用需要联网或已有 hub 缓存）。
- 无显示器的环境需要设置 `SDL_VIDEODRIVER=dummy`（运行脚本已自动设置）。

## 2. 数据与世界模型

仓库不包含模型权重与数据集。一个检查点目录包含 `hydra.yaml`（训练配置，定义了模型与环境）和 `checkpoints/model_<epoch>.pth`。

| | 世界模型 | 训练 | 评估目标 |
|---|---|---|---|
| PushObj | ResNet-GeM 编码器 + Transformer 预测器，`checkpoints/pushobj_bias_16k_e3_seed0`，epoch 3 | 交互偏置数据，`conf/train_pushobj_bias16k.yaml` | 7 种形状 x 50 个目标，来自 `data/pushobj_eval/val_<shape>/plan_targets.pkl` |
| PushT | 同上架构，`checkpoints/pushobj_T16k_bias_e3_seed0`，epoch 3 | T 形状的交互偏置数据，`conf/train_pushobj_T16k.yaml` | 50 个目标，来自 `data/pushobj_eval/val_T/plan_targets.pkl` |
| Maze | AdaJEPA 公开的多布局迷宫检查点（SmallResNet），`latest` | 无 | `data/diverse_maze` 留出布局上 100 条按距离控制的路线 |
| Rope | DINO-WM（冻结的 DINOv2 patch 编码器，ViT 预测器），`latest` | DINO-WM 可变形物体数据，仅 rope | 20 个验证集起始状态 + 数据集中其后 5 次推动的目标 |

`data/pushobj_eval/` 存放 AdaJEPA 公开的 PushObj / PushT 评估片段。论文中的 AdaJEPA 与冻结基线也使用 AdaJEPA 公开的世界模型：PushObj 用 `pushobj_shape_shift`，PushT 用 `pusht_visual_shift`，均为 `latest`。

```bash
# PushObj：交互偏置数据（偏置 b_c = 9 px，噪声 sigma_c = 10 px），然后训练世界模型
python scripts/gen_pushobj_dataset.py --source data/pusht_noise --out-dir data/pushobj_bias_16k \
    --shapes T,L,Z,+ --train-per-shape 4000 --val-per-shape 1000 \
    --action-bias-px 9 --action-noise-px 10 --placement source
python train.py --config-name train_pushobj_bias16k      # -> checkpoints/pushobj_bias_16k_e3_seed0

# PushT
python scripts/gen_pushobj_dataset.py --source data/pusht_noise --out-dir data/pushobj_T16k_bias \
    --shapes T --train-per-shape 16000 --val-per-shape 1000 --max-draws 2 \
    --action-bias-px 9 --action-noise-px 10 --placement source
python train.py --config-name train_pushobj_T16k         # -> checkpoints/pushobj_T16k_bias_e3_seed0

# Rope DINO-WM（2 张 GPU）
DATASET_DIR=<DATA> torchrun --standalone --nproc_per_node 2 train.py \
    env=deformable_env env.kwargs.object_name=rope env.dataset.object_name=rope encoder=dino \
    frameskip=1 num_hist=1 model.train_encoder=false training.straighten=False +training.eval_lpips=false \
    training.epochs=100 training.batch_size=32 training.encoder_lr=1e-6 training.save_every_x_epoch=10 \
    training.save_every_x_iterations=0 hydra.run.dir=checkpoints/rope_dino_h1_fs1_e100_seed0
```

PushObj / PushT 世界模型训练 3 个 epoch，Temporal Straightening 系数 λ_TS = 0.01，有效 batch 为 64，使用 bf16。编码器使用 Adam（lr 1e-5），预测器与嵌入层使用 AdamW（lr 5e-4，weight decay 0.01）。

## 3. 实验设置

所有任务共用的 ECP 设置（配置块 `planner.ecp`）：

| 符号 | 含义 | 取值 | 配置键 |
|---|---|---|---|
| κ | 停滞记忆强度 | 2（0 为关闭 S） | `kappa` |
| β | 记忆核平方半径占目标距离的比例 | 0.25 | `beta` |
| W | 检测窗口（反馈步数） | 3 | `window` |
| γ_lo, γ_hi | 满权重 / 零权重阈值，γ_lo = γ_hi / 3 | 因任务而异，见下表 | `gamma_lo`, `gamma_hi` |
| b | 本体感知目标权重倍数 | 10，持续三次规划调用（1 为关闭 P） | `prop_boost`, `boost_replans: 2` |
| W_g, τ_g | 损失门控：窗口（重规划次数）与相对改善阈值 | 3, 0.05 | `gate_window`, `gate_theta` |
| ε | 数值下限 | 1e-12 | |

**各任务的默认阈值不同。** `conf/ecp_pushobj.yaml` 默认使用 PushObj 主实验设置（γ_lo / γ_hi = 0.15 / 0.45），其他任务使用 0.05 / 0.15：

| | PushObj | PushT | Maze | Rope |
|---|---|---|---|---|
| 配置 | `ecp_pushobj` | `ecp_pushobj` | `ecp_maze` | `ecp_rope` |
| γ_lo / γ_hi | **0.15 / 0.45** | **0.05 / 0.15** | 0.05 / 0.15 | 0.05 / 0.15 |
| 需要的覆盖参数 | 无 | `planner.ecp.gamma_lo=0.05 planner.ecp.gamma_hi=0.15` | 无 | 无 |
| 组件 | S + P | S + P | 仅 S（`prop_boost: 1`） | 仅 S，记忆权重固定为 1 |
| 预热（检测器最早可触发的重规划） | 10 次重规划 | 10 次重规划 | 冻结：7 次；AdaJEPA：4 次 | 5 次推动 |
| 启动方式 | 首次停滞 | 首次停滞 | 冻结：首次停滞；AdaJEPA：损失门控 | 首次停滞 |
| 规划器 | GD：100 步 Adam，lr 0.1，余弦调度；CEM：200 个样本，30 个精英，10 次迭代 | 同 PushObj | GD，同 PushObj | CEM：300 个样本，30 个精英，10 次迭代 |
| 规划视野 / 执行 | 25 次控制（5 个模型步），执行 5 次 | 同上 | 同上，每次控制重复 4 次 | 每次规划 3 次推动，每次推动后观测 |
| 预算 | 30 次重规划（150 次控制） | 同上 | 30 次重规划 | 20 次推动 |
| 目标函数 | 前 5 次重规划只看终止帧，之后看所有帧（`staged`） | 同上 | 所有帧 | 终止帧 |
| 成功条件 | 推杆 / 物体联合位置误差 < 20 px 且角度误差 < π/9 | 同上 | 位置误差 < 0.5 | Chamfer 距离 < 0.3 |
| 任务 | 7 种形状 x 50 个目标（seed 100） | 50 个目标 x 7 种视觉条件（seed 100） | 100 条 medium 路线（方块距离 6–9，seed 100） | 20 个目标 x seed 99、100、101 |

PushT 视觉条件（Hydra 覆盖参数）：

| 条件 | 覆盖参数 |
|---|---|
| 无扰动 | 无 |
| 模糊 | `ood_corruption=blur ood_level=2.0` |
| 椒盐噪声 | `ood_corruption=snp1 ood_level=0.01` |
| 变暗 | `ood_corruption=dark ood_level=0.9` |
| 红色推杆 / 红色物体 / 红色目标 | `++env_kwargs_override.agent_color=Red` / `++env_kwargs_override.color=Red` / `++env_kwargs_override.goal_color=Red` |

在 `paired_noise: true`（默认）下，每帧观测的椒盐噪声由回合编号与评估器调用次数决定，因此原生规划与 ECP 在第一次采取不同动作之前看到的噪声完全相同。

AdaJEPA（`planner.probe.mode=grad`）在每个执行块之后更新一次：在最近五段转移上做一步 Adam，更新最后一个 Transformer block、最终 norm 与编码器头（lr 分别为 5e-4 与 1e-5）。每个回合都从离线检查点重新开始。`planner.probe.mode=none` 保持世界模型冻结。

## 4. 运行实验

`scripts/run_targets.py` 会并行运行目标集的各个分块，`--gpus` 中每一项对应一个并行任务（同一 id 可以重复）。已完成的分块会被跳过，所以重复执行同一命令即可断点续跑。加上 `--max-episodes 1` 可做冒烟测试。

### PushObj

```bash
python scripts/build_targets.py --name pushobj --shapes I L square Z small_tee + T --seed 100 --n 50 --chunk 10

CKPT=checkpoints/pushobj_bias_16k_e3_seed0
for BASE in frozen adajepa; do
  for METHOD in native ecp; do
    python scripts/run_targets.py --targets data/targets/pushobj --ckpt $CKPT --epoch 3 \
        --base $BASE --method $METHOD --gpus 0,1,2,3
  done
done
```

使用 CEM 时添加
`--extra planner.sub_planner.target=planning.cem.CEMPlanner planner.sub_planner.opt_steps=10 --root eval_outputs/pushobj_cem`。

### PushT

```bash
python scripts/build_targets.py --name pusht --shapes T --seed 0 --n 50 --chunk 50

CKPT=checkpoints/pushobj_T16k_bias_e3_seed0
python scripts/run_targets.py --targets data/targets/pusht --ckpt $CKPT --epoch 3 --base adajepa --method ecp \
    --gpus 0 --root eval_outputs/pusht_blur \
    --extra planner.ecp.gamma_lo=0.05 planner.ecp.gamma_hi=0.15 ood_corruption=blur ood_level=2.0
```

对每种基础模型、方法与视觉条件重复上述命令，每种条件使用单独的 `--root`。论文中使用的 50 个目标文件的 SHA256 为 `1950b39e5d3ba13b30c14a435a400d84cd3fbe30138cdfed55e98b202d76277b`。

### Maze

```bash
# 冻结世界模型，首次停滞即启动
python plan.py --config-name ecp_maze ckpt_base_path=/abs/path/to/maze_ckpt eval_data_path=/abs/path/to/diverse_maze \
    hydra.run.dir=eval_outputs/maze/frozen_ecp
# AdaJEPA，损失门控启动
python plan.py --config-name ecp_maze ckpt_base_path=/abs/path/to/maze_ckpt eval_data_path=/abs/path/to/diverse_maze \
    planner.probe.mode=grad planner.ecp.activation=loss_gate planner.ecp.warmup=4 \
    hydra.run.dir=eval_outputs/maze/adajepa_ecp
# 原生规划：添加 planner.ecp.kappa=0
```

### Rope

```bash
source $PYFLEX_ROOT/env.sh
CKPT=/abs/path/to/checkpoints/rope_dino_h1_fs1_e100_seed0

DATASET_DIR=<DATA> python scripts/run_rope.py targets --ckpt $CKPT --chunks 1 2 --gpu 0   # 20 个目标
python scripts/run_rope.py run --ckpt $CKPT --method ecp --seeds 99 100 101 --gpus 0,1,2,3
python scripts/run_rope.py run --ckpt $CKPT --method native --seeds 99 100 101 --gpus 0,1,2,3
```

每个目标在独立进程中运行，拥有各自的实时模拟器。对全局第 `g` 个目标，环境种子为 `seed * g + 1`，规划种子为 `seed + g`。

## 5. 输出文件

PushObj / PushT / Maze 的运行结果写入各自的 `hydra.run.dir`：

| 文件 | 内容 |
|---|---|
| `logs.json` | 最终成功率（`final_eval/success_rate`） |
| `final_eval_results.npz` | 每个回合的成功与否及动作 |
| `per_iter_logs.json` | 每次重规划：状态、距离、是否成功、停滞比值 `ecp_r`、权重 `ecp_w`、记忆大小、所执行计划的目标值与惩罚项 |
| `ecp_episodes.jsonl` | 每个回合：首次触发、启动步、记忆大小 |

Rope 的运行结果写入 `rope_metrics.npz`（初始及每次推动后的 Chamfer 距离、是否成功、推动次数）与 `ecp_records.json`。
