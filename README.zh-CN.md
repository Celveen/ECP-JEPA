<p align="right">
  <a href="README.md"><img src="https://img.shields.io/badge/English-6e7681?style=flat-square" alt="English"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E4%B8%AD%E6%96%87-0969da?style=flat-square" alt="中文（当前）"></a>
</p>

<div align="center">

# ECP：当世界模型陷入停滞

**潜在空间中的执行条件化规划（Execution-Conditioned Planning）**

[![Project Website](https://img.shields.io/badge/Project-Website-0b7a80.svg)](https://celveen.github.io/ECP-JEPA-Page/)
[![Stall Playground](https://img.shields.io/badge/Try_it-Stall_Playground-b95b38.svg)](https://celveen.github.io/ECP-JEPA-Page/#playground)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

基于潜在世界模型的规划器可能反复选择同样失败的动作：从几乎相同的状态重新规划，最小化的是同一个代价，控制器于是陷入闭环极限环，即**停滞（stall）**。ECP 把回合自身的执行历史变成纠正规划的信号：它根据潜在空间中的净位移**检测停滞**，把停滞状态**记入记忆**并转化为一项永远不会作用到目标上的排斥代价，同时**临时提高尚未完成的目标项的权重**。ECP 只修改动作目标函数，编码器、预测器与优化器保持不变，也不引入任何可学习参数；它同时适用于冻结的和在线自适应（AdaJEPA）的世界模型，以及梯度下降（GD）和交叉熵方法（CEM）规划器。

## 方法概览

<p align="center"><img src="assets/method.png" width="100%" alt="ECP 框架：交互偏置训练数据，以及围绕世界模型规划器的在线停滞检测、停滞记忆与临时目标重加权"></p>

```math
A_t^\ast=\arg\min_A\Big\{\,J_{\rm goal}(A;\alpha_t)\;+\;\kappa\,g_t\,\mathcal R^{\rm stall}_t(A)\Big\}
```

1. **检测停滞**：每次重规划后，比较最近 $W$ 个反馈步内的潜在净位移与到目标的剩余距离，$r_t=\sqrt{D(z_t,z_{t-W})/D(z_t,z_g)}$。比值越小越可能是停滞，并据此得到停滞权重 $w_t=\mathrm{clip}\big((\gamma_{\rm hi}-r_t)/(\gamma_{\rm hi}-\gamma_{\rm lo}),0,1\big)$。
2. **记住停滞状态（S）**：停滞时的观测加入回合记忆，每条记忆在 $\mathcal R^{\rm stall}_t$ 中贡献一个紧支撑核。核的半径只覆盖到目标距离的一部分（$\beta<1$），因此目标本身永远不会受到惩罚。
3. **重加权未完成的目标（P）**：在推动类任务中，一次停滞会把本体感知目标项的权重提高 $b$ 倍，持续三次规划调用；每次新的停滞都会重新开始计时。

当世界模型在线自适应时，可选的**损失门控**（$g_t$）会等到预测损失不再下降后再启动纠正。各公式与代码的对应关系见 [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md)（英文）。

## 快速开始

> [!IMPORTANT]
> **📌 详细实验设置见 [docs/REPRODUCE.zh-CN.md](docs/REPRODUCE.zh-CN.md)。**

### 安装

```bash
git clone https://github.com/Celveen/ECP-JEPA.git
cd ECP-JEPA
conda create -n ecp python=3.10 -y && conda activate ecp
pip install -r requirements.txt
```

请安装与本机 CUDA 驱动匹配的 `torch` / `torchvision`。点迷宫还需要 MuJoCo 2.1，Rope 需要 PyFleX（见 [docs/REPRODUCE.zh-CN.md](docs/REPRODUCE.zh-CN.md#1-安装)）。

### 运行示例

仓库不包含模型权重与数据集。准备好世界模型检查点后（见[数据与世界模型](docs/REPRODUCE.zh-CN.md#2-数据与世界模型)），构建 PushObj 目标，并在同一批任务上比较原生规划与 ECP：

```bash
# 1. 7 种形状 x 50 个目标，按有序分块保存
python scripts/build_targets.py --name pushobj --seed 100 --n 50 --chunk 10

# 2. 使用同一个冻结世界模型，分别运行原生规划与 ECP
for METHOD in native ecp; do
  python scripts/run_targets.py --targets data/targets/pushobj --ckpt checkpoints/pushobj_bias_16k_e3_seed0 \
      --epoch 3 --base frozen --method $METHOD --gpus 0
done
```

加上 `--max-episodes 1` 可做冒烟测试；改用 `--base adajepa` 即为在线自适应的世界模型。每个分块的成功率写入 `eval_outputs/pushobj/<base>_<method>/<chunk>/logs.json`，`per_iter_logs.json` 记录每次重规划的停滞比值 `ecp_r` 与权重 `ecp_w`。

ECP 的全部设置集中在一个配置块（`planner.ecp`）中，每个部分都可以用 Hydra 参数单独开关：

```bash
planner.ecp.kappa=0               # 关闭停滞记忆 S
planner.ecp.prop_boost=1          # 关闭目标重加权 P
planner.probe.mode=grad           # 在线自适应世界模型（AdaJEPA）；none 为冻结
planner.ecp.activation=loss_gate  # 配合 AdaJEPA：等预测损失进入平台期后再启动
```

## 仓库结构

```
ECP-JEPA/
├── plan.py                     # 规划 / 评估入口（Hydra）
├── train.py                    # 世界模型训练入口（Hydra）
├── conf/                       # Hydra 配置
│   ├── ecp_pushobj.yaml            # PushObj 与 PushT 上的 ECP（ResNet 世界模型，GD 或 CEM）
│   ├── ecp_maze.yaml               # 多布局点迷宫上的 ECP（GD）
│   ├── ecp_rope.yaml               # Rope 上的 ECP（DINO-WM，CEM，一个动作 = 一次推动）
│   ├── train_pushobj_bias16k.yaml  # PushObj 世界模型（T、L、Z、+ 形状）
│   ├── train_pushobj_T16k.yaml     # PushT 世界模型（T 形状）
│   └── encoder/ predictor/ decoder/ action_encoder/ proprio_encoder/ env/
├── planning/                   # 规划器
│   ├── ecp.py                      # ECP 规划器：停滞检测、记忆 S、重加权 P、损失门控
│   ├── rope_ecp.py                 # Rope 版 ECP：逐次推动反馈、分块 CEM
│   ├── adajepa*.py                 # 回合内在线自适应（AdaJEPA）
│   ├── mpc.py gd.py cem.py         # MPC 循环与动作优化器
│   ├── objectives.py evaluator.py  # 规划目标与评估
│   └── image_corruption.py         # PushT 视觉变化（模糊、椒盐噪声、变暗）
├── models/                     # 编码器、ViT 预测器、解码器、世界模型
├── datasets/                   # PushT / PushObj、点迷宫与可变形物体数据集
├── env/                        # PushT / PushObj、点迷宫（MuJoCo）与 Rope（PyFleX）环境
├── metrics/                    # 图像指标（LPIPS）
├── distributed_fn/             # 多 GPU 训练辅助工具
├── utils/                      # 通用工具、观测预处理器、OmegaConf 解析器
├── scripts/
│   ├── gen_pushobj_dataset.py      # 生成交互偏置训练数据
│   ├── build_targets.py            # 以有序分块形式构建 PushObj / PushT 评估目标
│   ├── run_targets.py              # 在目标集上运行原生规划或 ECP（冻结或 AdaJEPA）
│   └── run_rope.py                 # Rope 目标构建与运行
├── docs/
│   ├── REPRODUCE.md                # 每个实验的完整设置与命令（另有中文版）
│   └── IMPLEMENTATION.md           # 论文与代码的对应关系、规划器层级
└── assets/                     # README 图片与动画
    └── videos/                     # 动画的 MP4 版本
```

## 停滞与逃脱

以下配对 rollout 使用相同的起点、目标、检查点与随机种子。两次运行在 ECP 检测到停滞之前完全相同；轨迹线只保留最近五次重规划。

<p align="center"><img src="assets/rollouts.gif" width="100%" alt="PushObj、PushT、Maze 与 Rope 的目标、原生 rollout 和 ECP rollout"></p>

[观看概览视频](assets/videos/overview.mp4)。

### 在浏览器中体验

[Stall Playground](https://celveen.github.io/ECP-JEPA-Page/#playground) 在一个二维玩具任务上并排运行原生规划器与 ECP 规划器。你可以拖动起点或目标、自己画墙、调节 $\gamma$ 与 $\kappa$，观察记忆 $S$ 如何改变代价地形，直到智能体绕出困境。

## 引用

如果这项工作对你有帮助，请引用：

```bibtex
@misc{linECP,
  title  = {When World Models Stall: Execution-Conditioned Planning in Latent Space},
  author = {Lin, Chen and Wang, Hongwei and Tu, Yiyang and
            Zhou, Jiacheng and Fang, Shuangkang and Li, Bin},
  note   = {Manuscript}
}
```

## 致谢

本代码基于 [DINO-WM](https://github.com/gaoyuezhou/dino_wm)（世界模型、环境、数据集与训练），并沿用了 AdaJEPA 的在线自适应方法与 PushObj 评估协议。点迷宫环境来自 [D4RL](https://github.com/Farama-Foundation/D4RL)，Rope 环境使用 PyFleX，LPIPS 指标采用 [LPIPS](https://github.com/richzhang/PerceptualSimilarity) 的 PyTorch 移植版本。感谢各位作者公开代码。

## 许可证

本项目基于 [MIT License](LICENSE) 发布。
