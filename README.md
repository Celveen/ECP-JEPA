<p align="right">
  <a href="README.md"><img src="https://img.shields.io/badge/English-0969da?style=flat-square" alt="English (current)"></a>
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/%E4%B8%AD%E6%96%87-6e7681?style=flat-square" alt="中文"></a>
</p>

<div align="center">

# ECP: When World Models Stall

**Execution-Conditioned Planning in Latent Space**

[![Project Website](https://img.shields.io/badge/Project-Website-0b7a80.svg)](https://celveen.github.io/ECP-JEPA-Page/)
[![Stall Playground](https://img.shields.io/badge/Try_it-Stall_Playground-b95b38.svg)](https://celveen.github.io/ECP-JEPA-Page/#playground)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<img src="assets/overview.gif" width="100%" alt="ECP overview: native replanning stalls at an obstacle while ECP detects the stall, remembers it and escapes; paired PushObj, Maze, PushT and Rope rollouts play on the sides">

</div>

A latent world-model planner can keep choosing the same failing actions: replanning from nearly the same state
minimizes the same cost, so the controller ends up in a closed-loop limit cycle, a **stall**. ECP turns the
episode's own execution history into a corrective planning signal. It **detects stalls** from the net latent
movement, **remembers stalled states** as a repulsive cost that never touches the goal, and **temporarily
reweights the unfinished goal**. Only the action objective changes. The encoder, predictor and optimizer stay
as they are, no parameters are learned, and ECP works with frozen and online-adapted (AdaJEPA) world models and
with both gradient-descent (GD) and cross-entropy-method (CEM) planners.

## Highlights

- **PushObj: 43.7% → 72.3% (+28.6 pp)** with a frozen ResNet world model, ahead of online-adapting AdaJEPA
  (69.4%). Combined with AdaJEPA, ECP reaches **77.7%**.
- **PushT: 86.0% clean and 63.7% mean success over six visual shifts**, +7.4 pp over the strongest baseline.
  ECP never lowers PushT success in any of the 28 combinations of checkpoint, update rule and visual shift.
- **Maze and Rope.** On Maze, memory raises AdaJEPA success from 63.0% to 66.0% without losing a single native
  success (72.7% → 78.0% on medium routes). On Rope, it cuts DINO-WM's final Chamfer distance by **30.2%**
  (0.6865 → 0.4793) and lifts success from 55.0% to 71.7%.
- **Zero learned parameters.** Until the first detected stall, ECP plans exactly like the native planner.

## How ECP works

<p align="center"><img src="assets/method.png" width="100%" alt="ECP framework: interaction-biased training, then online stall detection, stagnation memory and temporary goal reweighting around the world model's planner"></p>

```math
A_t^\ast=\arg\min_A\Big\{\,J_{\rm goal}(A;\alpha_t)\;+\;\kappa\,g_t\,\mathcal R^{\rm stall}_t(A)\Big\}
```

1. **Detect a stall.** After every replan, compare the net latent movement over the last $W$ feedback steps
   with the remaining distance to the goal, $r_t=\sqrt{D(z_t,z_{t-W})/D(z_t,z_g)}$. A small ratio gives a stall
   weight $w_t=\mathrm{clip}\big((\gamma_{\rm hi}-r_t)/(\gamma_{\rm hi}-\gamma_{\rm lo}),0,1\big)$.
2. **Remember stalled states (S).** Stalled observations join an episode memory. Each one adds a
   compact-support kernel to $\mathcal R^{\rm stall}_t$ whose radius reaches only part of the way to the goal
   ($\beta<1$), so the goal itself is never penalized.
3. **Reweight the unfinished goal (P).** On pushing tasks, a stall boosts the proprioceptive goal term
   $b$-fold for three planning calls; each new stall renews the boost.

With an online-adapted world model, an optional **loss gate** ($g_t$) delays the correction until the
prediction loss stops improving. See [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md) for the mapping from
each equation to the code.

## Stall vs. escape

Paired rollouts with the same start, goal, checkpoint and seed. The runs are identical until ECP detects the
stall; trails show the last five replans.

<p align="center"><img src="assets/rollouts.gif" width="100%" alt="Goal, native rollout and ECP rollout for PushObj, PushT, Maze and Rope"></p>

### Try it in your browser

The [Stall Playground](https://celveen.github.io/ECP-JEPA-Page/#playground) runs a native planner and an ECP
planner side by side on a 2D toy task. Drag the start or the goal, draw your own walls, tune $\gamma$ and
$\kappa$, and watch memory $S$ reshape the cost landscape until the agent escapes.

<p align="center"><a href="https://celveen.github.io/ECP-JEPA-Page/#playground"><img src="assets/playground.gif" width="85%" alt="Stall Playground: the native planner stays pinned against a wall while ECP fills the stalled region with memory and reaches the goal"></a></p>

## Results

<table>
<tr>
<td width="56%" valign="top">

Success (%) within 150 controls, averaged over seven
PushObj shapes and six PushT visual shifts
(50 tasks each). Baselines list GD / CEM.

| Method | PushObj | PushT shifts |
|---|:---:|:---:|
| DINO-WM | 49.1 / 62.0 | 38.0 / 33.0 |
| LeWM | 60.6 / 64.0 | 39.3 / 40.3 |
| Frozen ResNet, released | 43.7 | 44.0 |
| AdaJEPA, released | 69.4 | 56.3 |
| **Ours (frozen)** | **72.3** | 55.7 |
| **Ours (AdaJEPA)** | **77.7** | **63.7** |

</td>
<td width="44%" valign="top">
<img src="assets/headline.png" width="100%" alt="PushObj success with base data, data augmentation, and data augmentation plus ECP for Frozen, LeWM and AdaJEPA">
</td>
</tr>
</table>

| Task | Metric | Native | With ECP |
|---|---|:---:|:---:|
| Maze (100 tasks, 5 held-out layouts) | Frozen / AdaJEPA success (%) | 48.0 / 63.0 | **50.0 / 66.0** |
| Rope (fixed DINO-WM, 60 runs) | Final Chamfer distance ↓ | 0.6865 | **0.4793** |
| | Success (%) | 55.0 | **71.7** |

## Repository structure

```
ECP-JEPA/
├── plan.py                     # planning / evaluation entry point (Hydra)
├── train.py                    # world-model training entry point (Hydra)
├── conf/                       # Hydra configs
│   ├── ecp_pushobj.yaml            # ECP on PushObj and PushT (ResNet world model, GD or CEM)
│   ├── ecp_maze.yaml               # ECP on the multi-layout point maze (GD)
│   ├── ecp_rope.yaml               # ECP on rope (DINO-WM, CEM, one action = one push)
│   ├── train_pushobj_bias16k.yaml  # world model for PushObj (shapes T, L, Z, +)
│   ├── train_pushobj_T16k.yaml     # world model for PushT   (shape T)
│   └── encoder/ predictor/ decoder/ action_encoder/ proprio_encoder/ env/
├── planning/                   # planners
│   ├── ecp.py                      # ECP planner: detector, memory S, reweighting P, loss gate
│   ├── rope_ecp.py                 # ECP for rope: push-wise feedback, chunked CEM
│   ├── adajepa*.py                 # within-episode online adaptation (AdaJEPA)
│   ├── mpc.py gd.py cem.py         # MPC loop and action optimizers
│   ├── objectives.py evaluator.py  # planning objective and evaluation
│   └── image_corruption.py         # PushT visual shifts (blur, salt-and-pepper, dark)
├── models/                     # encoders, ViT predictor, decoder, world model
├── datasets/                   # PushT / PushObj, point-maze and deformable datasets
├── env/                        # PushT / PushObj, point maze (MuJoCo) and rope (PyFleX) environments
├── metrics/                    # image metrics (LPIPS)
├── distributed_fn/             # multi-GPU training helpers
├── utils/                      # shared helpers, observation preprocessor, OmegaConf resolvers
├── scripts/
│   ├── gen_pushobj_dataset.py      # interaction-biased training data
│   ├── build_targets.py            # PushObj / PushT evaluation targets as ordered chunks
│   ├── run_targets.py              # native planning or ECP (frozen or AdaJEPA) over a target set
│   └── run_rope.py                 # rope targets and runs
├── docs/
│   ├── REPRODUCE.md                # full settings and commands for every experiment
│   └── IMPLEMENTATION.md           # paper-to-code map, planner hierarchy
└── assets/                     # README figures and animations
    └── videos/                     # MP4 versions of the animations
```

## Getting started

> [!IMPORTANT]
> **📌 See [docs/REPRODUCE.md](docs/REPRODUCE.md) for the detailed experimental settings.**

### Installation

```bash
git clone https://github.com/Celveen/ECP-JEPA.git
cd ECP-JEPA
conda create -n ecp python=3.10 -y && conda activate ecp
pip install -r requirements.txt
```

Install the `torch` / `torchvision` builds that match your CUDA driver. The point maze also needs MuJoCo 2.1
and rope needs PyFleX (see [docs/REPRODUCE.md](docs/REPRODUCE.md#1-installation)).

### Quick start

Model weights and datasets are not included. Once a world-model checkpoint is available (see
[Data and world models](docs/REPRODUCE.md#2-data-and-world-models)), build PushObj targets and compare native
planning with ECP on the same tasks:

```bash
# 1. 7 shapes x 50 targets, stored as ordered chunks
python scripts/build_targets.py --name pushobj --seed 100 --n 50 --chunk 10

# 2. native planning and ECP with the same frozen world model
for METHOD in native ecp; do
  python scripts/run_targets.py --targets data/targets/pushobj --ckpt checkpoints/pushobj_bias_16k_e3_seed0 \
      --epoch 3 --base frozen --method $METHOD --gpus 0
done
```

Add `--max-episodes 1` for a smoke test and use `--base adajepa` for an online-adapted world model. Each chunk
writes its success rate to `eval_outputs/pushobj/<base>_<method>/<chunk>/logs.json`, and `per_iter_logs.json`
traces the stall ratio `ecp_r` and weight `ecp_w` at every replan.

ECP is one config block (`planner.ecp`), and each part can be toggled with a Hydra override:

```bash
planner.ecp.kappa=0               # no stagnation memory S
planner.ecp.prop_boost=1          # no goal reweighting P
planner.probe.mode=grad           # adapt the world model online (AdaJEPA); none keeps it frozen
planner.ecp.activation=loss_gate  # with AdaJEPA: wait until the prediction loss plateaus
```

## Citation

If you find this work useful, please cite:

```bibtex
@misc{linECP,
  title  = {When World Models Stall: Execution-Conditioned Planning in Latent Space},
  author = {Lin, Chen and Wang, Hongwei and Tu, Yiyang and
            Zhou, Jiacheng and Fang, Shuangkang and Li, Bin},
  note   = {Manuscript}
}
```

## Acknowledgements

This code builds on [DINO-WM](https://github.com/gaoyuezhou/dino_wm) (world model, environments, datasets and
training) and follows the online adaptation and PushObj evaluation protocol of AdaJEPA. The point maze comes from
[D4RL](https://github.com/Farama-Foundation/D4RL), the rope environment uses PyFleX, and the LPIPS metric is a
PyTorch port of [LPIPS](https://github.com/richzhang/PerceptualSimilarity). We thank the authors for releasing
their code.

## License

This project is released under the [MIT License](LICENSE).
