# Execution-Conditioned Planning (ECP)

ECP turns an episode's own execution history into a corrective signal for latent world-model MPC. Once the
controller stalls, replanning from nearly the same state would minimize the same cost and repeat the failed
actions. ECP prevents this with three parts:

- **Stall detection.** The detector compares the net latent movement over the last `W` feedback steps with the
  remaining latent distance to the goal, `r = sqrt(D(z_t, z_{t-W}) / D(z_t, z_g))`, and maps it to a stall
  weight `w = clip((γ_hi - r) / (γ_hi - γ_lo), 0, 1)`.
- **Stagnation memory S.** Stalled observations are stored for the episode. They add a compact-support
  repulsive term `κ R_stall` to the planning objective. The term excludes the goal by construction (β < 1).
- **Temporary goal reweighting P.** On a stall, the proprioceptive goal term is weighted `b` times for three
  planning calls; each new stall renews the boost.

ECP changes only the action objective: the encoder, predictor and optimizer are untouched. It works with frozen
world models and with world models adapted online by AdaJEPA. With AdaJEPA, an optional loss gate delays the
correction until the online prediction loss stops improving. Before the first intervention, ECP plans exactly
like the native planner. The repository also contains the interaction-biased data generator (object-directed
bias and Gaussian noise added to source actions) used to train the world models.

## Repository structure

```
plan.py                      planning / evaluation entry point (Hydra)
train.py                     world-model training entry point (Hydra)
conf/
  ecp_pushobj.yaml           PushObj and PushT (ResNet world model, GD or CEM)
  ecp_maze.yaml              multi-layout point maze (GD)
  ecp_rope.yaml              rope (DINO-WM, CEM, one action = one push)
  train_pushobj_bias16k.yaml world model for PushObj (shapes T, L, Z, +)
  train_pushobj_T16k.yaml    world model for PushT (shape T)
  train.yaml, encoder/ predictor/ decoder/ action_encoder/ proprio_encoder/ env/
planning/
  ecp.py                     ECP planner: detector, stagnation memory, goal reweighting, loss gate
  rope_ecp.py                ECP for rope: push-wise feedback, chunked CEM, fixed-strength memory
  adajepa_probe.py, adajepa.py, adajepa_mpc.py   per-sample MPC with an optional AdaJEPA update
  mpc.py, gd.py, cem.py, objectives.py, evaluator.py, image_corruption.py
models/ datasets/ env/ metrics/   world models, datasets, environments (PushT/PushObj, point maze, rope)
scripts/
  build_targets.py           PushObj / PushT evaluation targets as ordered chunks
  run_targets.py             run native planning or ECP (frozen or AdaJEPA) over a target set
  run_rope.py                rope targets and runs
  gen_pushobj_dataset.py     interaction-biased training data
```

## Installation

```bash
pip install -r requirements.txt     # Python 3.10
```

- Install the `torch` / `torchvision` builds that match your CUDA driver.
- The point maze needs the MuJoCo 2.1 binaries (`mujoco-py`). PushT/PushObj and rope do not.
- Rope needs a PyFleX build with its `env.sh` sourced. The rope world model loads the DINOv2 ViT-S/14 encoder
  through `torch.hub` (network access or a warm hub cache once).
- Runs without a display need `SDL_VIDEODRIVER=dummy` (the run scripts set it).

## Data and world models

Weights and datasets are not included. A checkpoint directory holds `hydra.yaml` (the training config, which
defines the model and the environment) and `checkpoints/model_<epoch>.pth`.

| | World model | Training | Evaluation targets |
|---|---|---|---|
| PushObj | ResNet-GeM encoder + Transformer predictor, `checkpoints/pushobj_bias_16k_e3_seed0`, epoch 3 | interaction-biased data, `conf/train_pushobj_bias16k.yaml` | 7 shapes x 50 targets from `data/pushobj_eval/val_<shape>/plan_targets.pkl` |
| PushT | same architecture, `checkpoints/pushobj_T16k_bias_e3_seed0`, epoch 3 | interaction-biased data with shape T, `conf/train_pushobj_T16k.yaml` | 50 targets from `data/pushobj_eval/val_T/plan_targets.pkl` |
| Maze | released AdaJEPA multi-layout maze checkpoint (SmallResNet), `latest` | none | 100 distance-controlled routes on held-out layouts of `data/diverse_maze` |
| Rope | DINO-WM (frozen DINOv2 patch encoder, ViT predictor), `latest` | DINO-WM deformable data, rope only | 20 validation start states + the goal of the dataset's next 5 pushes |

`data/pushobj_eval/` holds the PushObj / PushT evaluation segments released with AdaJEPA. The AdaJEPA and
frozen baselines in the paper also use the world models released with AdaJEPA: `pushobj_shape_shift` for
PushObj and `pusht_visual_shift` for PushT, both `latest`.

```bash
# PushObj: interaction-biased data (bias b_c = 9 px, noise sigma_c = 10 px), then the world model
python scripts/gen_pushobj_dataset.py --source data/pusht_noise --out-dir data/pushobj_bias_16k \
    --shapes T,L,Z,+ --train-per-shape 4000 --val-per-shape 1000 \
    --action-bias-px 9 --action-noise-px 10 --placement source
python train.py --config-name train_pushobj_bias16k      # -> checkpoints/pushobj_bias_16k_e3_seed0

# PushT
python scripts/gen_pushobj_dataset.py --source data/pusht_noise --out-dir data/pushobj_T16k_bias \
    --shapes T --train-per-shape 16000 --val-per-shape 1000 --max-draws 2 \
    --action-bias-px 9 --action-noise-px 10 --placement source
python train.py --config-name train_pushobj_T16k         # -> checkpoints/pushobj_T16k_bias_e3_seed0

# Rope DINO-WM (2 GPUs)
DATASET_DIR=<DATA> torchrun --standalone --nproc_per_node 2 train.py \
    env=deformable_env env.kwargs.object_name=rope env.dataset.object_name=rope encoder=dino \
    frameskip=1 num_hist=1 model.train_encoder=false training.straighten=False +training.eval_lpips=false \
    training.epochs=100 training.batch_size=32 training.encoder_lr=1e-6 training.save_every_x_epoch=10 \
    training.save_every_x_iterations=0 hydra.run.dir=checkpoints/rope_dino_h1_fs1_e100_seed0
```

The PushObj / PushT world models are trained for 3 epochs with the Temporal Straightening coefficient
λ_TS = 0.01, effective batch 64 and bf16. The encoder uses Adam (lr 1e-5); the predictor and embedders use
AdamW (lr 5e-4, weight decay 0.01).

## Settings

ECP settings shared by all tasks (config block `planner.ecp`):

| Symbol | Meaning | Value | Key |
|---|---|---|---|
| κ | stagnation-memory strength | 2 (0 disables S) | `kappa` |
| β | squared-radius fraction of the memory kernels | 0.25 | `beta` |
| W | detection window (feedback steps) | 3 | `window` |
| γ_lo, γ_hi | full-weight / zero-weight thresholds, γ_lo = γ_hi / 3 | per task, see below | `gamma_lo`, `gamma_hi` |
| b | proprioceptive goal-weight multiplier | 10, for three planning calls (1 disables P) | `prop_boost`, `boost_replans: 2` |
| W_g, τ_g | loss gate: window (replans) and relative-improvement threshold | 3, 0.05 | `gate_window`, `gate_theta` |
| ε | numerical floor | 1e-12 | |

**Default thresholds differ by task.** `conf/ecp_pushobj.yaml` defaults to the main PushObj setting
(γ_lo / γ_hi = 0.15 / 0.45); the other tasks use 0.05 / 0.15:

| | PushObj | PushT | Maze | Rope |
|---|---|---|---|---|
| Config | `ecp_pushobj` | `ecp_pushobj` | `ecp_maze` | `ecp_rope` |
| γ_lo / γ_hi | **0.15 / 0.45** | **0.05 / 0.15** | 0.05 / 0.15 | 0.05 / 0.15 |
| Overrides | none | `planner.ecp.gamma_lo=0.05 planner.ecp.gamma_hi=0.15` | none | none |
| Components | S + P | S + P | S only (`prop_boost: 1`) | S only, unit memory weights |
| Warm-up (first replan the detector may fire) | 10 replans | 10 replans | frozen: 7 replans; AdaJEPA: 4 | 5 pushes |
| Activation | first stall | first stall | frozen: first stall; AdaJEPA: loss gate | first stall |
| Planner | GD: 100 Adam steps, lr 0.1, cosine schedule; CEM: 200 samples, 30 elites, 10 iterations | as PushObj | GD as PushObj | CEM: 300 samples, 30 elites, 10 iterations |
| Horizon / execution | 25 controls (5 model steps), execute 5 | same | same, each control repeated 4 times | 3 pushes planned per call, observe after every push |
| Budget | 30 replans (150 controls) | same | 30 replans | 20 pushes |
| Objective | terminal for the first 5 replans, then all frames (`staged`) | same | all frames | terminal |
| Success | joint pusher/object position error < 20 px and angle error < π/9 | same | position error < 0.5 | Chamfer distance < 0.3 |
| Tasks | 7 shapes x 50 targets (seed 100) | 50 targets x 7 visual conditions (seed 100) | 100 medium routes (block distance 6-9, seed 100) | 20 targets x seeds 99, 100, 101 |

PushT visual conditions (Hydra overrides):

| Condition | Overrides |
|---|---|
| clean | none |
| blur | `ood_corruption=blur ood_level=2.0` |
| salt-and-pepper | `ood_corruption=snp1 ood_level=0.01` |
| dark | `ood_corruption=dark ood_level=0.9` |
| red agent / red object / red goal | `++env_kwargs_override.agent_color=Red` / `++env_kwargs_override.color=Red` / `++env_kwargs_override.goal_color=Red` |

With `paired_noise: true` (the default), the salt-and-pepper noise of every observation is keyed by the
episode and the evaluator call. Native and ECP runs therefore see identical noise until their first different
action.

AdaJEPA (`planner.probe.mode=grad`) updates after every executed block. It takes one Adam step on the five most
recent transition segments and adapts the last Transformer block, the final norm and the encoder head (lr 5e-4
and 1e-5). Each episode starts from the offline checkpoint. `planner.probe.mode=none` keeps the world model
frozen.

## Running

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

For CEM, add
`--extra planner.sub_planner.target=planning.cem.CEMPlanner planner.sub_planner.opt_steps=10 --root eval_outputs/pushobj_cem`.

### PushT

```bash
python scripts/build_targets.py --name pusht --shapes T --seed 0 --n 50 --chunk 50

CKPT=checkpoints/pushobj_T16k_bias_e3_seed0
python scripts/run_targets.py --targets data/targets/pusht --ckpt $CKPT --epoch 3 --base adajepa --method ecp \
    --gpus 0 --root eval_outputs/pusht_blur \
    --extra planner.ecp.gamma_lo=0.05 planner.ecp.gamma_hi=0.15 ood_corruption=blur ood_level=2.0
```

Repeat the command for each base, method and visual condition, with a separate `--root` per condition. The
50-target file used in the paper has SHA256 `1950b39e5d3ba13b30c14a435a400d84cd3fbe30138cdfed55e98b202d76277b`.

### Maze

```bash
# frozen world model, first-stall activation
python plan.py --config-name ecp_maze ckpt_base_path=/abs/path/to/maze_ckpt eval_data_path=/abs/path/to/diverse_maze \
    hydra.run.dir=eval_outputs/maze/frozen_ecp
# AdaJEPA, loss-gated activation
python plan.py --config-name ecp_maze ckpt_base_path=/abs/path/to/maze_ckpt eval_data_path=/abs/path/to/diverse_maze \
    planner.probe.mode=grad planner.ecp.activation=loss_gate planner.ecp.warmup=4 \
    hydra.run.dir=eval_outputs/maze/adajepa_ecp
# native planning: add planner.ecp.kappa=0
```

### Rope

```bash
source $PYFLEX_ROOT/env.sh
CKPT=/abs/path/to/checkpoints/rope_dino_h1_fs1_e100_seed0

DATASET_DIR=<DATA> python scripts/run_rope.py targets --ckpt $CKPT --chunks 1 2 --gpu 0   # 20 targets
python scripts/run_rope.py run --ckpt $CKPT --method ecp --seeds 99 100 101 --gpus 0,1,2,3
python scripts/run_rope.py run --ckpt $CKPT --method native --seeds 99 100 101 --gpus 0,1,2,3
```

Every target runs in its own process with its own live simulator. The environment seed is `seed * g + 1` and the
planning seed `seed + g` for global target `g`.

## Outputs

PushObj / PushT / Maze runs write to their `hydra.run.dir`:

| File | Content |
|---|---|
| `logs.json` | final success rate (`final_eval/success_rate`) |
| `final_eval_results.npz` | per-episode success and actions |
| `per_iter_logs.json` | per replan: state, distances, success, stall ratio `ecp_r`, weight `ecp_w`, memory size, objective and penalty of the executed plan |
| `ecp_episodes.jsonl` | per episode: first trigger, activation step, memory size |

Rope runs write `rope_metrics.npz` (initial and per-push Chamfer distance, success, pushes) and `ecp_records.json`.
