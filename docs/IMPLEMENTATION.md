# Implementation notes

## From the paper to the code

Equation numbers refer to Sec. 3 of the paper. Config keys live under `planner.ecp.*` unless noted.

| Paper | Code | Config key |
|---|---|---|
| Branch-normalized latent distance $D_\alpha$, Eq. (1) | `planning/objectives.py` (`create_objective_fn`); the same metric inside `ECPMPCPlanner._post_env_feedback` and `_penalty` | `objective.alpha`, `alpha` |
| ECP objective $J_{\rm goal}(A;\alpha_t)+\kappa g_t\mathcal R^{\rm stall}_t(A)$, Eq. (2) | `ECPMPCPlanner._objective` (`planning/ecp.py`), wrapped around the sub-planner's objective | `kappa` |
| Net-movement stall ratio $r_t$, Eq. (3) | `ECPMPCPlanner._post_env_feedback` | `window`, `warmup` |
| Stall weight $w_t$, Eq. (4) | `ECPMPCPlanner._post_env_feedback` | `gamma_lo`, `gamma_hi` |
| Memory amplitude $s_j$ and support $\rho_j$, Eq. (5) | `ECPMPCPlanner._build_mem` (memory re-encoded with the current encoder at every replan) | `beta` |
| Compact-support kernel $K_j$, Eq. (6), and penalty $\mathcal R^{\rm stall}_t$, Eq. (7) | `ECPMPCPlanner._penalty` (late-frame weights $\pi_h \propto 2^h$) | `base` |
| Temporary goal reweighting $\alpha_t=b\,\alpha_0$ for three planning calls | `ECPMPCPlanner._objective`, `_boosting` | `prop_boost`, `boost_replans` |
| Loss gate $q_t$, Eq. (8) | `ECPMPCPlanner._activation_due` | `activation: loss_gate`, `gate_window`, `gate_theta` |
| Rope variant: push-wise feedback, chunked CEM, unit memory weights | `planning/rope_ecp.py` (`RopeECPPlanner`, `stall_penalty`) | `warmup_pushes`, `window_pushes`, `strength: fixed` |
| Interaction-biased data, $u_i+b_c\,\mathrm{unit}(c_i-p_i)+\sigma_c\eta_i$ | `scripts/gen_pushobj_dataset.py` | `--action-bias-px`, `--action-noise-px` |
| Online adaptation (AdaJEPA) | `planning/adajepa.py`, `planning/adajepa_mpc.py`, `planning/adajepa_probe.py` | `planner.adapt.*`, `planner.probe.mode` |

## Planner hierarchy

```
BasePlanner                    planning/base_planner.py
└── MPCPlanner                 planning/mpc.py            MPC loop (native planning)
    ├── AdaJEPAMPCPlanner      planning/adajepa_mpc.py    within-episode adaptation
    │   └── ProbeMPCPlanner    planning/adajepa_probe.py  per-sample loop, diagnostics (probe.mode=none: frozen)
    │       └── ECPMPCPlanner  planning/ecp.py            ECP for PushObj, PushT and Maze
    └── RopeECPPlanner         planning/rope_ecp.py       ECP for rope (one action = one push)
```

The sub-planners that optimize actions inside each replan are `planning/gd.py` (`GDPlanner`) and
`planning/cem.py` (`CEMPlanner`; `ContextCEMPlanner` in `planning/rope_ecp.py` for rope). ECP does not modify
them: `ECPMPCPlanner` replaces the sub-planner's `objective_fn` with `_objective`, which adds the stall penalty
and the goal reweighting, and wraps its `plan` to log the objective and penalty of each executed plan.

## Native planning is the special case `kappa = 0`

- Until the first detected stall the memory is empty and the goal weight is at its base value, so the ECP
  objective equals the native objective term by term.
- The global RNG is seeded per episode (`ECPMPCPlanner._plan_single`), so a native run and an ECP run with the
  same base and seed execute identical actions until ECP first changes the objective. Paired comparisons in the
  paper rely on this.
- `scripts/run_targets.py --method native` sets `planner.ecp.kappa=0 planner.ecp.prop_boost=1`; the detector
  still runs and logs `ecp_r` / `ecp_w`, which shows where native planning stalls.

## Goal exclusion

Each memory kernel is zero once the squared distance to the stored state exceeds $\rho_j=\beta\,D(m_j,z_g)$.
With $\beta=0.25$ the support reaches only halfway to the goal, so neither the penalty nor its gradient is ever
non-zero at the goal. `_build_mem` computes $\rho_j$ from the memory's goal distance under the current encoder,
so the guarantee holds while AdaJEPA updates the encoder.

## Logged diagnostics

`ECPMPCPlanner` writes `ecp_meta.json` (the resolved ECP settings) at start-up and appends one line per episode
to `ecp_episodes.jsonl` (first trigger, activation step, memory size). For every replan, `per_iter_logs.json`
records `ecp_r` and `ecp_w` once the detector is armed, and `ecp_task`, `ecp_pen` and `ecp_boost` while the
memory or the reweighting acts.
