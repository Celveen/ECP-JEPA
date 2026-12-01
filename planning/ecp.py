"""Execution-Conditioned Planning (ECP) on top of per-sample MPC (frozen or AdaJEPA world model).

All quantities live in the world model's latent space and use the planning objective's own metric:

    D(z, z') = MSE_visual(z, z') + alpha * MSE_proprio(z, z')

Stall detection (from replan `warmup` on, observations only). After each replan, the net latent movement over
the last `window` replans relative to the remaining distance to the goal,

    r = sqrt(D(z_t, z_{t-W}) / D(z_t, z_goal)),

gives the stall weight w = clip((gamma_hi - r) / (gamma_hi - gamma_lo), 0, 1). When w > 0 the current
observation joins the episode memory with weight w. The memory lasts for the episode and is re-encoded at every
replan with the current (possibly adapted) encoder.

Stagnation memory S (kappa > 0). The planning objective becomes J(a) = J_goal(a) + kappa * R(a) with

    R(a) = sum_h c_h sum_j w_j s_j max(0, 1 - D(z_h, m_j) / rho_j)^2 / sum_h c_h,

over the predicted latents z_h (h = 1..H, c_h = base**h), memory latents m_j, amplitude
s_j = D(m_j, z_goal) / (H + 1) and squared radius rho_j = beta * D(m_j, z_goal) (beta < 1, so a kernel never
covers the goal).

Goal reweighting P (prop_boost > 1). A detected stall multiplies the objective's proprioceptive term by
prop_boost for the trigger replan and the next boost_replans replans (renewed by every new trigger).

Activation. first_stall: S and P act from the first detected stall on. loss_gate: they wait until the episode
is stalled and AdaJEPA's one-step error on the newest transition (loss_new_cur, 3-replan running mean) improved
by less than gate_theta (relative) over gate_window replans; stalls detected before that are already stored in
the memory. Every replan before the first intervention is identical to native planning (kappa = 0,
prop_boost = 1): the global RNG is seeded per episode (dropout is active in the AdaJEPA step).

Per replan, per_iter_logs.json gets ecp_r / ecp_w / ecp_mem_n while the detector is armed and
ecp_task / ecp_pen / ecp_boost while S or P acts; ecp_episodes.jsonl gets one line per episode.
"""

import json
from pathlib import Path

import numpy as np
import torch

from utils import move_to_device
from .adajepa_probe import ProbeMPCPlanner

ACTIVATIONS = ("first_stall", "loss_gate")


class ECPMPCPlanner(ProbeMPCPlanner):
    def __init__(self, ecp=None, **kwargs):
        super().__init__(**kwargs)
        e = dict(ecp or {})
        self.kappa = float(e.get("kappa", 2.0))
        self.prop_boost = float(e.get("prop_boost", 10.0))
        self.boost_replans = int(e.get("boost_replans", 2))
        self.warmup = int(e.get("warmup", 10))
        self.window = int(e.get("window", 3))
        self.gamma_lo = float(e.get("gamma_lo", 0.05))
        self.gamma_hi = float(e.get("gamma_hi", 0.15))
        self.beta = float(e.get("beta", 0.25))
        self.alpha = float(e.get("alpha", 1.0))  # must equal objective.alpha
        self.base = float(e.get("base", 2.0))  # must equal objective.base
        self.activation = e.get("activation", "first_stall")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"ecp.activation must be one of {ACTIVATIONS}, got {self.activation!r}")
        self.gate_window = int(e.get("gate_window", 3))
        self.gate_theta = float(e.get("gate_theta", 0.05))
        self.seed = int(e.get("seed", 0))
        self._inner_plan = self.sub_planner.plan
        self.sub_planner.plan = self._sub_plan
        self._inner_objective = self.sub_planner.objective_fn
        self.sub_planner.objective_fn = self._objective
        self._reset()
        Path("ecp_meta.json").write_text(json.dumps({
            "kappa": self.kappa, "prop_boost": self.prop_boost, "boost_replans": self.boost_replans,
            "warmup": self.warmup, "window": self.window, "gamma_lo": self.gamma_lo, "gamma_hi": self.gamma_hi,
            "beta": self.beta, "alpha": self.alpha, "base": self.base, "activation": self.activation,
            "gate_window": self.gate_window, "gate_theta": self.gate_theta, "seed": self.seed,
        }, indent=1))

    def _reset(self):
        self._hist, self._mem_obs, self._mem_w = [], [], []
        self._mem, self._obs_g, self._log = None, None, None
        self._first, self._boost_until = None, None
        self._active, self._active_step, self._loss_new = False, None, {}

    # ------------------------------------------------------------------ episode
    def _plan_single(self, **kw):
        self._reset()
        self._obs_g = {k: np.array(v) for k, v in kw["obs_g_i"].items()}
        self._ep_seed = int(kw["seed_i"][0])
        torch.manual_seed(self.seed * 1_000_003 + self._ep_seed)
        out = super()._plan_single(**kw)
        with Path("ecp_episodes.jsonl").open("a") as f:
            f.write(json.dumps({
                "sample_idx": self._sample_idx, "seed": self._ep_seed, "success": bool(self.is_success[0]),
                "replans": self.iter, "first_trigger": self._first, "activated_at": self._active_step,
                "mem_n": len(self._mem_w), "mem_w_sum": round(float(sum(self._mem_w)), 4),
            }) + "\n")
        return out

    def _task_progress(self):
        """PushObj / PushT log object and pusher distances (inherited); the maze logs its position distance."""
        s = np.asarray(self._last_eval[3][0, -1], dtype=np.float64)
        if len(s) >= 7:
            return super()._task_progress()
        g = np.asarray(self.evaluator.state_g[0], dtype=np.float64)
        return {"dist_pos": float(np.linalg.norm(g[:2] - s[:2])), "state": [round(float(x), 4) for x in s]}

    @torch.no_grad()
    def _encode(self, obs_list):
        """Encode single-frame observations with the current model: visual (N, P*D), proprio (N, Dp)."""
        obs = {k: np.concatenate([o[k] for o in obs_list], axis=0) for k in obs_list[0]}
        z = self.wm.encode_obs(move_to_device(self.preprocessor.transform_obs(obs), self.device))
        return z["visual"][:, 0].flatten(1), z["proprio"][:, 0].flatten(1)

    # ------------------------------------------------------------------ feedback: detection and activation
    def _post_env_feedback(self, taken_actions, e_obses):
        out = super()._post_env_feedback(taken_actions, e_obses)  # AdaJEPA update (probe.mode=grad) first
        rec = self._records[-1]
        if self._log is not None:  # objective and penalty of the plan executed on this replan
            rec.update(self._log)
            self._log = None
        W, nxt = self.window, self.iter + 1
        self._hist = (self._hist + [{k: np.array(v[:, -1:]) for k, v in e_obses.items()}])[-(W + 1):]
        if len(self._hist) > W and self.warmup <= nxt < self.max_iter and not self.is_success[0]:
            zv, zp = self._encode([self._hist[-1], self._hist[0], self._obs_g])  # now, W replans ago, goal
            mv = lambda i, j: float(((zv[i] - zv[j]) ** 2).mean())  # noqa: E731
            mp = lambda i, j: float(((zp[i] - zp[j]) ** 2).mean())  # noqa: E731
            r = ((mv(0, 1) + self.alpha * mp(0, 1)) / max(mv(0, 2) + self.alpha * mp(0, 2), 1e-12)) ** 0.5
            w = min(max((self.gamma_hi - r) / (self.gamma_hi - self.gamma_lo), 0.0), 1.0)
            rec["ecp_r"], rec["ecp_w"] = round(r, 5), round(w, 4)
            if w > 0:
                self._mem_obs.append(self._hist[-1])
                self._mem_w.append(w)
                if self._first is None:
                    self._first = nxt
                if self.prop_boost != 1.0:
                    self._boost_until = nxt + self.boost_replans
            rec["ecp_mem_n"] = len(self._mem_w)
        if not self._active and self._activation_due(rec):
            self._active, self._active_step = True, rec["step"]
            rec["ecp_activated"] = True
        if not self._active:
            self._boost_until = None  # a trigger may have armed the boost; it waits for the activation
        return out

    def _activation_due(self, rec):
        s = rec["step"]
        if rec.get("loss_new_cur") is not None:
            self._loss_new[s] = rec["loss_new_cur"]
        stalled = (rec.get("ecp_w") or 0) > 0
        if self.activation == "first_stall":
            return stalled
        L = self._loss_new
        mean3 = lambda t: float(np.mean([L[u] for u in (t - 2, t - 1, t)])) if all(u in L for u in (t - 2, t - 1, t)) else None  # noqa: E731
        now, then = mean3(s), mean3(s - self.gate_window)
        plateau = now is not None and then is not None and (then - now) / max(then, 1e-12) < self.gate_theta
        return stalled and plateau

    # ------------------------------------------------------------------ planning
    def _build_mem(self):
        """Encode the stall memory with the current model for this replan's penalty (None: penalty off)."""
        self._mem = None
        if self._active and self._mem_w and self.kappa > 0:
            zv, zp = self._encode(self._mem_obs + [self._obs_g])
            mv, mp, gv, gp = zv[:-1], zp[:-1], zv[-1:], zp[-1:]
            d_goal = ((mv - gv) ** 2).mean(1) + self.alpha * ((mp - gp) ** 2).mean(1)
            self._mem = {"v": mv, "p": mp, "w": torch.tensor(self._mem_w, device=self.device, dtype=zp.dtype),
                         "goal": d_goal, "rho": self.beta * d_goal}

    def _boosting(self):
        return self._boost_until is not None and self.iter <= self._boost_until

    def _sub_plan(self, obs_0, obs_g, actions=None, step=None):
        self._build_mem()
        acts, lens = self._inner_plan(obs_0=obs_0, obs_g=obs_g, actions=actions, step=step)
        if self._mem is not None:
            with torch.no_grad():
                z_g = self.wm.encode_obs(move_to_device(self.preprocessor.transform_obs(obs_g), self.device))
                z, _ = self.wm.rollout(obs_0=move_to_device(self.preprocessor.transform_obs(obs_0), self.device),
                                       act=acts.to(self.device))
                task = self._inner_objective(z, z_g, step=step)
                pen = self.kappa * self._penalty(z)
            self._log = {"ecp_task": round(float(task[0]), 6), "ecp_pen": round(float(pen[0]), 6),
                         "ecp_boost": self._boosting()}
        return acts, lens

    def _objective(self, z_obs_pred, z_obs_tgt, step=None):
        if self._boosting():
            s = self.prop_boost ** 0.5
            loss = self._inner_objective({**z_obs_pred, "proprio": z_obs_pred["proprio"] * s},
                                         {**z_obs_tgt, "proprio": z_obs_tgt["proprio"] * s}, step=step)
        else:
            loss = self._inner_objective(z_obs_pred, z_obs_tgt, step=step)
        if self._mem is None:
            return loss
        return loss + self.kappa * self._penalty(z_obs_pred)

    def _penalty(self, z):
        """R(a) of the module docstring for predicted latents z (dict, (B, T, ...)); returns (B,)."""
        m = self._mem
        prop = z["proprio"][:, 1:].flatten(2)  # (B, H, Dp): predicted frames only
        vis = z["visual"][:, 1:].flatten(2)
        d = ((vis[:, :, None] - m["v"][None, None]) ** 2).mean(-1) + \
            self.alpha * ((prop[:, :, None] - m["p"][None, None]) ** 2).mean(-1)  # (B, H, M)
        H = prop.shape[1]
        k = torch.clamp(1 - d / m["rho"].clamp_min(1e-12), min=0) ** 2 * (m["w"] * m["goal"] / (H + 1))
        c = self.base ** torch.arange(1, H + 1, device=d.device, dtype=d.dtype)
        return (k.sum(-1) * c).sum(-1) / c.sum()
