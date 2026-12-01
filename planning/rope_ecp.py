"""ECP for deformable rope manipulation with a frozen DINO-WM and a CEM sub-planner.

Each action is one complete push. The planner optimizes a chunk of `chunk_size` pushes, executes them one at a
time in the live simulator, observes after every push and stops as soon as the Chamfer distance (CD) to the goal
particles falls below `success_cd`, or after `max_iter` pushes. A new chunk is optimized (from scratch) every
`chunk_size` pushes; the scene is restored from the observed particle state only at chunk boundaries.

Stall detection uses observations only: after every push (from `warmup_pushes` on), the net latent movement over
the last `window_pushes` pushes relative to the remaining latent distance to the goal,
r = sqrt(D(z_t, z_{t-W}) / D(z_t, z_goal)), gives w = clip((gamma_hi - r) / (gamma_hi - gamma_lo), 0, 1). A
stalled observation (w > 0) joins the episode memory; with strength=fixed its weight is 1. Memory adds

    kappa * sum_h c_h sum_j w_j D(m_j, z_goal) max(0, 1 - D(z_h, m_j) / rho_j)^2 / sum_h c_h,
    rho_j = beta * D(m_j, z_goal),

to the native terminal objective of every CEM candidate (c_h = base**h over the predicted pushes). Particle
states are used only to evaluate success, never by the detector or the objective. kappa = 0 is native planning.
"""

import json
from pathlib import Path

import numpy as np
import torch
from einops import repeat
from scipy.spatial import cKDTree
from tqdm import tqdm

from planning.cem import CEMPlanner
from planning.mpc import MPCPlanner
from utils import move_to_device


def chamfer_particles(current, goal):
    """The environment's symmetric mean Euclidean CD between two particle sets."""
    current = np.asarray(current).reshape(-1, 4)[:, :3]
    goal = np.asarray(goal).reshape(-1, 4)[:, :3]
    return float(cKDTree(goal).query(current)[0].mean() + cKDTree(current).query(goal)[0].mean())


def mean_square_distances(predictions, memories):
    """MSE between (candidates, horizon, features) and (memories, features) without materializing the product."""
    dim = predictions.shape[-1]
    distance = (predictions.square().mean(-1, keepdim=True)
                + memories.square().mean(-1)[None, None, :]
                - 2 * torch.matmul(predictions, memories.T) / dim)
    return distance.clamp_min(0)


def stall_penalty(predicted, memory, alpha=1.0, base=2.0):
    visual = predicted["visual"][:, 1:].flatten(2)  # predicted pushes only (frame 0 is the observation)
    proprio = predicted["proprio"][:, 1:].flatten(2)
    distance = (mean_square_distances(visual, memory["visual"])
                + alpha * mean_square_distances(proprio, memory["proprio"]))
    kernels = (1 - distance / memory["rho"].clamp_min(1e-12)).clamp_min(0).square()
    per_frame = (kernels * memory["weight"] * memory["goal_distance"]).sum(-1)
    coefficients = base ** torch.arange(1, visual.shape[1] + 1, device=visual.device, dtype=visual.dtype)
    # The native rope objective is terminal, so the memory amplitude is not divided by H + 1.
    return (per_frame * coefficients).sum(-1) / coefficients.sum()


class ContextCEMPlanner(CEMPlanner):
    """CEM that plans one trajectory at a time and exposes its index to the objective (episode memories)."""

    active_trajectory = None
    finished_mask = None
    logging_prefix = "plan"

    def plan(self, obs_0, obs_g, actions=None, step=None):
        trans_obs_0 = move_to_device(self.preprocessor.transform_obs(obs_0), self.device)
        trans_obs_g = move_to_device(self.preprocessor.transform_obs(obs_g), self.device)
        with torch.no_grad():
            z_obs_g = self.wm.encode_obs(trans_obs_g)
        mu, sigma = self.init_mu_sigma(obs_0, actions)
        mu, sigma = mu.to(self.device), sigma.to(self.device)
        finished = self.finished_mask if self.finished_mask is not None else np.zeros(mu.shape[0], bool)
        for iteration in tqdm(range(self.opt_steps)):
            losses = []
            for trajectory in range(mu.shape[0]):
                if finished[trajectory]:
                    # keep the random stream of the other trajectories unchanged
                    torch.randn(self.num_samples, self.horizon, self.action_dim)
                    continue
                self.active_trajectory = trajectory
                current = {k: repeat(v[trajectory].unsqueeze(0), "1 ... -> n ...", n=self.num_samples)
                           for k, v in trans_obs_0.items()}
                goal = {k: repeat(v[trajectory].unsqueeze(0), "1 ... -> n ...", n=self.num_samples)
                        for k, v in z_obs_g.items()}
                sampled = (torch.randn(self.num_samples, self.horizon, self.action_dim).to(self.device)
                           * sigma[trajectory] + mu[trajectory])
                sampled[0] = mu[trajectory]
                with torch.no_grad():
                    predicted, _ = self.wm.rollout(obs_0=current, act=sampled)
                    loss = self.objective_fn(predicted, goal, step=step)
                elite = torch.argsort(loss)[: self.topk]
                losses.append(loss[elite[0]].item())
                mu[trajectory] = sampled[elite].mean(dim=0)
                sigma[trajectory] = sampled[elite].std(dim=0)
            self.wandb_run.log({f"{self.logging_prefix}/loss": np.mean(losses), "step": iteration + 1})
        self.active_trajectory = None
        return mu, np.full(mu.shape[0], np.inf)


class RopeECPPlanner(MPCPlanner):
    def __init__(self, ecp=None, success_cd=0.3, chunk_size=3, episode_seed=1, planning_seed=99, **kwargs):
        super().__init__(**kwargs)
        e = dict(ecp or {})
        self.kappa = float(e.get("kappa", 2.0))
        self.window = int(e.get("window_pushes", 3))
        self.warmup = int(e.get("warmup_pushes", 5))
        self.gamma_lo = float(e.get("gamma_lo", 0.05))
        self.gamma_hi = float(e.get("gamma_hi", 0.15))
        self.beta = float(e.get("beta", 0.25))
        self.alpha = float(e.get("alpha", 1.0))
        self.base = float(e.get("base", 2.0))
        self.strength = e.get("strength", "fixed")  # fixed: unit memory weights; dynamic: the stall weight w
        if self.strength not in ("fixed", "dynamic"):
            raise ValueError("ecp.strength must be fixed or dynamic")
        self.success_cd = float(success_cd)
        self.chunk_size = int(chunk_size)
        self.planning_seed = int(planning_seed)
        if self.resim_from_start or self.evaluator.frameskip != 1 or self.n_taken_actions != 1:
            raise ValueError("RopeECPPlanner needs resim_from_start=false, frameskip 1 and n_taken_actions 1")
        if not isinstance(self.sub_planner, ContextCEMPlanner):
            raise TypeError("RopeECPPlanner needs planning.rope_ecp.ContextCEMPlanner as its sub-planner")
        self.evaluator.seed = [int(episode_seed)]
        self.native_objective = self.sub_planner.objective_fn
        self.sub_planner.objective_fn = self._objective
        self._optimize = self.sub_planner.plan
        self.sub_planner.plan = self._query_chunk

    @torch.no_grad()
    def _encode(self, observations):
        z = self.wm.encode_obs(move_to_device(self.preprocessor.transform_obs(observations), self.device))
        return {k: v.flatten(2).detach() for k, v in z.items()}

    # ------------------------------------------------------------------ episode loop
    def plan(self, obs_0, obs_g, actions=None):
        self.wm.eval()
        self.wm.requires_grad_(False)
        n = obs_0["visual"].shape[0]
        self.memories = [[] for _ in range(n)]
        self.first_intervention = [None] * n
        self.records, self.cd_by_push = [], []
        self.goal_latents = self._encode(obs_g)
        original_rollout = self.env.rollout
        self.env.rollout = self._chunk_rollout
        try:
            result = self._plan_pushes(obs_0, obs_g)
        finally:
            self.env.rollout = original_rollout
        np.savez_compressed(
            "rope_metrics.npz",
            initial_cd=self.initial_cd,
            cd_by_push=np.stack(self.cd_by_push, axis=1) if self.cd_by_push else np.empty((n, 0)),
            final_cd=self.cd_by_push[-1] if self.cd_by_push else self.initial_cd,
            successes=self.is_success, pushes=self.push_counts,
            first_intervention=np.asarray([-1 if x is None else x for x in self.first_intervention]))
        Path("ecp_records.json").write_text(json.dumps(self.records, indent=1) + "\n")
        return result

    def _plan_pushes(self, obs_0, obs_g):
        n = len(obs_0["visual"])
        if n != 1:
            raise ValueError("Each run plans exactly one rope episode in its own live simulator (n_evals=1)")
        torch.manual_seed(self.planning_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.planning_seed)
        initial_obs, initial_states = self.evaluator.get_init_cond()
        self.initial_cd = np.asarray([chamfer_particles(s, g) for s, g in zip(initial_states, self.evaluator.state_g)])
        self.is_success = self.initial_cd < self.success_cd
        self.action_len = np.where(self.is_success, 0.0, np.inf)
        self.push_counts = np.zeros(n, dtype=int)
        self.iter, planned = 0, []
        self.execution_obs, self.execution_states = None, None
        current_obs, memo = obs_0, None
        final_logs = {"mean_chamfer_distance": float(self.initial_cd.mean())}
        while not self.is_success.all() and self.iter < self.max_iter:
            active = ~self.is_success.copy()
            self.sub_planner.finished_mask = self.is_success.copy()
            self.sub_planner.logging_prefix = f"plan_{self.iter}"
            proposed, _ = self.sub_planner.plan(current_obs, obs_g, actions=memo, step=self.iter)
            taken = proposed.detach()[:, :1].clone()
            taken[torch.as_tensor(~active, device=taken.device)] = 0
            memo = proposed.detach()[:, 1:] if self.reuse_actions else None
            planned.append(taken)
            logs, _, observed, states = self.evaluator.eval_actions(taken, None, filename=f"plan{self.iter}",
                                                                    save_video=False)
            if self.iter:
                observed = {k: np.concatenate([self.execution_obs[k], v[:, 1:]], axis=1) for k, v in observed.items()}
                states = np.concatenate([self.execution_states, states[:, 1:]], axis=1)
            self.execution_obs, self.execution_states = observed, states
            cd = np.asarray([chamfer_particles(s, g) for s, g in zip(states[:, -1], self.evaluator.state_g)])
            self.cd_by_push.append(cd)
            self.push_counts += active
            new_success = active & (cd < self.success_cd)
            self.is_success |= new_success
            self.action_len[new_success] = self.push_counts[new_success]
            logs["success_rate"] = float(self.is_success.mean())
            final_logs = dict(logs)
            self._post_env_feedback(taken, observed)
            self.records[-1].update(cd=cd.tolist(), success=self.is_success.tolist(), pushes=self.push_counts.tolist())
            self.dump_logs({**logs, "step": self.iter + 1})
            current_obs = {k: v[:, -1:] for k, v in observed.items()}
            self.evaluator.assign_init_cond(obs_0=current_obs, state_0=states[:, -1])
            self.iter += 1
        self.evaluator.assign_init_cond(obs_0=initial_obs, state_0=initial_states)
        final_logs["success_rate"] = float(self.is_success.mean())
        self.final_eval = (final_logs, self.is_success.copy())
        actions = torch.cat(planned, dim=1) if planned else torch.empty((n, 0, self.action_dim), device=self.device)
        return actions, self.action_len

    def _query_chunk(self, obs_0, obs_g, actions=None, step=None):
        """Optimize a new chunk at chunk boundaries; otherwise execute the next push of the current chunk."""
        if step % self.chunk_size:
            return actions, np.full(1, np.inf)
        proposed, lengths = self._optimize(obs_0, obs_g, actions=None, step=step)
        if self.kappa > 0 and self.memories[0] and self.first_intervention[0] is None:
            self.first_intervention[0] = step
        return proposed, lengths

    def _chunk_rollout(self, seeds, initial_states, actions):
        """Keep the live simulator (particle velocities included) within a chunk; restore only at its start."""
        current_obs, _ = self.evaluator.get_init_cond()
        env = self.env.envs[0]
        if self.iter % self.chunk_size == 0:
            before, _ = env.prepare(seeds[0], initial_states[0])
        else:
            before = {k: v[0, -1] for k, v in current_obs.items()}
        after, _, _, info = env.step_multiple(actions[0])
        obs = {k: np.concatenate([before[k][None], after[k]], axis=0)[None] for k in before}
        initial = np.asarray(initial_states[0]).reshape(info["state"].shape[1:])
        states = np.concatenate([initial[None], info["state"]], axis=0)[None]
        return obs, states

    # ------------------------------------------------------------------ ECP
    def _objective(self, predicted, goal, step=None):
        native = self.native_objective(predicted, goal, step=step)
        if self.kappa == 0:
            return native
        entries = self.memories[self.sub_planner.active_trajectory]
        if not entries:
            return native
        memory = {k: torch.stack([m[k] for m in entries]) for k in entries[0]}
        return native + self.kappa * stall_penalty(predicted, memory, self.alpha, self.base)

    @torch.no_grad()
    def _post_env_feedback(self, taken_actions, e_obses):
        pushes = e_obses["visual"].shape[1] - 1
        record = {"push": pushes}
        if pushes >= max(self.warmup, self.window) and self.iter + 1 < self.max_iter:
            z = self._encode({k: v[:, [pushes - self.window, pushes]] for k, v in e_obses.items()})
            visual, proprio = z["visual"], z["proprio"]
            goal_v, goal_p = self.goal_latents["visual"][:, 0], self.goal_latents["proprio"][:, 0]
            movement = ((visual[:, 1] - visual[:, 0]).square().mean(-1)
                        + self.alpha * (proprio[:, 1] - proprio[:, 0]).square().mean(-1))
            remaining = ((visual[:, 1] - goal_v).square().mean(-1)
                         + self.alpha * (proprio[:, 1] - goal_p).square().mean(-1))
            rate = (movement / remaining.clamp_min(1e-12)).sqrt()
            weights = ((self.gamma_hi - rate) / (self.gamma_hi - self.gamma_lo)).clamp(0, 1)
            weights[torch.as_tensor(self.is_success, device=weights.device)] = 0
            for i in range(len(self.memories)):
                if weights[i].item() > 0:
                    weight = torch.ones_like(weights[i]) if self.strength == "fixed" else weights[i]
                    self.memories[i].append({"visual": visual[i, 1], "proprio": proprio[i, 1], "weight": weight,
                                             "goal_distance": remaining[i], "rho": self.beta * remaining[i]})
            record.update(movement_ratio=rate.cpu().tolist(), stall_weight=weights.cpu().tolist(),
                          memory_count=[len(m) for m in self.memories])
        self.records.append(record)
        return None
