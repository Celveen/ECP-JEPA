"""Rope manipulation with a frozen DINO-WM: draw the targets, then run native planning or ECP on every target.

targets   Draw 10 targets per chunk k from the rope validation trajectories: a start state and the goal that the
          dataset's next 5 pushes produce from it, replayed in PyFleX (goal_source=dset, seed 99 + k). Needs the
          rope dataset under $DATASET_DIR/deformable/rope.
run       Plan every target of the given chunks under each base seed. Each target runs in its own process (one live
          simulator), with environment seed seed * g + 1 and planning seed seed + g for global target g = 10 k + i.

    python scripts/run_rope.py targets --ckpt /abs/rope_ckpt --chunks 1 2 --gpu 0
    python scripts/run_rope.py run --ckpt /abs/rope_ckpt --method ecp --seeds 99 100 101 --gpus 0,1,2,3
    python scripts/run_rope.py run --ckpt /abs/rope_ckpt --method native --seeds 99 100 101 --gpus 0,1,2,3

Output: <root>/<method>/seed<s>/target_<g>/ (rope_metrics.npz: initial and per-push Chamfer distance, success,
pushes). The run command prints the mean final Chamfer distance and the success rate of the finished targets.
"""
import argparse
import os
import pickle
import queue
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"native": ["planner.ecp.kappa=0"], "ecp": []}


def environment(gpu):
    return {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "EGL_GPU": str(gpu), "SDL_VIDEODRIVER": "dummy",
            "WANDB_MODE": "offline", "OMP_NUM_THREADS": "4"}


def make_targets(a):
    out = ROOT / a.target_dir
    out.mkdir(parents=True, exist_ok=True)
    for k in a.chunks:
        run_dir = out / f"gen_chunk_{k}"
        cmd = [sys.executable, str(ROOT / "plan.py"), "--config-name", "ecp_rope", f"ckpt_base_path={a.ckpt}",
               "goal_source=dset", "n_evals=10", f"seed={99 + k}", "~action_stats",
               "planner._target_=planning.mpc.MPCPlanner", "~planner.ecp", "~planner.chunk_size",
               "~planner.success_cd", "~planner.episode_seed", "~planner.planning_seed",
               "planner.max_iter=1", "planner.sub_planner.target=planning.cem.CEMPlanner",
               "planner.sub_planner.opt_steps=1", "planner.sub_planner.num_samples=30",
               "planner.sub_planner.topk=5", f"hydra.run.dir={run_dir}"]
        subprocess.check_call(cmd, cwd=ROOT, env=environment(a.gpu))
        shutil.copy(run_dir / "plan_targets.pkl", out / f"chunk_{k}.pkl")
        print(f"wrote {out / f'chunk_{k}.pkl'}", flush=True)


def single_target(src, index, dst):
    """One target of a chunk file, in the same format."""
    with open(src, "rb") as f:
        t = pickle.load(f)
    for key in ("obs_0", "obs_g"):
        t[key] = {name: value[index:index + 1] for name, value in t[key].items()}
    for key in ("state_0", "state_g", "gt_actions"):
        if t.get(key) is not None:
            t[key] = t[key][index:index + 1]
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        pickle.dump(t, f)


def run(a):
    root = Path(a.root or ROOT / "eval_outputs/rope") / a.method
    jobs = queue.Queue()
    for seed in a.seeds:
        for k in a.chunks:
            for i in range(10):
                g = 10 * k + i
                out = root / f"seed{seed}" / f"target_{g:02d}"
                if not (out / "rope_metrics.npz").exists():
                    jobs.put((seed, k, i, g, out))
    failed = []

    def worker(gpu):
        while True:
            try:
                seed, k, i, g, out = jobs.get_nowait()
            except queue.Empty:
                return
            target = out / "target.pkl"
            single_target(ROOT / a.target_dir / f"chunk_{k}.pkl", i, target)
            cmd = [sys.executable, str(ROOT / "plan.py"), "--config-name", "ecp_rope", f"ckpt_base_path={a.ckpt}",
                   f"goal_file_path={target}", f"seed={seed}", f"planner.episode_seed={seed * g + 1}",
                   f"planner.planning_seed={seed + g}", f"planner.max_iter={a.max_pushes}",
                   f"hydra.run.dir={out}"] + METHODS[a.method] + a.extra
            print(f"START {out} GPU={gpu}", flush=True)
            with (out / "console.log").open("w") as fh:
                rc = subprocess.call(cmd, cwd=ROOT, env=environment(gpu), stdout=fh, stderr=subprocess.STDOUT)
            ok = rc == 0 and (out / "rope_metrics.npz").exists()
            print(f"{'DONE' if ok else 'FAIL'} {out}", flush=True)
            if not ok:
                failed.append(str(out))

    threads = [threading.Thread(target=worker, args=(g,)) for g in a.gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    cd, success = [], []
    for f in sorted(root.glob("seed*/target_*/rope_metrics.npz")):
        with np.load(f) as m:
            cd.append(float(m["final_cd"][0]))
            success.append(bool(m["successes"][0]))
    if cd:
        print(f"{a.method}: {len(cd)} targets, mean final CD {np.mean(cd):.4f}, success {np.mean(success):.3f}")
    if failed:
        sys.exit(f"failed: {failed}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("targets", "run"):
        p = sub.add_parser(name)
        p.add_argument("--ckpt", required=True, help="absolute path of the rope DINO-WM checkpoint dir")
        p.add_argument("--chunks", type=int, nargs="+", default=[1, 2], help="target chunks (seed 99 + k)")
        p.add_argument("--target-dir", default="data/rope_targets")
    sub.choices["targets"].add_argument("--gpu", default="0")
    r = sub.choices["run"]
    r.add_argument("--method", choices=list(METHODS), required=True)
    r.add_argument("--seeds", type=int, nargs="+", default=[99, 100, 101])
    r.add_argument("--max-pushes", type=int, default=20)
    r.add_argument("--gpus", type=lambda s: s.split(","), default=["0"])
    r.add_argument("--root", default=None, help="output root (default eval_outputs/rope)")
    r.add_argument("--extra", nargs="*", default=[], help="extra Hydra overrides")
    a = ap.parse_args()
    make_targets(a) if a.command == "targets" else run(a)


if __name__ == "__main__":
    main()
