"""Run one method on every chunk of a PushObj / PushT target set (scripts/build_targets.py).

    --base    frozen (probe.mode=none) | adajepa (within-episode update)
    --method  native (kappa 0, no goal reweighting) | ecp

Native and ECP runs of the same base plan identical actions until the first ECP intervention (the global RNG is
seeded per episode). Chunks run in parallel, one at a time per entry of --gpus (an id may repeat); finished chunks
are skipped, so re-running a command resumes. Output: <root>/<base>_<method>/<chunk>/ (logs.json holds
final_eval/success_rate; final_eval_results.npz the per-episode successes).

    python scripts/run_targets.py --targets data/targets/pushobj --ckpt checkpoints/pushobj_bias_16k_e3_seed0 \
        --epoch 3 --base adajepa --method ecp --gpus 0,1,2,3
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASES = {"frozen": ["planner.probe.mode=none"], "adajepa": ["planner.probe.mode=grad"]}
METHODS = {"native": ["planner.ecp.kappa=0", "planner.ecp.prop_boost=1"], "ecp": []}


def finished(out):
    logs = out / "logs.json"
    return (out / "final_eval_results.npz").exists() and logs.exists() and "final_eval/success_rate" in logs.read_text()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", required=True, help="target-set directory with manifest.json")
    ap.add_argument("--ckpt", required=True, help="checkpoint dir (hydra.yaml + checkpoints/model_<epoch>.pth)")
    ap.add_argument("--epoch", default="latest")
    ap.add_argument("--base", choices=list(BASES), required=True)
    ap.add_argument("--method", choices=list(METHODS), required=True)
    ap.add_argument("--config", default="ecp_pushobj")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--gpus", type=lambda s: s.split(","), default=["0"])
    ap.add_argument("--root", default=None, help="output root (default eval_outputs/<target set>)")
    ap.add_argument("--max-episodes", type=int, default=0, help="cap targets per chunk (smoke tests)")
    ap.add_argument("--extra", nargs="*", default=[], help="extra Hydra overrides (thresholds, visual shift, CEM)")
    a = ap.parse_args()

    targets = (ROOT / a.targets).resolve()
    blocks = json.loads((targets / "manifest.json").read_text())["blocks"]
    root = Path(a.root or ROOT / "eval_outputs" / targets.name) / f"{a.base}_{a.method}"
    jobs, failed = queue.Queue(), []
    for b in blocks:
        out = root / b["chunk"]
        if not finished(out):
            jobs.put((b, out))

    def worker(gpu):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "WANDB_MODE": "offline", "OMP_NUM_THREADS": "2",
               "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "2", "SDL_VIDEODRIVER": "dummy"}
        while True:
            try:
                b, out = jobs.get_nowait()
            except queue.Empty:
                return
            n = min(b["n"], a.max_episodes) if a.max_episodes else b["n"]
            cmd = [sys.executable, str(ROOT / "plan.py"), "--config-name", a.config,
                   f"ckpt_base_path={Path(a.ckpt).resolve()}", f"model_epoch={a.epoch}",
                   f"eval_data_path={targets / (b['chunk'] + '.pkl')}", f"n_evals={n}", f"seed={a.seed}",
                   f"hydra.run.dir={out}"] + BASES[a.base] + METHODS[a.method] + a.extra
            out.mkdir(parents=True, exist_ok=True)
            print(f"START {out} GPU={gpu}", flush=True)
            with (out / "console.log").open("w") as fh:
                rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT)
            ok = rc == 0 and finished(out)
            print(f"{'DONE' if ok else 'FAIL'} {out}", flush=True)
            if not ok:
                failed.append(b["chunk"])

    threads = [threading.Thread(target=worker, args=(g,)) for g in a.gpus]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        sys.exit(f"failed chunks: {failed}")
    print(f"all chunks finished: {root}")


if __name__ == "__main__":
    main()
