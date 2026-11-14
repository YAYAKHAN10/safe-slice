"""Train all learned allocators (10 seeds each, see common.ALGOS) and the SafeSlice-like cost model.

    python train.py                       # everything, in parallel
    python train.py --algo ppo_cvar --seed 0 --updates 600
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

from safeslice.baselines import train_cost_model
from safeslice.common import ALGOS, RUNS, SEEDS, build_safety, load_splits
from safeslice.env import EnvConfig
from safeslice.ppo import Policy, train


def run_one(algo: str, seed: int, updates: int) -> str:
    splits = load_splits()
    cfg = EnvConfig()
    pc = replace(ALGOS[algo], seed=seed, updates=updates)
    out = RUNS / algo / f"seed{seed}"
    path = train(splits["train"], cfg, pc, out, log_every=25)
    if algo == "safeslice_ppo":
        train_cost_model(Policy.load(path), splits["train"], cfg, out / "cost_model.pt", seed=seed)
    return f"{algo} seed{seed} -> {path}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="all", help="all, or comma-separated names from common.ALGOS")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--updates", type=int, default=600)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--cost-only", action="store_true", help="only (re)fit the SafeSlice-like cost models")
    a = ap.parse_args()
    if a.cost_only:
        splits = load_splits()
        for s in SEEDS if a.seed is None else [a.seed]:
            out = RUNS / "safeslice_ppo" / f"seed{s}"
            train_cost_model(Policy.load(out / "model.pt"), splits["train"], EnvConfig(), out / "cost_model.pt", seed=s)
        return
    algos = list(ALGOS) if a.algo == "all" else a.algo.split(",")
    seeds = SEEDS if a.seed is None else [a.seed]

    # Calibrate and record the safety components (train/val only).
    splits = load_splits()
    fc, ver, det = build_safety(splits, EnvConfig())
    RUNS.mkdir(exist_ok=True)
    (RUNS / "safety_calibration.json").write_text(json.dumps(
        {"forecaster": fc.state(), "detector_h": det.h, "detector_delta": det.delta}, indent=1))

    jobs = [(al, s) for al in algos for s in seeds]
    if len(jobs) == 1:
        print(run_one(*jobs[0], a.updates))
        return
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(run_one, al, s, a.updates) for al, s in jobs]
        for f in as_completed(futs):
            print(f.result(), flush=True)


if __name__ == "__main__":
    main()
