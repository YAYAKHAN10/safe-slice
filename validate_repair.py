"""Decision D1 (ANALYSIS_PLAN_v2.md): risk-optimal repair vs "defer" for infeasible states, VALIDATION only.

    python validate_repair.py            # all 10 seeds
    python validate_repair.py --seeds 0  # quick check
    python validate_repair.py --amend    # amendment v2.1: 16 variants (H, theta shift, beta, rho), all seeds

Full Safe-Slice (frozen v1 operating point: CVaR-PPO kappa = 0.06 / 0.035, ACI alpha = 0.03,
gamma = 0.05, rule planner) with the verifier's infeasible rule = "defer" (v1) or RiskRepair with
proximal weight rho in {0, 0.1, 1}. Cases: plain validation days, validation + surges (seed 7) and
validation + volatility (lognormal sigma 0.3, seed 7) - the same cases as v1's M5b decision.

Rule (fixed in ANALYSIS_PLAN_v2.md before running): a repair variant passes iff, averaged over seeds,
CVaR95 is lower than "defer" under BOTH surge and volatility, the plain-validation violation rate
rises by <= 1 point and mean reward falls by <= 0.01 (in every case). Among passing variants, the one
with the lowest surge CVaR95 is adopted. If none passes, "defer" stays.

Also reported (information only, not part of the rule): the heuristic m = 1 with shrink vs with the
repair. Writes results/repair_validation.csv.
"""
from __future__ import annotations

import argparse
import copy
import itertools
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from safeslice.agent import RulePlanner, SafeSliceAgent
from safeslice.baselines import PriorityHeuristic
from safeslice.common import RESULTS, RUNS, SEEDS, build_safety, env_config, load_splits
from safeslice.ppo import Policy
from safeslice.runner import cvar, make_surge, rollout
from safeslice.safety import RiskRepair

PROX = [0.0, 0.1, 1.0]
# amendment v2.1 (ANALYSIS_PLAN_v2.md): fixed before running
AMEND = [dict(horizon=H, shift=sh, beta=b, prox=r)
         for H, sh, b, r in itertools.product([1, 3], [True, False], [0.95, 0.0], [0.0, 1.0])]


def amend_name(v: dict) -> str:
    return f"H={v['horizon']} {'shift' if v['shift'] else 'noshift'} beta={v['beta']:g} rho={v['prox']:g}"


def _cases(S):
    val = S["val"]
    volatile = val * np.random.default_rng(7).lognormal(0, 0.3, val.shape)
    return [("val", val, None), ("val + surge", val, make_surge(len(val), seed=7)), ("val + volatility", volatile, None)]


def amend_seed(seed: int) -> list[dict]:
    S = load_splits()
    cfg = env_config(S)
    _, ver, det = build_safety(S, cfg)
    pair = {k: Policy.load(RUNS / a_ / f"seed{seed}" / "model.pt", cfg.B)
            for k, a_ in [("nominal", "ppo_cvar"), ("conservative", "ppo_cvar_cons")]}
    rows = []
    for mode, rep in [("defer", None)] + [(amend_name(v), RiskRepair(cfg, **v)) for v in AMEND]:
        for name, d, surge in _cases(S):
            t0 = time.time()
            agent = SafeSliceAgent(pair, copy.deepcopy(ver), copy.deepcopy(det), RulePlanner(), repair=rep)
            r = rollout(agent, d, cfg, surge=surge)
            rows.append({"seed": seed, "mode": mode, "case": name, **metrics(r), "wall_s": time.time() - t0})
    print(f"seed {seed} done", flush=True)
    return rows


def decide(df: pd.DataFrame, variants: list[str], cases: list[str]) -> str:
    m = df[df.seed >= 0].groupby(["mode", "case"])[["viol_rate", "cvar95", "cvar99", "reward"]].mean().unstack("case")
    pd.set_option("display.width", 220)
    print(m.round(4).to_string())
    base, passing = m.loc["defer"], []
    for mode in variants:
        v = m.loc[mode]
        ok = (v[("cvar95", "val + surge")] < base[("cvar95", "val + surge")]
              and v[("cvar95", "val + volatility")] < base[("cvar95", "val + volatility")]
              and v[("viol_rate", "val")] <= base[("viol_rate", "val")] + 0.01
              and all(v[("reward", c)] >= base[("reward", c)] - 0.01 for c in cases))
        print(f"{mode}: {'PASS' if ok else 'fail'}")
        if ok:
            passing.append((v[("cvar95", "val + surge")], mode))
    return min(passing)[1] if passing else "keep defer"


def amend(workers: int):
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(amend_seed, SEEDS) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "repair_validation_v21.csv", index=False)
    print("v2.1 decision:", decide(df, [amend_name(v) for v in AMEND], ["val", "val + surge", "val + volatility"]))


def metrics(r) -> dict:
    return {"viol_rate": r["viol"].any(2).mean(), "cvar95": cvar(r["cost"]), "cvar99": cvar(r["cost"], 0.99),
            "reward": r["reward"].mean(), "max_cost": float(np.max(r["cost"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=None, help="comma-separated (default: all 10)")
    ap.add_argument("--amend", action="store_true", help="amendment v2.1 grid")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    if a.amend:
        return amend(a.workers)
    seeds = SEEDS if a.seeds is None else [int(s) for s in a.seeds.split(",")]
    S = load_splits()
    cfg = env_config(S)
    fc, ver, det = build_safety(S, cfg)
    val = S["val"]
    volatile = val * np.random.default_rng(7).lognormal(0, 0.3, val.shape)
    cases = [("val", val, None), ("val + surge", val, make_surge(len(val), seed=7)), ("val + volatility", volatile, None)]
    modes = [("defer", None)] + [(f"repair (rho={p:g})", RiskRepair(cfg, prox=p)) for p in PROX]
    rows = []
    for name, d, surge in cases:            # information only: heuristic without / with the repair
        for mode, rep in [("heuristic m=1 (shrink)", None), ("heuristic m=1 + repair", RiskRepair(cfg))]:
            t0 = time.time()
            r = rollout(PriorityHeuristic(copy.deepcopy(ver), 1.0, repair=rep), d, cfg, surge=surge)
            rows.append({"seed": -1, "mode": mode, "case": name, **metrics(r), "wall_s": time.time() - t0})
            print(rows[-1], flush=True)
    for seed in seeds:
        pair = {k: Policy.load(RUNS / a_ / f"seed{seed}" / "model.pt", cfg.B)
                for k, a_ in [("nominal", "ppo_cvar"), ("conservative", "ppo_cvar_cons")]}
        for mode, rep in modes:
            for name, d, surge in cases:
                t0 = time.time()
                agent = SafeSliceAgent(pair, copy.deepcopy(ver), copy.deepcopy(det), RulePlanner(), repair=rep)
                r = rollout(agent, d, cfg, surge=surge)
                rows.append({"seed": seed, "mode": mode, "case": name, **metrics(r), "wall_s": time.time() - t0})
                print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "repair_validation.csv", index=False)   # checkpoint per seed

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "repair_validation.csv", index=False)
    pd.set_option("display.width", 220)
    m = df[df.seed >= 0].groupby(["mode", "case"])[["viol_rate", "cvar95", "cvar99", "reward"]].mean().unstack("case")
    print(m.round(4).to_string())
    print(df[df.seed < 0].pivot_table(index="mode", columns="case", values=["viol_rate", "cvar95", "reward"]).round(4))
    base = m.loc["defer"]
    passing = []
    for mode, _ in modes[1:]:
        v = m.loc[mode]
        ok = (v[("cvar95", "val + surge")] < base[("cvar95", "val + surge")]
              and v[("cvar95", "val + volatility")] < base[("cvar95", "val + volatility")]
              and v[("viol_rate", "val")] <= base[("viol_rate", "val")] + 0.01
              and all(v[("reward", c)] >= base[("reward", c)] - 0.01 for c, _, _ in cases))
        print(f"{mode}: {'PASS' if ok else 'fail'}")
        if ok:
            passing.append((v[("cvar95", "val + surge")], mode))
    if len(seeds) < len(SEEDS):
        print(f"(only seeds {seeds}: not the decision run)")
    print("D1 decision:", min(passing)[1] if passing else "keep defer")


if __name__ == "__main__":
    main()
