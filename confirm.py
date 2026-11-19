"""Confirmatory evaluation (journal v2, ANALYSIS_PLAN_v2.md §5–6). Frozen before the sealed data was opened.

    python confirm.py run --dry-run [--quick]      # pipeline test on DEVELOPMENT splits (id_test, spatial_shift, surge)
    SAFESLICE_CONFIRM=1 python confirm.py run      # the registered run: sealed splits, once per dataset
    python confirm.py report [--dry-run]           # claims C1, C2, C6, C8, C9, C11 + tables (reads results only)

`run` evaluates every non-LLM method (10 seeds; static methods once) on confirm_id, confirm_spatial and
confirm_surge (= confirm_id + runner.make_surge, the v1 generator and seed), twice: with the M/M/1 URLLC model
(main) and in model-mismatch mode (simulator = calibrated model from runs/urllc_model.json, controllers = M/M/1;
claim C9). It also records, for Safe-Slice v1 and v2, the per-episode per-slice quantities of Theorem 1.
Output: results/[<dataset>/]confirm[_dryrun]/<mm1|mismatch>/{episodes,pooled,theorem1}.csv.
The closed-loop ns-3 test (C10) is ns3_closed_loop.py; Theorem 2's numerical check (C7) is `confirm.py theorem2`.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from evaluate import SAFE_SLICE, SAFE_SLICE_V2, methods_for_seed, static_methods
from safeslice.baselines import Oracle
from safeslice.common import DATASET, RESULTS, ROOT, SEEDS, build_safety, env_config, load_confirm, load_splits, quantile_forecaster
from safeslice.runner import episode_metrics, make_surge, pooled_metrics, rollout

SPLITS = ["confirm_id", "confirm_spatial", "confirm_surge"]
DRY = {"confirm_id": "id_test", "confirm_spatial": "spatial_shift", "confirm_surge": "id_test"}
MODES = ["mm1", "mismatch"]
THEOREM_METHODS = [SAFE_SLICE_V2, SAFE_SLICE]


def out_dir(dry: bool, mode: str):
    return RESULTS / ("confirm_dryrun" if dry else "confirm") / mode


def load_data(dry: bool) -> dict:
    """{split: (demands, surge or None)}. The sealed file is opened only when dry is False."""
    if dry:
        S = load_splits()
        src = {k: S[v] for k, v in DRY.items()}
    else:
        C = load_confirm(f"confirm.py run ({DATASET})")
        src = {"confirm_id": C["confirm_id"], "confirm_spatial": C["confirm_spatial"], "confirm_surge": C["confirm_id"]}
    return {sp: (d, make_surge(len(d)) if sp == "confirm_surge" else None) for sp, d in src.items()}


def configs(mode: str):
    S = load_splits()
    cfg = env_config(S)
    sim = cfg if mode == "mm1" else replace(cfg, urllc_model=json.loads((ROOT / "runs" / "urllc_model.json").read_text()))
    return S, cfg, sim


def theorem_rows(r, method, seed, split, cfg, gamma, alpha) -> list[dict]:
    T = r["viol"].shape[0]
    rho = r["infeasible"].mean(0)                                   # (N,)
    top = r["theta_top"].any(0)                                     # (N, 3)
    viol = r["viol"].mean(0)                                        # (N, 3)
    bound = np.broadcast_to(alpha + rho[:, None] + (2.0 / gamma + 1) / T, viol.shape)
    return [{"method": method, "seed": seed, "split": split, "episode": int(r["ep"][i]), "slice": k,
             "viol_rate": float(viol[i, k]), "rho": float(rho[i]), "bound": float(bound[i, k]),
             "clip_active": bool(top[i, k]), "holds": bool(viol[i, k] <= bound[i, k] + 1e-9)}
            for i in range(len(rho)) for k in range(3)]


def job(args) -> tuple[list, list, list]:
    """One worker: all methods of one seed (seed = -1: the static methods) on every split, one URLLC mode."""
    seed, mode, dry, quick, only = args
    S, cfg, sim = configs(mode)
    fc, ver, det = build_safety(S, cfg)
    data = load_data(dry)
    if seed < 0:
        ms = static_methods(cfg, ver, quantile_forecaster(S, cfg))
        ms["oracle (perfect forecast)"] = lambda: Oracle(sim)       # the oracle knows the true model
    else:
        ms = methods_for_seed(seed, cfg, fc, ver, det)
    if only is not None:
        ms = {only: ms[only]}
    if quick:
        keep = {SAFE_SLICE_V2, SAFE_SLICE, "heuristic (m=2.0)", "heuristic+repair (m=1.0)", "mpc+shield",
                "cvar_ppo (k=0.06)", "ppo_lag (E[c]<=0.005)", "heuristic (m=1.0)", "oracle (perfect forecast)"}
        ms = {k: v for k, v in ms.items() if k in keep}
    rows, pooled, thm = [], [], []
    for name, f in ms.items():
        for sp, (d, surge) in data.items():
            if quick:
                d = d[:48]
                surge = make_surge(len(d)) if surge is not None else None
            t0 = time.time()
            r = rollout(f(), d, sim, surge=surge)
            rows += [{"method": name, "seed": seed, "split": sp, **m} for m in episode_metrics(r, surge)]
            pooled.append({"method": name, "seed": seed, "split": sp, **pooled_metrics(r)})
            if name in THEOREM_METHODS and mode == "mm1":
                thm += theorem_rows(r, name, seed, sp, cfg, ver.gamma, ver.alpha)
        print(f"[{mode}] seed {seed:2d} {name:34s} done ({time.time() - t0:.0f}s last split)", flush=True)
    return rows, pooled, thm


def run(a):
    seeds = [-1] + (SEEDS[:2] if a.quick else SEEDS)
    if not a.dry_run:
        load_data(False)                                            # fail early (and log the access) if sealed
    for mode in MODES:
        out = out_dir(a.dry_run, mode)
        out.mkdir(parents=True, exist_ok=True)
        # one job per static method (MPC on 960 episodes is the slowest) and one per training seed
        S, cfg, _ = configs(mode)
        _, ver, _ = build_safety(S, cfg)
        static = list(static_methods(cfg, ver, quantile_forecaster(S, cfg)))
        jobs = [(-1, mode, a.dry_run, a.quick, m) for m in static] + [(s, mode, a.dry_run, a.quick, None) for s in seeds if s >= 0]
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(job, jobs))
        for i, name in enumerate(["episodes", "pooled", "theorem1"]):
            df = pd.DataFrame([r for part in res for r in part[i]])
            if len(df):
                df.to_csv(out / f"{name}.csv", index=False)
        print(f"wrote {out}", flush=True)


EXT_LEARNED = {"ppo_pid (E[c]<=0.0005)", "ppo_pid (E[c]<=0.0002)", "saute (b=0.002)", "saute (b=0.001)",
               "ppo_lag (E[c]<=0.0005)", "ppo_lag (E[c]<=0.0002)", "cvar_ppo (k=0.02)", "cvar_ppo (k=0.01)"}


def ext_job(args) -> list:
    """Amendment v2.8 (exploratory): one extension method (static) or the extension methods of one seed, M/M/1."""
    seed, dry, only = args
    from evaluate import ext_static_methods
    S, cfg, sim = configs("mm1")
    fc, ver, det = build_safety(S, cfg)
    data = load_data(dry)
    if seed < 0:
        ms = {only: ext_static_methods(cfg, ver, quantile_forecaster(S, cfg))[only]}
    else:
        ms = {k: v for k, v in methods_for_seed(seed, cfg, fc, ver, det).items() if k in EXT_LEARNED}
    rows = []
    for name, f in ms.items():
        for sp, (d, surge) in data.items():
            r = rollout(f(), d, sim, surge=surge)
            rows += [{"method": name, "seed": seed, "split": sp, **m} for m in episode_metrics(r, surge)]
        print(f"[ext] seed {seed:2d} {name:30s} done", flush=True)
    return rows


def extend(a):
    from evaluate import EXT_HEURISTIC_MARGINS, EXT_MPC_MARGINS
    if not a.dry_run:
        load_data(False)
    static = [f"heuristic (m={m})" for m in EXT_HEURISTIC_MARGINS] + [f"mpc (q=0.99, x{k})" for k in EXT_MPC_MARGINS]
    jobs = [(-1, a.dry_run, m) for m in static] + [(s, a.dry_run, None) for s in SEEDS]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = [r for part in ex.map(ext_job, jobs) for r in part]
    out = out_dir(a.dry_run, "mm1_ext")
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "episodes.csv", index=False)
    print("wrote", out)


def theorem2(a):
    """C7: on infeasible steps of Safe-Slice v2 (seed 0, surge split), the greedy repair equals the exhaustive
    optimum of the grid problem (Theorem 2(ii)); the gap to a 10x finer grid is reported as well."""
    from evaluate import REPAIR_V2
    from safeslice.safety import RiskRepair
    S, cfg, sim = configs("mm1")
    fc, ver, det = build_safety(S, cfg)
    d, surge = load_data(a.dry_run)["confirm_surge"]
    log = []

    class Logged(RiskRepair):
        def solve(self, D, queue, proposal):
            x = super().solve(D, queue, proposal)
            if len(log) < a.n:
                log.append((D.copy(), np.asarray(queue, dtype=float).copy(), proposal.copy(), x.copy()))
            return x
    agent = methods_for_seed(0, cfg, fc, ver, det)[SAFE_SLICE_V2]()
    agent.repair = Logged(cfg, **REPAIR_V2)
    rollout(agent, d[:a.episodes], cfg, surge=_sub(surge, a.episodes))
    rep, fine = RiskRepair(cfg, **REPAIR_V2), RiskRepair(cfg, **REPAIR_V2, delta=0.05)
    X, G, rows = rep.X, rep.G, []
    for D, q, p, x in log:
        for i in range(len(D)):
            f = rep._terms(D[i:i + 1], q[i:i + 1], np.broadcast_to(X[None, :, None, None], (1, G + 1, 1, 3)))[0]
            f = f + rep.prox * ((X[:, None] - p[i][None, :]) / cfg.B) ** 2          # (G+1, 3) separable terms
            pref = np.minimum.accumulate(f[:, 2])                                  # best mMTC term with c <= X[j]
            ia, ib = np.meshgrid(np.arange(G + 1), np.arange(G + 1), indexing="ij")
            ic = G - ia - ib                                                       # remaining grid steps for mMTC
            ok = ic >= 0
            opt = float((f[ia[ok], 0] + f[ib[ok], 1] + pref[ic[ok]]).min())
            g = float(rep.objective(D[i:i + 1], q[i:i + 1], x[i:i + 1], p[i:i + 1])[0])
            xf = fine.solve(D[i:i + 1], q[i:i + 1], p[i:i + 1])
            gf = float(fine.objective(D[i:i + 1], q[i:i + 1], xf, p[i:i + 1])[0])
            rows.append({"greedy": g, "grid_opt": opt, "fine_opt": gf, "gap_to_grid": g - opt, "gap_to_fine": g - gf})
    df = pd.DataFrame(rows)
    out = out_dir(a.dry_run, "mm1")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "theorem2.csv", index=False)
    print(f"{len(df)} infeasible steps: max |greedy - grid optimum| = {df.gap_to_grid.abs().max():.2e}; "
          f"greedy - fine-grid optimum: mean {df.gap_to_fine.mean():.2e}, max {df.gap_to_fine.max():.2e}")


def _sub(surge, n):
    from safeslice.env import Surge
    return Surge(k=surge.k[:n], mult=surge.mult[:n], start=surge.start[:n], length=surge.length[:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report", "theorem2", "extend", "explore"])
    ap.add_argument("--dry-run", action="store_true", help="use development splits (never the sealed data)")
    ap.add_argument("--quick", action="store_true", help="dry-run only: 2 seeds, 48 episodes, key methods")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n", type=int, default=40, help="theorem2: repaired batches to check")
    ap.add_argument("--episodes", type=int, default=64, help="theorem2: surge episodes to roll out")
    a = ap.parse_args()
    if a.quick and not a.dry_run:
        ap.error("--quick is for --dry-run only")
    if a.cmd == "report":
        from confirm_report import report
        return report(a.dry_run)
    if a.cmd == "explore":
        from confirm_report import exploratory
        return exploratory(a.dry_run)
    if a.cmd == "extend":
        return extend(a)
    (run if a.cmd == "run" else theorem2)(a)


if __name__ == "__main__":
    main()
