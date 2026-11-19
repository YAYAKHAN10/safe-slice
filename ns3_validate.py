"""Packet-level validation in ns-3 + 5G-LENA.

    python ns3_validate.py --steps 200 --procs 4

The main methods (seed 0) are rolled out in SliceEnv on id_test and surge. The same `--steps`
(episode, step) pairs per split are then replayed in 5G-LENA (ns3/safeslice-nr.cc; uniform over
id_test, inside the surge window for surge): every slice gets a bandwidth part sized to its
allocation (Mbps / calibrated spectral efficiency, >= 2 MHz: narrower BWPs carry no traffic) and a
UDP flow at the step's demand. SLA in ns-3: eMBB throughput >= 95% of demand; URLLC mean packet
delay <= 5 ms; mMTC backlog + demand - throughput <= Q_max. Demand stays exogenous (it does not
depend on the allocation), so the replay checks the simulator's SLA model at packet level.
Writes results/ns3_steps.csv. Needs the ns-3 build (see README): NS3_BIN overrides its path.
"""
from __future__ import annotations

import argparse
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import SAFE_SLICE, SAFE_SLICE_V2, methods_for_seed, split_data, static_methods
from safeslice.common import DATASET, RESULTS, ROOT, build_safety, env_config, load_confirm, load_splits, quantile_forecaster
from safeslice.runner import make_surge
from safeslice.runner import rollout

NS3_BIN = Path(os.environ.get("NS3_BIN", ROOT.parent / "ns3/ns-3-dev/build/scratch/ns3.48-safeslice-nr-optimized"))
EFF = np.array([3.74, 3.69, 2.93])   # Mbps per MHz per slice (saturated 10 MHz BWPs, packet sizes of the scenario)
MIN_MHZ = 2.0
METHODS = [SAFE_SLICE, "heuristic (m=1.0)", "heuristic (m=2.0)", "mpc (q=0.95)", "cvar_ppo (k=0.06)",
           "ppo_lag (E[c]<=0.005)"]


def to_mhz(x: np.ndarray, B: float) -> np.ndarray:
    """Allocation (Mbps) -> BWP widths (MHz); the 2 MHz minimum is taken from the other slices."""
    total = B / EFF.mean()
    bw = np.maximum(x / EFF, MIN_MHZ)
    if bw.sum() > total:
        extra = bw - MIN_MHZ
        bw = MIN_MHZ + extra * max(0.0, total - 3 * MIN_MHZ) / max(extra.sum(), 1e-9)
    return bw


def run_ns3(lines: list[str], sim: float) -> list[list[float]]:
    out = subprocess.run([str(NS3_BIN), f"--sim={sim}"], input="\n".join(lines) + "\n",
                         capture_output=True, text=True, check=True).stdout
    return [list(map(float, l.split()[1:])) for l in out.splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200, help="sampled steps per split")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--sim", type=float, default=0.4, help="measured seconds per step")
    ap.add_argument("--confirm", action="store_true", help="C5 re-test on the sealed splits (amendment v2.7)")
    a = ap.parse_args()
    methods_list = METHODS + [SAFE_SLICE_V2] if a.confirm else METHODS
    out_csv = RESULTS / "confirm" / "ns3_steps.csv" if a.confirm else RESULTS / "ns3_steps.csv"
    splits = load_splits()
    cfg = env_config(splits)
    fc, ver, det = build_safety(splits, cfg)
    methods = {**static_methods(cfg, ver, quantile_forecaster(splits, cfg)), **methods_for_seed(0, cfg, fc, ver, det)}
    rng = np.random.default_rng(0)
    cases, meta = [], []
    if a.confirm:
        C = load_confirm(f"ns3_validate.py --confirm (C5, amendment v2.7, {DATASET})")
        src = {"id_test": (C["confirm_id"], None), "surge": (C["confirm_id"], make_surge(len(C["confirm_id"])))}
    for sp in ["id_test", "surge"]:
        d, surge = src[sp] if a.confirm else split_data(splits, sp)
        T = cfg.T - cfg.hist
        if surge is None:
            ep, t = rng.integers(0, len(d), a.steps), rng.integers(0, T, a.steps)
        else:
            ep = rng.integers(0, len(d), a.steps)
            t = surge.start[ep] - cfg.hist + (rng.random(a.steps) * surge.length[ep]).astype(int)
            t = np.minimum(t, T - 1)
        for name in methods_list:
            r = rollout(methods[name](), d, cfg, surge=surge)
            for e, s in zip(ep, t):
                x, dem, q = r["alloc"][s, e], r["demand"][s, e], r["queue"][s, e]
                bw = to_mhz(x, cfg.B)
                cases.append(f"c{len(cases)} " + " ".join(f"{v:.3f}" for v in [*bw, dem[0], dem[1], q + dem[2]]))
                meta.append({"method": name, "split": sp, "episode": int(e), "t": int(s), "q": q,
                             **{f"x{k}": x[k] for k in range(3)}, **{f"d{k}": dem[k] for k in range(3)},
                             **{f"env_viol{k}": bool(r["viol"][s, e, k]) for k in range(3)}})
        print(f"{sp}: {len(cases)} steps queued", flush=True)

    chunks = [cases[i::a.procs] for i in range(a.procs)]
    with ThreadPoolExecutor(a.procs) as ex:
        res = list(ex.map(lambda c: run_ns3(c, a.sim), chunks))
    rows = [None] * len(cases)
    for i, part in enumerate(res):
        for j, v in enumerate(part):
            rows[i + j * a.procs] = v
    df = pd.DataFrame(meta)
    df[["thr0", "thr1", "thr2", "delay0", "delay1", "delay2"]] = np.array(rows)
    df["ns3_viol0"] = df.thr0 < cfg.embb_sla * df.d0
    df["ns3_viol1"] = df.delay1 > cfg.urllc_lmax
    df["ns3_viol2"] = df.q + df.d2 - df.thr2 > cfg.mmtc_qmax
    df["env_viol"] = df[[f"env_viol{k}" for k in range(3)]].any(axis=1)
    df["ns3_viol"] = df[[f"ns3_viol{k}" for k in range(3)]].any(axis=1)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    if a.confirm:   # C5: Spearman of the methods' violation-rate rankings, flow level vs ns-3, per split
        from scipy import stats
        for sp, g in df.groupby("split"):
            m = g.groupby("method")[["env_viol", "ns3_viol"]].mean()
            print(f"C5 {DATASET} {sp}: Spearman rho = {stats.spearmanr(m.env_viol, m.ns3_viol).statistic:.3f} "
                  f"({len(m)} methods); per-step agreement {(g.env_viol == g.ns3_viol).mean():.3f}")
    print(df.groupby(["split", "method"])[["env_viol", "ns3_viol"]].mean().round(3).to_string())
    print("agreement (any slice):", round((df.env_viol == df.ns3_viol).mean(), 3))


if __name__ == "__main__":
    main()
