"""Closed-loop packet-level evaluation in ns-3 + 5G-LENA (journal v2, ANALYSIS_PLAN_v2 D3 + amendment v2.2).

    python ns3_closed_loop.py calibrate                      # per-slice spectral efficiency of the v2 channel
    python ns3_closed_loop.py run --split dev --episodes 4   # development run: validation surges (seed 7)
    SAFESLICE_CONFIRM=1 python ns3_closed_loop.py run --split confirm   # the registered run (40 episodes)

Each method is rolled out over the selected surge episodes. Steps before the surge window use the
flow-level simulator; inside the window every step is simulated in ns-3 (ns3/safeslice-nr-v2.cc: 10/5/20
UEs, 3GPP UMa, on/off traffic) and the outcome feeds back - the mMTC backlog comes from the ns-3 throughput
and the controller observes the ns-3 violations. Writes results/[<dataset>/]ns3_closed_loop_<split>.csv
(one row per in-window step) and prints the C10 test (Safe-Slice vs heuristic m = 2).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from evaluate import SAFE_SLICE, SAFE_SLICE_V2, methods_for_seed, static_methods
from safeslice.common import DATASET, RESULTS, ROOT, build_safety, env_config, load_confirm, load_splits
from safeslice.env import SliceEnv
from safeslice.runner import cvar, make_surge, rollout

NS3_V2 = os.environ.get("NS3_V2_BIN", str(ROOT.parent / "ns3/ns-3-dev/build/scratch/ns3.48-safeslice-nr-v2-optimized"))
EFF_PATH = ROOT / "runs" / "ns3_v2_eff.json"
MIN_MHZ = np.array([5.0, 2.0, 2.0])
METHODS = [SAFE_SLICE_V2, SAFE_SLICE, "heuristic (m=2.0)"]   # amendment v2.3
N_CONFIRM_EPISODES = 40


class NS3Pool:
    """Persistent ns-3 processes (one simulated step per input line), used from several threads."""

    def __init__(self, n: int, sim: float):
        self.procs = [subprocess.Popen([NS3_V2, f"--sim={sim}"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       text=True, bufsize=1) for _ in range(n)]
        self.free = list(range(n))
        self.cv = threading.Condition()

    def _one(self, line: str) -> list[float]:
        with self.cv:
            while not self.free:
                self.cv.wait()
            i = self.free.pop()
        try:
            p = self.procs[i]
            p.stdin.write(line + "\n")
            p.stdin.flush()
            out = p.stdout.readline()
            if not out:
                raise RuntimeError(f"ns-3 process {i} exited (line: {line})")
            return list(map(float, out.split()[1:]))
        finally:
            with self.cv:
                self.free.append(i)
                self.cv.notify()

    def run(self, lines: list[str]) -> list[list[float]]:
        with ThreadPoolExecutor(len(self.procs)) as ex:
            return list(ex.map(self._one, lines))

    def close(self):
        for p in self.procs:
            p.stdin.close()
            p.wait()


def to_mhz(x: np.ndarray, B: float, eff: np.ndarray) -> np.ndarray:
    """Per-slice spectrum that delivers the allocation at the slice's calibrated efficiency (amendment v2.4):
    the flow-level model's capacity per slice, so ns-3 tests delivery and delay, not a shared-MHz conversion
    (with efficiencies 2.7 / 1.0 / 3.5 Mbps/MHz a shared cap of B / mean(EFF) starved eMBB)."""
    return np.maximum(x / eff, MIN_MHZ)


class NS3Env(SliceEnv):
    """SliceEnv whose in-window steps are simulated in ns-3 (closed loop through the mMTC backlog and
    the observed violations). Outside the surge window it is the flow-level simulator."""

    def __init__(self, *a, pool: NS3Pool, eff: np.ndarray, method: str, **kw):
        super().__init__(*a, **kw)
        self.pool, self.eff, self.method, self.rows = pool, eff, method, []

    def step(self, alloc):
        c, t, q0 = self.cfg, self.t, self.q.copy()
        s = self.surge
        inwin = (t >= s.start[self.ep]) & (t < s.start[self.ep] + s.length[self.ep])
        obs, r, cost, done, info = super().step(alloc)
        idx = np.where(inwin)[0]
        if len(idx) == 0:
            return obs, r, cost, done, info
        x, d = info["alloc"][idx], info["demand"][idx]
        lines = []
        for j, i in enumerate(idx):
            bw = to_mhz(x[j], c.B, self.eff)
            lines.append(f"s{i} " + " ".join(f"{v:.4f}" for v in [*bw, d[j, 0], d[j, 1], q0[i] + d[j, 2]])
                         + f" {int(self.ep[i])} 0")
        res = np.array(self.pool.run(lines))                         # (n, 9): thr0..2, delay0..2, tx0..2
        thr, dly, tx = res[:, :3], res[:, 3:6], res[:, 6:9]
        # served fraction of what the bursty sources actually sent in the window (amendment v2.4)
        frac = np.where(tx > 1e-9, np.minimum(thr / np.maximum(tx, 1e-9), 1.0), 1.0)
        q_new = np.minimum((q0[idx] + d[:, 2]) * (1.0 - frac[:, 2]), c.mmtc_qcap)
        viol = np.stack([frac[:, 0] < c.embb_sla, dly[:, 1] > c.urllc_lmax, q_new > c.mmtc_qmax], 1)
        short = np.stack([np.clip(c.embb_sla - frac[:, 0], 0, 1),
                          np.clip(1.0 - c.urllc_lmax / np.maximum(dly[:, 1], 1e-9), 0, 1),
                          np.clip((q_new - c.mmtc_qmax) / (c.mmtc_qmax + d[:, 2]), 0, 1)], 1)
        w = np.asarray(c.cost_w)
        cost = cost.copy()
        cost[idx] = short @ w
        info["viol"][idx], info["short"][idx], info["cost"] = viol, short, cost
        self.q[idx] = q_new                                         # closed loop: backlog from ns-3
        info["queue_m"] = self.q.copy()
        for j, i in enumerate(idx):
            self.rows.append({"method": self.method, "episode": int(self.ep[i]), "t": t, "surge_slice": int(s.k[self.ep[i]]),
                              **{f"x{k}": x[j, k] for k in range(3)}, **{f"d{k}": d[j, k] for k in range(3)},
                              "q": q0[i], **{f"thr{k}": thr[j, k] for k in range(3)},
                              **{f"delay{k}": dly[j, k] for k in range(3)},
                              **{f"tx{k}": tx[j, k] for k in range(3)}, **{f"frac{k}": frac[j, k] for k in range(3)},
                              **{f"viol{k}": bool(viol[j, k]) for k in range(3)},
                              "viol": bool(viol[j].any()), "cost": cost[i]})
        return self._obs(), r, cost, done, info


def calibrate(a):
    """Per-slice spectral efficiency for the v2 channel (amendment v2.4): for each of 8 placements, the largest
    equal-per-UE offered rate per MHz that a 10 MHz BWP serves with delivered/sent >= 0.99 (same on/off traffic,
    drain and power density as the closed loop), by bisection; EFF_k = mean over placements. Saturated
    throughput (the first calibration) overstates what a slice can carry when every UE needs its share."""
    pool = NS3Pool(a.procs, a.sim)
    lo, hi = np.full((8, 3), 0.2), np.full((8, 3), 5.0)       # Mbps per MHz
    try:
        for it in range(7):
            mid = 0.5 * (lo + hi)
            lines = [f"e{p} 10 10 10 " + " ".join(f"{10 * r:.4f}" for r in mid[p]) + f" {p} 0" for p in range(8)]
            res = np.array(pool.run(lines))
            frac = np.where(res[:, 6:9] > 0, res[:, :3] / np.maximum(res[:, 6:9], 1e-9), 1.0)
            ok = frac >= 0.99
            lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
            print(f"iter {it}: mid mean {mid.mean(0).round(3)}, served {frac.mean(0).round(3)}", flush=True)
    finally:
        pool.close()
    eff = lo.mean(0)
    EFF_PATH.write_text(json.dumps({"eff_mbps_per_mhz": eff.tolist(), "per_placement": lo.tolist(), "sim_s": a.sim,
                                    "note": "max equal-share rate per MHz with delivered/sent >= 0.99, 10 MHz BWPs, "
                                            "8 placements, run 0, on/off traffic, 0.1 s drain, 43 dBm/30 MHz"}, indent=1))
    print("EFF (Mbps/MHz):", eff.round(3), "\nper placement:\n", lo.round(2))


def run(a):
    S = load_splits()
    cfg = env_config(S)
    fc, ver, det = build_safety(S, cfg)
    if a.split == "confirm":
        d = load_confirm("ns3_closed_loop.py run (C10, registered)")["confirm_id"]
        surge = make_surge(len(d))
        sel = np.sort(np.random.default_rng(2026).choice(len(d), N_CONFIRM_EPISODES, replace=False))
    else:
        d = S["val"]
        surge = make_surge(len(d), seed=7)
        sel = np.arange(a.episodes)
    eff = np.array(json.loads(EFF_PATH.read_text())["eff_mbps_per_mhz"])
    from safeslice.common import quantile_forecaster
    methods = {**static_methods(cfg, ver, quantile_forecaster(S, cfg)), **methods_for_seed(0, cfg, fc, ver, det)}
    pool = NS3Pool(a.procs, a.sim)
    rows, flow = [], []
    try:
        for name in METHODS:
            env = NS3Env(d, cfg, n_envs=len(sel), seed=1000, surge=surge, pool=pool, eff=eff, method=name)
            rollout(methods[name](), d, cfg, episodes=sel, surge=surge, env=env)
            rows += env.rows
            # flow-level reference on the same episodes and noise
            r = rollout(methods[name](), d, cfg, episodes=sel, surge=surge)
            for j, e in enumerate(sel):
                tt = np.arange(r["cost"].shape[0]) + r["t0"]
                win = (tt >= surge.start[e]) & (tt < surge.start[e] + surge.length[e])
                flow.append({"method": name, "episode": int(e), "viol_rate": r["viol"][win, j].any(1).mean(),
                             "cvar95": cvar(r["cost"][win, j])})
            print(f"{name}: done ({len(env.rows)} ns-3 steps)", flush=True)
    finally:
        pool.close()
    df = pd.DataFrame(rows)
    df.insert(0, "dataset", DATASET)
    out = RESULTS / f"ns3_closed_loop_{a.split}.csv"
    df.to_csv(out, index=False)
    pd.DataFrame(flow).to_csv(RESULTS / f"ns3_closed_loop_{a.split}_flowref.csv", index=False)
    report(df, pd.DataFrame(flow))


def report(df: pd.DataFrame, flow: pd.DataFrame | None = None):
    ep = df.groupby(["method", "episode"]).agg(viol_rate=("viol", "mean"), cvar95=("cost", lambda c: cvar(c.to_numpy())))
    ep = ep.reset_index()
    print(ep.groupby("method")[["viol_rate", "cvar95"]].mean().round(4).to_string())
    if flow is not None and len(flow):
        print("flow-level, same episodes:\n", flow.groupby("method")[["viol_rate", "cvar95"]].mean().round(4).to_string())
    for tag, m1, m2 in [("C10", SAFE_SLICE_V2, "heuristic (m=2.0)"), ("v1 vs h2", SAFE_SLICE, "heuristic (m=2.0)"),
                        ("C6 packet level", SAFE_SLICE_V2, SAFE_SLICE)]:
        a = ep[ep.method == m1].set_index("episode")
        b = ep[ep.method == m2].set_index("episode")
        j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
        for k in ["viol_rate", "cvar95"]:
            diff = j[f"{k}_a"] - j[f"{k}_b"]
            if len(diff) == 0:
                continue
            p = stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            print(f"{tag} {k}: {m1} − {m2} = {diff.mean():+.4f} (Wilcoxon p = {p:.3g}, {len(diff)} pairs)")
    rng = np.random.default_rng(0)
    for m in [x for x in METHODS if x in set(df.method)]:
        g = [x.cost.to_numpy() for _, x in df[df.method == m].groupby("episode")]
        boots = [cvar(np.concatenate([g[i] for i in rng.integers(0, len(g), len(g))])) for _ in range(1000)]
        print(f"pooled CVaR95 {m}: {cvar(np.concatenate(g)):.4f} [{np.quantile(boots, 0.025):.4f}, {np.quantile(boots, 0.975):.4f}]")


def check(a):
    """Amendment v2.6 pass criterion on the development run (never sealed data): not saturated, responds to the
    allocation, repeatable under another fading run (20 random in-window steps re-simulated with run 1)."""
    S = load_splits()
    cfg = env_config(S)
    df = pd.read_csv(RESULTS / "ns3_closed_loop_dev.csv")
    eff = np.array(json.loads(EFF_PATH.read_text())["eff_mbps_per_mhz"])
    vr = df.groupby("method").viol.mean()
    c1 = bool(((vr >= 0.05) & (vr <= 0.90)).all())
    r_e = stats.spearmanr(df.x0 / df.d0, df.frac0).statistic
    r_u = stats.spearmanr(df.x1 - cfg.urllc_need(df.d1.to_numpy()), df.delay1).statistic
    c2 = bool(r_e >= 0.3 and r_u <= -0.3)
    rows = df.iloc[np.random.default_rng(2026).choice(len(df), 20, replace=False)]
    lines = [f"r{i} " + " ".join(f"{v:.4f}" for v in [*to_mhz(np.array([r.x0, r.x1, r.x2]), cfg.B, eff), r.d0, r.d1, r.q + r.d2])
             + f" {int(r.episode)} 1" for i, r in enumerate(rows.itertuples())]
    pool = NS3Pool(a.procs, a.sim)
    try:
        res = np.array(pool.run(lines))
    finally:
        pool.close()
    thr, dly, tx = res[:, :3], res[:, 3:6], res[:, 6:9]
    frac = np.where(tx > 1e-9, np.minimum(thr / np.maximum(tx, 1e-9), 1.0), 1.0)
    q_new = np.minimum((rows.q.to_numpy() + rows.d2.to_numpy()) * (1 - frac[:, 2]), cfg.mmtc_qcap)
    v1 = (frac[:, 0] < cfg.embb_sla) | (dly[:, 1] > cfg.urllc_lmax) | (q_new > cfg.mmtc_qmax)
    agree = float((v1 == rows.viol.to_numpy()).mean())
    c3 = agree >= 0.8
    print("in-window violation rate per method:", vr.round(3).to_dict(), "->", "ok" if c1 else "FAIL (saturated)")
    print(f"rho(x0/d0, eMBB delivered) = {r_e:.3f}, rho(URLLC headroom, delay) = {r_u:.3f} ->", "ok" if c2 else "FAIL")
    print(f"repeat with fading run 1: verdict agreement {agree:.2f} on 20 steps ->", "ok" if c3 else "FAIL")
    print("D3 development check (amendment v2.6):", "INFORMATIVE" if (c1 and c2 and c3) else "NOT INFORMATIVE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate", "run", "check"])
    ap.add_argument("--split", choices=["dev", "confirm"], default="dev")
    ap.add_argument("--episodes", type=int, default=4, help="dev only")
    ap.add_argument("--procs", type=int, default=5)
    ap.add_argument("--sim", type=float, default=0.2)
    a = ap.parse_args()
    {"calibrate": calibrate, "run": run, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()
