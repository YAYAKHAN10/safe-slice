"""Decision D2 (ANALYSIS_PLAN_v2.md): calibrate the URLLC delay model on 5G-LENA packet delays.

    python ns3_calibrate.py run --n-train 800 --n-val 300 --procs 4   # ns-3 sweep -> results/ns3_urllc_calib.csv
    python ns3_calibrate.py fit                                       # fit + select -> runs/urllc_model.json

Sweep: (episode, step) pairs drawn from the TRAINING split (fit) and the VALIDATION split (selection),
URLLC offered load = the trace demand with the simulator's noise; URLLC allocation = demand + headroom,
headroom ~ U(-1, 12) Mbps (violated to generous), at least 2 MHz worth (5G-LENA BWPs below 2 MHz carry no
traffic, see ns3_validate.py), so the fitted model is valid for x >= 2 MHz x 3.69 Mbps/MHz = 7.4 Mbps.
eMBB and mMTC get 10 and 3 MHz BWPs with light traffic (1 and 0.5 Mbps; with a 2 MHz BWP 0 no UE attaches):
each slice has its own BWP and the transmit power is split in proportion to bandwidth, so the URLLC delay
does not depend on them.

Candidate forms (fixed in the plan): scaled M/M/1  a + c/(s x - d);  scaled M/D/1  a + c(2mu - d)/(2mu(mu - d)),
mu = s x;  isotonic  a + f(d/(s x)), f non-decreasing. Parameters are fitted on the training runs by
minimising the mean absolute error of log(delay) (delays capped at urllc_lcap = 50 ms, as in the simulator);
the form with the lowest validation MAE is selected. Also reported: per-step SLA agreement (delay <= 5 ms)
of the training model (M/M/1, a = 0, c = 9, s = 1) and of the selected model on validation runs.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from ns3_validate import EFF, MIN_MHZ, run_ns3
from safeslice.common import RESULTS, RUNS, env_config, load_splits
from safeslice.env import EnvConfig, urllc_model_latency

CSV = RESULTS / "ns3_urllc_calib.csv"
MODEL = RUNS / "urllc_model.json"
X_MIN = MIN_MHZ * EFF[1]


def sweep(a):
    S = load_splits()
    cfg = env_config(S)
    rng = np.random.default_rng(2026)
    rows, lines = [], []
    for split, n in [("train", a.n_train), ("val", a.n_val)]:
        D = S[split]
        ep, t = rng.integers(0, len(D), n), rng.integers(cfg.hist, cfg.T, n)
        d = D[ep, t, 1] * np.exp(rng.normal(0, cfg.noise_std, n))
        x = np.maximum(d + rng.uniform(-1.0, 12.0, n), X_MIN)
        for i in range(n):
            bw = [10.0, x[i] / EFF[1], 3.0]   # BWP 0 must be wide enough for attach (2 MHz carries nothing)
            lines.append(f"c{len(lines)} " + " ".join(f"{v:.4f}" for v in [*bw, 1.0, d[i], 0.5]))
            rows.append({"split": split, "episode": int(ep[i]), "t": int(t[i]), "x": x[i], "d": d[i], "bw_mhz": bw[1]})
    chunks = [lines[i::a.procs] for i in range(a.procs)]
    with ThreadPoolExecutor(a.procs) as ex:
        res = list(ex.map(lambda c: run_ns3(c, a.sim), chunks))
    out = [None] * len(lines)
    for i, part in enumerate(res):
        for j, v in enumerate(part):
            out[i + j * a.procs] = v
    df = pd.DataFrame(rows)
    df["thr"] = [o[1] for o in out]
    df["delay"] = [o[4] for o in out]
    df.to_csv(CSV, index=False)
    print(df.groupby("split")[["x", "d", "delay"]].describe().T.round(2).to_string())


def _loss(m, df, cap):
    pred = np.minimum(urllc_model_latency(m, df.x.to_numpy(), df.d.to_numpy(), cap), cap)
    return np.abs(np.log(pred) - np.log(np.minimum(df.delay.to_numpy(), cap))).mean()


def fit_form(form: str, tr: pd.DataFrame, cap: float) -> dict:
    from scipy.optimize import minimize
    if form == "iso":
        from sklearn.isotonic import IsotonicRegression
        best = None
        for s in np.linspace(0.7, 1.3, 61):
            for a0 in np.linspace(0.0, 2.0, 21):
                rho = tr.d / (s * tr.x)
                y = np.log(np.maximum(np.minimum(tr.delay, cap) - a0, 1e-3))
                iso = IsotonicRegression(increasing=True, out_of_bounds="clip").fit(rho[rho < 1], y[rho < 1])
                grid = np.linspace(0, 1, 201)
                m = {"form": "iso", "params": {"a": float(a0), "s": float(s)},
                     "iso_x": grid.tolist(), "iso_y": np.exp(iso.predict(grid)).tolist()}
                L = _loss(m, tr, cap)
                if best is None or L < best[0]:
                    best = (L, m)
        return best[1]

    def make(p):
        a0, c, s = p
        return {"form": form, "params": {"a": float(abs(a0)), "c": float(abs(c)), "s": float(abs(s))}}
    res = min((minimize(lambda p: _loss(make(p), tr, cap), x0, method="Nelder-Mead",
                        options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-8})
               for x0 in [(0.0, 9.0, 1.0), (1.5, 5.0, 1.0), (1.0, 2.0, 0.9)]), key=lambda r: r.fun)
    return make(res.x)


def fit(_a):
    cfg = EnvConfig()
    cap = cfg.urllc_lcap
    df = pd.read_csv(CSV)
    tr, va = df[df.split == "train"], df[df.split == "val"]
    base = {"form": "mm1", "params": {"a": 0.0, "c": cfg.urllc_c, "s": 1.0}}
    cands = {f: fit_form(f, tr, cap) for f in ["mm1", "md1", "iso"]}
    rows = [{"form": "M/M/1 (training model)", "train_mae": _loss(base, tr, cap), "val_mae": _loss(base, va, cap)}]
    rows += [{"form": f, "train_mae": _loss(m, tr, cap), "val_mae": _loss(m, va, cap), **m["params"]} for f, m in cands.items()]
    res = pd.DataFrame(rows)
    print(res.round(4).to_string(index=False))
    form = min(cands, key=lambda f: _loss(cands[f], va, cap))
    m = dict(cands[form])
    sla = va.delay <= cfg.urllc_lmax

    def agree(model):
        c = EnvConfig(urllc_model=model)
        return float(((c.urllc_latency(va.x.to_numpy(), va.d.to_numpy()) <= cfg.urllc_lmax) == sla).mean())
    m.update(selected_by="lowest validation MAE of log delay", val_mae=_loss(cands[form], va, cap),
             val_sla_agreement=agree(m), val_sla_agreement_mm1=agree(None), x_min_mbps=float(X_MIN),
             n_train=int(len(tr)), n_val=int(len(va)), source=str(CSV.name))
    MODEL.write_text(json.dumps(m, indent=1))
    print(f"selected: {form}; validation SLA agreement {m['val_sla_agreement']:.3f} (M/M/1: {m['val_sla_agreement_mm1']:.3f})")
    print("need at d = 5, 10, 20 Mbps:", EnvConfig(urllc_model=m).urllc_need(np.array([5.0, 10, 20])).round(2),
          "(M/M/1:", EnvConfig().urllc_need(np.array([5.0, 10, 20])).round(2), ")")
    res.to_csv(RESULTS / "urllc_model_selection.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "fit"])
    ap.add_argument("--n-train", type=int, default=800)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--sim", type=float, default=0.4)
    a = ap.parse_args()
    (sweep if a.cmd == "run" else fit)(a)


if __name__ == "__main__":
    main()
