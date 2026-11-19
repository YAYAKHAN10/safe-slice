"""Roll out any controller on a test split and compute metrics."""
from __future__ import annotations

import time

import numpy as np

from .env import SLICES, EnvConfig, SliceEnv, Surge


def make_surge(n_episodes: int, seed: int = 123) -> Surge:
    rng = np.random.default_rng(seed)
    return Surge(k=rng.integers(0, 3, n_episodes), mult=rng.uniform(1.5, 3.0, n_episodes),
                 start=rng.integers(40, 100, n_episodes), length=rng.integers(18, 37, n_episodes))


def rollout(controller, demands: np.ndarray, cfg: EnvConfig, episodes: np.ndarray | None = None,
            surge: Surge | None = None, seed: int = 1000, env: SliceEnv | None = None) -> dict:
    """controller: either an agent with reset(env)/act(obs)/observe_outcome(info, repaired),
    or a plain callable f(obs, env) -> alloc. `env`: a prebuilt environment (e.g. the closed-loop
    ns-3 environment of ns3_closed_loop.py); by default a SliceEnv over `demands`."""
    if env is None:
        env = SliceEnv(demands, cfg, n_envs=len(demands), seed=seed, surge=surge)
    eps = np.arange(len(demands)) if episodes is None else np.asarray(episodes)
    obs = env.reset(eps)
    is_agent = hasattr(controller, "act")
    if is_agent:
        controller.reset(env)
    rec = {k: [] for k in ["cost", "viol", "reward", "lat_u", "repaired", "rescaled", "dec_ms", "llm_s", "idle", "flag",
                                "alloc", "demand", "queue", "infeasible", "theta_top"]}
    done = False
    llm = getattr(controller, "llm", None) or getattr(getattr(controller, "planner", None), "llm", None)
    while not done:
        busy0 = getattr(llm, "busy", 0.0)
        t0 = time.perf_counter()
        if is_agent:
            alloc, aux = controller.act(obs)
            rep = aux["report"]
            llm_s = aux["llm_latency"]
        else:
            alloc, rep, llm_s = controller(obs, env), None, np.zeros(env.N)
        wall = time.perf_counter() - t0 - (getattr(llm, "busy", 0.0) - busy0)
        repaired = rep.repaired if rep is not None else np.zeros(env.N, bool)
        # decision latency per episode: shared (vectorised) compute split across episodes, plus that
        # episode's own LLM API latency (rate-limit pacing of the free tier is not counted)
        dec_ms = (wall / env.N + llm_s) * 1000
        q0 = env.q.copy()
        obs, r, c, done, info = env.step(alloc)
        if is_agent:
            controller.observe_outcome(info, repaired)
        rec["cost"].append(c); rec["viol"].append(info["viol"])
        rec["reward"].append(r); rec["lat_u"].append(info["latency_u"]); rec["repaired"].append(repaired)
        rec["rescaled"].append(info["rescaled"]); rec["dec_ms"].append(dec_ms); rec["llm_s"].append(llm_s)
        rec["idle"].append(info["idle"] / cfg.B)
        rec["alloc"].append(info["alloc"]); rec["demand"].append(info["demand"]); rec["queue"].append(q0)
        rec["flag"].append(getattr(controller, "last_flags", np.zeros((env.N, 3), bool)))
        # Theorem 1 check: floors did not fit (rho) and ACI offset at its upper clip (bound not claimed)
        rec["infeasible"].append(rep.infeasible if rep is not None else np.zeros(env.N, bool))
        ver = getattr(controller, "verifier", None) or getattr(controller, "v", None)
        th = getattr(ver, "theta", None)
        rec["theta_top"].append(th >= 2.0 - 1e-9 if th is not None and np.shape(th) == (env.N, 3)
                                else np.zeros((env.N, 3), bool))
    out = {k: np.array(v) for k, v in rec.items()}   # (T', N, ...) arrays
    out["t0"] = env.t0
    out["ep"] = eps
    if is_agent and getattr(controller, "detector", None) is not None:
        out["alarm_t"] = controller.detector.alarm_t.copy()
    if is_agent and hasattr(controller, "n_plans"):
        out["n_plans"] = controller.n_plans.copy()
    return out


def cvar(x: np.ndarray, a: float = 0.95) -> float:
    x = np.asarray(x).ravel()
    v = np.quantile(x, a)
    return float(v + np.maximum(x - v, 0).mean() / (1 - a))


def episode_metrics(r: dict, surge: Surge | None = None) -> list[dict]:
    T, N = r["cost"].shape
    rows = []
    for i in range(N):
        v = r["viol"][:, i]
        row = {
            "episode": int(r["ep"][i]),
            "viol_rate": float(v.any(1).mean()),
            **{f"viol_{s}": float(v[:, k].mean()) for k, s in enumerate(SLICES)},
            "mean_cost": float(r["cost"][:, i].mean()),
            "cvar95_cost": cvar(r["cost"][:, i]),
            "max_cost": float(r["cost"][:, i].max()),
            "best_effort": float(r["idle"][:, i].mean()),
            "reward": float(r["reward"][:, i].mean()),
            "urllc_p99_ms": float(np.quantile(r["lat_u"][:, i], 0.99)),
            "repair_rate": float(r["repaired"][:, i].mean()),
            "infeasible_proposals": float(r["rescaled"][:, i].mean()),
            "dec_ms_p50": float(np.median(r["dec_ms"][:, i])),
            "dec_ms_p95": float(np.quantile(r["dec_ms"][:, i], 0.95)),
            "dec_ms_max": float(r["dec_ms"][:, i].max()),
            "llm_calls": int((r["llm_s"][:, i] > 0).sum()),
        }
        if "alarm_t" in r:
            row["alarm_t"] = int(r["alarm_t"][i])
        if surge is not None:
            e = r["ep"][i]
            k, st, ln = int(surge.k[e]), int(surge.start[e]), int(surge.length[e])
            a, b = st - r["t0"], min(st + ln, r["t0"] + T) - r["t0"]
            vs = v[a:b, k]
            # recovery: steps from onset until 3 consecutive violation-free steps in the surged slice
            rec = len(vs)
            for j in range(len(vs) - 2):
                if not vs[j:j + 3].any():
                    rec = j
                    break
            row.update({"surge_slice": SLICES[k], "surge_mult": float(surge.mult[e]),
                        "surge_viol_rate": float(vs.mean()), "recovery_min": rec * 10,
                        "surge_cvar95": cvar(r["cost"][a:b, i])})
            if "alarm_t" in r:
                # first step at/after onset where the detector flags the surged slice
                # (flags at step j were computed from demand observed up to step j-1)
                fl = r["flag"][a:b, i, k]
                row["detect_delay_min"] = float(np.argmax(fl) * 10) if fl.any() else np.nan
                row["detected"] = bool(fl.any())
        rows.append(row)
    return rows


def pooled_metrics(r: dict) -> dict:
    """Split-level tail metrics over all (step, episode) costs."""
    c = r["cost"].ravel()
    return {"pooled_cvar95": cvar(c), "pooled_cvar99": cvar(c, 0.99), "pooled_max": float(c.max()),
            "pooled_dec_ms_p95": float(np.quantile(r["dec_ms"], 0.95))}
