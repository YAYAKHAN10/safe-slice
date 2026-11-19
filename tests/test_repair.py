"""Risk-optimal repair (journal v2): feasibility, exact grid optimality and the Theorem 2 bound."""
import itertools

import numpy as np

from safeslice.env import EnvConfig
from safeslice.safety import RiskRepair


def instance(n=6, S=40, seed=0, B=30.0):
    rng = np.random.default_rng(seed)
    cfg = EnvConfig(B=B)
    D = rng.lognormal(np.log([20.0, 6.0, 5.0]), 0.3, (n, S, 3))     # demands exceed B: infeasible states
    q = rng.uniform(0, 40, n)
    p = rng.dirichlet([1, 1, 1], n) * B
    return cfg, D, q, p


def true_cvar_cost(cfg, D, q, x, beta=0.95):
    """Exact step cost of the simulator (with clipping and the queue cap) for each scenario -> CVaR_beta."""
    c = cfg
    de, du, dm = D[..., 0], D[..., 1], D[..., 2]
    xe, xu, xm = x[:, None, 0], x[:, None, 1], x[:, None, 2]
    se = np.clip((c.embb_sla * de - xe) / np.maximum(de, 1e-6), 0, 1)
    need_u = du + c.urllc_headroom
    su = np.clip((need_u - xu) / need_u, 0, 1)
    backlog = q[:, None] + dm
    qn = np.minimum(backlog - np.minimum(backlog, xm), c.mmtc_qcap)
    sm = np.clip((qn - c.mmtc_qmax) / (c.mmtc_qmax + dm), 0, 1)
    cost = c.cost_w[0] * se + c.cost_w[1] * su + c.cost_w[2] * sm   # (n, S)
    k = max(1, int(round((1 - beta) * D.shape[1])))
    return -np.sort(-cost, 1)[:, :k].mean(1)


def test_feasible_and_uses_capacity():
    cfg, D, q, p = instance()
    x = RiskRepair(cfg).solve(D, q, p)
    assert (x >= 0).all() and (x.sum(1) <= cfg.B + 1e-9).all()
    assert np.allclose(x.sum(1), cfg.B)          # every term is decreasing: all of B is reserved


def test_greedy_is_exact_grid_optimum():
    for prox, horizon, beta in [(0.0, 1, 0.95), (1.0, 1, 0.95), (0.0, 3, 0.95), (1.0, 3, 0.0)]:
        cfg, D, q, p = instance(n=4, seed=1, B=12.0)
        r = RiskRepair(cfg, prox=prox, delta=1.0, horizon=horizon, beta=beta)
        x = r.solve(D, q, p)
        grid = r.X
        best = np.full(len(D), np.inf)
        for a, b in itertools.product(grid, grid):
            for c in grid:
                if a + b + c <= cfg.B + 1e-9:
                    v = r.objective(D, q, np.tile([a, b, c], (len(D), 1)), p)
                    best = np.minimum(best, v)
        assert np.allclose(r.objective(D, q, x, p), best, atol=1e-12)


def test_bound_holds_for_any_dependence():
    """Theorem 2(i): CVaR of the true step cost <= U(x), for independent and comonotone scenarios."""
    cfg, D, q, p = instance(n=8, S=50, seed=2)
    r = RiskRepair(cfg)
    rng = np.random.default_rng(3)
    for x in [r.solve(D, q, p), p, rng.dirichlet([1, 1, 1], len(D)) * cfg.B]:
        U = r.objective(D, q, x)
        indep = D.copy()
        for k in range(3):                       # shuffle each slice's scenarios independently
            indep[:, :, k] = indep[:, rng.permutation(D.shape[1]), k]
        como = np.sort(D, axis=1)                # comonotone: all slices at the same quantile
        assert (true_cvar_cost(cfg, indep, q, x) <= U + 1e-12).all()
        assert (true_cvar_cost(cfg, como, q, x) <= U + 1e-12).all()


def test_repair_beats_proposal_on_its_objective():
    cfg, D, q, p = instance(seed=4)
    r = RiskRepair(cfg)
    assert (r.objective(D, q, r.solve(D, q, p)) <= r.objective(D, q, p) + 1e-12).all()


def test_horizon_one_is_the_registered_myopic_term():
    """H = 1 must reproduce the registered (v2) mMTC term w * max(0, (q + d - qmax - x) / (qmax + d))."""
    cfg, D, q, p = instance(seed=5)
    r = RiskRepair(cfg, horizon=1)
    x = p
    c = cfg
    n = np.stack([c.embb_sla * D[..., 0], D[..., 1] + c.urllc_headroom, q[:, None] + D[..., 2] - c.mmtc_qmax], -1)
    z = np.stack([D[..., 0], D[..., 1] + c.urllc_headroom, c.mmtc_qmax + D[..., 2]], -1)
    g = np.asarray(c.cost_w) * np.maximum(0.0, (n - x[:, None]) / z)
    ref = (-np.sort(-g, 1)[:, :2]).mean(1).sum(1)          # S = 40, beta = 0.95 -> top 2
    assert np.allclose(r.objective(D, q, x), ref)


def test_lookahead_penalises_mmtc_starvation():
    cfg, D, q, p = instance(seed=6)
    x0 = np.tile([cfg.B * 0.6, cfg.B * 0.4, 0.0], (len(D), 1))
    assert (RiskRepair(cfg, horizon=3).objective(D, q, x0) >= RiskRepair(cfg, horizon=1).objective(D, q, x0) - 1e-12).all()
