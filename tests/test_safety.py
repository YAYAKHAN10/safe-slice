import numpy as np

from safeslice.env import EnvConfig, SliceEnv, Surge
from safeslice.safety import ShiftDetector, UpperForecaster, Verifier


def synth(n=40, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(144)
    prof = 1 + 0.6 * np.sin(2 * np.pi * (t - 40) / 144)
    base = np.array([45.0, 12.0, 8.0])
    return (base * prof[None, :, None] * rng.lognormal(0, 0.1, (n, 1, 3))).astype(np.float32)


def test_verifier_projection_feasible_and_minimal():
    cfg = EnvConfig()
    d = synth()
    v = Verifier(cfg, UpperForecaster().fit(d, cfg))
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 80, (500, 3))
    floors = rng.uniform(0, 40, (500, 3))
    y, rep = v.project(x, floors)
    ok = floors.sum(1) <= cfg.B
    assert np.all(y.sum(1) <= cfg.B + 1e-6)                      # capacity always holds
    assert np.all(y[ok] >= floors[ok] - 1e-6)                    # floors hold when feasible
    # already-feasible proposals are untouched
    feas = ok & (x >= floors).all(1) & (x.sum(1) <= cfg.B)
    assert np.allclose(y[feas], x[feas])
    assert not rep.repaired[feas].any()


def test_verifier_infeasible_shrinks_margins_evenly():
    cfg = EnvConfig()
    v = Verifier(cfg, UpperForecaster())
    floors, pt = np.array([[90.0, 30.0, 20.0]]), np.array([[60.0, 20.0, 10.0]])
    y, rep = v.project(np.zeros((1, 3)), floors, pt)
    frac = (y - pt) / (floors - pt)
    assert rep.infeasible[0] and np.isclose(y.sum(), cfg.B) and np.allclose(frac, frac[0, 0])
    y, _ = v.project(np.zeros((1, 3)), floors, np.array([[90.0, 30.0, 0.0]]))   # point forecast > B
    assert np.isclose(y[0, 1], 30.0) and np.isclose(y.sum(), cfg.B)             # URLLC kept whole


def test_aci_restores_coverage_under_shift():
    """Demand becomes much more volatile than in training (a level shift alone is already tracked by
    the one-step forecast). The fixed shield then misses often; ACI brings the miss rate back to ~alpha."""
    cfg = EnvConfig()
    d = synth(200)
    fc = UpperForecaster().fit(d[:150], cfg)
    test = d[150:].copy()
    test[:, 40:] *= np.random.default_rng(3).lognormal(0, 0.3, test[:, 40:].shape)
    miss = {}
    for g in [0.0, 0.05]:
        v = Verifier(cfg, fc, gamma=g)
        m = []
        for t in range(cfg.hist, 144):
            v.floors(test[:, t - 1], np.zeros(len(test)), 1.0, t)
            m.append(test[:, t] > v._up)
        miss[g] = np.array(m)[60:].mean()          # well after the shift
    assert miss[0.0] > 0.3 and miss[0.05] < 0.1


def test_env_capacity_rescale_and_costs():
    cfg = EnvConfig()
    env = SliceEnv(synth(), cfg, n_envs=4)
    env.reset()
    _, r, c, done, info = env.step(np.full((4, 3), 60.0))
    assert np.all(info["rescaled"]) and np.allclose(info["alloc"].sum(1), cfg.B)
    env.reset()
    _, r, c, _, info = env.step(np.zeros((4, 3)))
    assert np.all(info["viol"][:, :2].all(1)) and np.all(c > 0.5)  # mMTC is delay tolerant: one step of backlog is fine


def test_detector_flags_surge_not_normal():
    cfg = EnvConfig()
    d = synth(200)
    det = ShiftDetector().fit(d[:150], cfg)
    det.calibrate(d[150:], cfg, target_fa=0.1)
    fc = UpperForecaster().fit(d[:150], cfg)
    n = 20
    surge = Surge(k=np.ones(n, int), mult=np.full(n, 2.5), start=np.full(n, 60), length=np.full(n, 40))
    env = SliceEnv(d[150:170], cfg, n_envs=n, surge=surge)
    env.reset(np.arange(n)); det.reset(n)
    up = fc.upper(env.last_demand, 1.0, env.t)
    for _ in range(env.t0, 100):
        env.step(np.full((n, 3), 30.0))
        det.update(env.t - 1, env.last_demand, up)
        up = fc.upper(env.last_demand, 1.0, env.t)
    assert (det.alarm_t >= 0).mean() > 0.9


def test_oracle_has_no_avoidable_violations():
    from safeslice.baselines import Oracle
    cfg = EnvConfig()
    env = SliceEnv(synth(), cfg, n_envs=40)
    obs = env.reset(np.arange(40)); orc = Oracle(cfg); done = False
    while not done:
        obs, r, c, done, info = env.step(orc(obs, env))
        feasible = info["alloc"].sum(1) < cfg.B - 1e-3          # total SLA need fitted in capacity
        assert not info["viol"][feasible].any()


def test_verifier_defers_to_proposal_when_infeasible():
    cfg = EnvConfig()
    v = Verifier(cfg, UpperForecaster())
    x = np.array([[70.0, 30.0, 40.0], [50.0, 20.0, 10.0]])
    floors = np.array([[90.0, 30.0, 20.0], [90.0, 30.0, 20.0]])
    y, rep = v.project(x, floors, defer=True)
    assert rep.infeasible.all() and np.isclose(y[0].sum(), cfg.B)
    assert np.allclose(y[0] / y[0].sum(), x[0] / x[0].sum()) and np.allclose(y[1], x[1])


def test_violation_bound_theorem():
    """Theorem 1: per episode and slice, viol_rate <= alpha + rho + (theta_max/gamma + 1)/T, where rho is the
    fraction of steps whose floors did not fit in B, for any demand sequence on which the ACI offset never
    reaches its upper clip. Checked on adversarial sequences (random level shifts, spikes, volatility)."""
    cfg, rng, n = EnvConfig(), np.random.default_rng(3), 60
    d = 0.4 * synth(n, seed=5)                                                  # mostly feasible: the bound is not vacuous
    v = Verifier(cfg, UpperForecaster().fit(synth(80), cfg))
    jump = np.exp(rng.normal(0, 0.6, (n, 1, 3)) * (np.arange(144)[None, :, None] > rng.integers(20, 120, (n, 1, 1))))
    d = d * jump * rng.lognormal(0, rng.uniform(0, 0.4, (n, 1, 1)), d.shape)      # shift + volatility
    env = SliceEnv(d, cfg, n_envs=n)
    env.reset(np.arange(n))
    viol, inf, top, T = np.zeros((n, 3)), np.zeros(n), np.zeros((n, 3), bool), 0
    while env.t < env.T:
        floors = v.floors(env.last_demand, env.q, 1.0, env.t)
        x, rep = v.project(np.zeros((n, 3)), floors, v.pt, defer=True)       # worst proposal: the verifier alone
        *_, info = env.step(x)
        viol += info["viol"]; inf += rep.infeasible; top |= v.theta >= 2.0 - 1e-9; T += 1
    bound = np.broadcast_to(v.alpha + inf[:, None] / T + (2.0 / v.gamma + 1) / T, viol.shape)
    ok = ~top
    assert ok.mean() > 0.9 and np.all(viol[ok] / T <= bound[ok] + 1e-9)
