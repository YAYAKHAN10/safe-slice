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


def test_verifier_infeasible_priority():
    cfg = EnvConfig()
    v = Verifier(cfg, UpperForecaster())
    y, rep = v.project(np.zeros((1, 3)), np.array([[120.0, 30.0, 20.0]]))
    assert rep.infeasible[0] and y[0, 1] == 30.0 and np.isclose(y.sum(), cfg.B)
    assert np.isclose(y[0, 0] / y[0, 2], 120.0 / 20.0)  # eMBB/mMTC floors scaled proportionally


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
