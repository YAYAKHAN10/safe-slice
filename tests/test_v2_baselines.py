"""Journal-v2 baselines: Saute-RL (state-augmented budget) and PPO-PID Lagrangian train and deploy."""
import json
from dataclasses import replace

import numpy as np

from safeslice.common import ALGOS, env_config, load_splits
from safeslice.ppo import SautePolicy, saute_obs, train
from safeslice.runner import rollout


def test_saute_obs_appends_clipped_budget():
    obs = np.zeros((2, 25), np.float32)
    out = saute_obs(obs, np.array([1.5, -3.0]))
    assert out.shape == (2, 26) and out[0, -1] == 1.0 and out[1, -1] == -1.0


def test_saute_and_pid_train_and_deploy(tmp_path):
    S = load_splits()
    cfg = env_config(S)
    for a in ["saute_0.02", "ppo_pid"]:
        train(S["train"][:64], cfg, replace(ALGOS[a], seed=0, updates=2, n_envs=4), tmp_path / a, log_every=10)
    log = [json.loads(l) for l in open(tmp_path / "ppo_pid" / "train_log.jsonl")]
    assert log[-1]["lagrange"] > 0            # training cost is far above E[c] <= 0.005: PID must push
    pol = SautePolicy(tmp_path / "saute_0.02" / "model.pt", cfg.B)
    r = rollout(pol, S["val"][:4], cfg)
    assert r["cost"].shape[1] == 4 and np.isfinite(r["cost"]).all()
    assert pol.z.shape == (4,) and (pol.z < 1).all()   # budget is consumed by the realised costs
