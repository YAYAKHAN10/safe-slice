"""Every evaluated method runs end to end on 2 episodes of every test split (regression gate)."""
import copy

import numpy as np

from evaluate import TEST_SPLITS, methods_for_seed, split_data, static_methods
from evaluate_llm import subset
from safeslice.agent import LLMOnlyAgent, LLMPlanner, SafeSliceAgent
from safeslice.common import RUNS, build_safety, env_config, load_splits, quantile_forecaster
from safeslice.ppo import Policy
from safeslice.runner import episode_metrics, rollout


class StubLLM:
    """Offline stand-in for GroqLLM: fixed, valid JSON answers."""
    model, busy = "stub", 0.0

    def __call__(self, system, user, key):
        if "allocator" in system:
            return {"allocator": "nominal", "margin": {"eMBB": 1.0, "URLLC": 1.0, "mMTC": 1.0}}, 0.0, True
        return {"eMBB": 50, "URLLC": 15, "mMTC": 10}, 0.0, True


def test_all_methods_run():
    splits = load_splits()
    cfg = env_config(splits)
    fc, ver, det = build_safety(splits, cfg)
    pair = {k: Policy.load(RUNS / a / "seed0" / "model.pt", cfg.B)
            for k, a in [("nominal", "ppo_cvar"), ("conservative", "ppo_cvar_cons")]}
    methods = {**static_methods(cfg, ver, quantile_forecaster(splits, cfg)), **methods_for_seed(0, cfg, fc, ver, det),
               "llm planner": lambda: SafeSliceAgent(pair, ver, copy.deepcopy(det), LLMPlanner(StubLLM(), "plan")),
               "llm only": lambda: LLMOnlyAgent(StubLLM())}
    for sp in TEST_SPLITS:
        d, surge = split_data(splits, sp)
        ds, ss = subset(d, surge, np.arange(2))
        for name, f in methods.items():
            m = episode_metrics(rollout(f(), ds, cfg, surge=ss), ss)
            assert len(m) == 2 and all(np.isfinite(x["reward"]) for x in m), (name, sp)
