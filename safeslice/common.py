from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .env import EnvConfig
from .ppo import PPOConfig
from .safety import ShiftDetector, UpperForecaster, Verifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "slices.npz"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
SEEDS = list(range(10))

# Learned allocators. Constraint limits are per-step SLA-shortfall cost (in [0, 1]).
# Limits are swept from loose to saturated so methods can be compared at equal reward (Pareto
# fronts). At B = 110 the tightest limits are unreachable (the multiplier saturates); they are
# kept as the risk-averse end of each family.
ALGOS: dict[str, PPOConfig] = {
    "ppo": PPOConfig(constraint="none"),
    "ppo_lag_0.02": PPOConfig(constraint="avg", limit=0.02),
    "ppo_lag_0.01": PPOConfig(constraint="avg", limit=0.01),
    "ppo_lag": PPOConfig(constraint="avg", limit=0.005),
    "ppo_lag_0.001": PPOConfig(constraint="avg", limit=0.001),
    "ppo_cvar_0.2": PPOConfig(constraint="cvar", limit=0.2),
    "ppo_cvar_0.15": PPOConfig(constraint="cvar", limit=0.15),
    "ppo_cvar_0.12": PPOConfig(constraint="cvar", limit=0.12),
    "ppo_cvar": PPOConfig(constraint="cvar", limit=0.06),
    "ppo_cvar_cons": PPOConfig(constraint="cvar", limit=0.035),
    "safeslice_ppo": PPOConfig(shaping="sigmoid"),
}


def load_env_file() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def load_splits() -> dict[str, np.ndarray]:
    z = np.load(DATA)
    return {k: z[k] for k in z.files}


def build_safety(splits: dict, cfg: EnvConfig) -> tuple[UpperForecaster, Verifier, ShiftDetector]:
    """Safety model + verifier + detector are calibrated on train/val only (never on test)."""
    fc = UpperForecaster(level=0.97).fit(splits["train"], cfg, seed=0)
    ver = Verifier(cfg, fc)
    det = ShiftDetector().fit(splits["train"], cfg, seed=0)
    det.calibrate(splits["val"], cfg, target_fa=0.10, seed=1)
    return fc, ver, det
