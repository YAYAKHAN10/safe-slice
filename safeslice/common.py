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
SEEDS = [0, 1, 2, 3, 4]

# Learned allocators. Constraint limits are per-step SLA-shortfall cost (in [0, 1]).
ALGOS: dict[str, PPOConfig] = {
    "ppo": PPOConfig(constraint="none"),
    "ppo_lag": PPOConfig(constraint="avg", limit=0.005),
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
