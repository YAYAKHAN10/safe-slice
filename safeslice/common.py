from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

from .baselines import QuantileForecaster
from .env import EnvConfig
from .ppo import PPOConfig
from .safety import ShiftDetector, UpperForecaster, Verifier

ROOT = Path(__file__).resolve().parents[1]
# Dataset: milan (default, original paths) or another region built by data/build_dataset.py,
# selected with SAFESLICE_DATASET=<name>; its models and results live in runs/<name>, results/<name>.
DATASET = os.environ.get("SAFESLICE_DATASET", "milan")
_sub = "" if DATASET == "milan" else DATASET
DATA = ROOT / "data" / "processed" / ("slices.npz" if DATASET == "milan" else f"{DATASET}.npz")
RUNS = ROOT / "runs" / _sub
RESULTS = ROOT / "results" / _sub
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
    # journal v2 baselines (ANALYSIS_PLAN_v2 section 3): Saute-RL per-step budgets, PPO-PID Lagrangian limits
    "saute_0.06": PPOConfig(constraint="saute", limit=0.06),
    "saute_0.02": PPOConfig(constraint="saute", limit=0.02),
    "saute_0.005": PPOConfig(constraint="saute", limit=0.005),
    "ppo_pid_0.01": PPOConfig(constraint="pid", limit=0.01),
    "ppo_pid": PPOConfig(constraint="pid", limit=0.005),
    "ppo_pid_0.001": PPOConfig(constraint="pid", limit=0.001),
}
V2_ALGOS = ["saute_0.06", "saute_0.02", "saute_0.005", "ppo_pid_0.01", "ppo_pid", "ppo_pid_0.001"]
# exploratory sweep extension (ANALYSIS_PLAN_v2 amendment v2.8): tighter limits, to reach Safe-Slice v2's reward
EXT_ALGOS = {"ppo_pid_0.0005": PPOConfig(constraint="pid", limit=0.0005), "ppo_pid_0.0002": PPOConfig(constraint="pid", limit=0.0002),
             "saute_0.002": PPOConfig(constraint="saute", limit=0.002), "saute_0.001": PPOConfig(constraint="saute", limit=0.001),
             "ppo_lag_0.0005": PPOConfig(constraint="avg", limit=0.0005), "ppo_lag_0.0002": PPOConfig(constraint="avg", limit=0.0002),
             "ppo_cvar_0.02": PPOConfig(constraint="cvar", limit=0.02), "ppo_cvar_0.01": PPOConfig(constraint="cvar", limit=0.01)}
ALGOS.update(EXT_ALGOS)


def load_env_file() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


CONFIRM_DATA = ROOT / "data" / "processed" / "confirm" / f"{DATASET}.npz"
CONFIRM_LOG = ROOT / "logs" / "confirm_access.log"


def load_confirm(reason: str) -> dict[str, np.ndarray]:
    """Sealed confirmatory splits (ANALYSIS_PLAN_v2.md): run once, at the end. Refuses unless
    SAFESLICE_CONFIRM=1, and appends every access (time, dataset, reason) to logs/confirm_access.log
    so the paper can report exactly how often the confirmatory data was touched."""
    if os.environ.get("SAFESLICE_CONFIRM") != "1":
        raise RuntimeError("Confirmatory data is sealed. Set SAFESLICE_CONFIRM=1 only for the final, "
                           "pre-registered run (ANALYSIS_PLAN_v2.md).")
    import datetime
    CONFIRM_LOG.parent.mkdir(exist_ok=True)
    with open(CONFIRM_LOG, "a", encoding="utf-8") as f:
        f.write(f"{datetime.datetime.now().isoformat(timespec='seconds')}\t{DATASET}\t{reason}\n")
    z = np.load(CONFIRM_DATA)
    return {k: z[k] for k in z.files}


def load_splits() -> dict[str, np.ndarray]:
    z = np.load(DATA)
    return {k: z[k] for k in z.files}


def env_config(splits: dict) -> EnvConfig:
    """Capacity B = p95 of the training total demand (rounded up), so capacity binds on every dataset."""
    return EnvConfig(B=float(np.ceil(np.quantile(splits["train"].sum(2), 0.95))))


def quantile_forecaster(splits: dict, cfg: EnvConfig) -> QuantileForecaster:
    """The MPC baseline's forecaster, fitted on train once and cached in runs/."""
    path = RUNS / "quantile_forecaster.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    qf = QuantileForecaster().fit(splits["train"], cfg)
    RUNS.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(qf))
    return qf


def build_safety(splits: dict, cfg: EnvConfig, level: float = 0.97, gamma: float = 0.05
                 ) -> tuple[UpperForecaster, Verifier, ShiftDetector]:
    """Safety model + verifier + detector are calibrated on train/val only (never on test).
    level = 1 - alpha of the upper forecast; gamma = ACI step (defaults: the frozen operating point)."""
    fc = UpperForecaster(level=level).fit(splits["train"], cfg, seed=0)
    ver = Verifier(cfg, fc, gamma=gamma)
    det = ShiftDetector().fit(splits["train"], cfg, seed=0)
    det.calibrate(splits["val"], cfg, target_fa=0.10, seed=1)
    return fc, ver, det
