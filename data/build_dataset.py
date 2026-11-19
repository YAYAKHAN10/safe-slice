"""Turn the aggregated day arrays into per-episode slice demand traces and splits.

    python data/build_dataset.py                              # Milan  -> data/processed/slices.npz
    SAFESLICE_DATASET=trentino python data/build_dataset.py   # Trentino -> data/processed/trentino.npz

Sites: Milan's 100x100 grid (235 m cells) is grouped into 4x4 blocks -> 625 sites (~0.9 km^2, a
macro-cell site). Trentino's 117x98 grid already has ~1 km^2 cells, so each cell is one site.
Slice mapping: eMBB <- internet, URLLC <- calls, mMTC <- SMS.
Scaling: demand_k(s,t) = BASE_k * raw_k(s,t) / (G_k * a_s)
    G_k : mean of slice-k activity over all candidate sites on training days (global unit)
    a_s : the site's own mean training-period load (in global units) -> capacity is
          provisioned per site from its own history, as an operator would do. Unseen
          (spatial-shift) sites have no history and use the mean a_s of the ID sites, so
          their higher real load is kept.

Splits (episode = one site x one day):
    train          ID sites  x 13 weekdays (Nov 4-20)
    val            ID sites  x Nov 21-22            (calibration / detector threshold)
    id_test        ID sites  x Nov 25-29            (in-distribution test)
    temporal_shift ID sites  x Dec 24,25,26,31, Jan 1   (holiday traffic)
    spatial_shift  unseen busier sites (1.2-1.5x the mean ID load) x Nov 25-29
The synthetic surge split is generated at evaluation time from id_test (see evaluate.py).

    python data/build_dataset.py --confirm   # sealed confirmatory splits -> data/processed/confirm/<dataset>.npz
        confirm_id       ID sites x weekdays Dec 2-20
        confirm_spatial  the same unseen busier sites x weekdays Dec 2-20
    (confirm surge is generated at evaluation time from confirm_id, like surge from id_test)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# name: (days folder, output file, grid rows, grid cols, block size)
DATASETS = {"milan": ("days", "slices.npz", 100, 100, 4), "trentino": ("trentino_days", "trentino.npz", 98, 117, 1)}
_days, _out, ROWS, COLS, BLOCK = DATASETS[os.environ.get("SAFESLICE_DATASET", "milan")]
DAYS_DIR = ROOT / "data" / "processed" / _days
OUT = ROOT / "data" / "processed" / _out

TRAIN = ["2013-11-04", "2013-11-05", "2013-11-06", "2013-11-07", "2013-11-08", "2013-11-11", "2013-11-12",
         "2013-11-13", "2013-11-14", "2013-11-15", "2013-11-18", "2013-11-19", "2013-11-20"]
VAL = ["2013-11-21", "2013-11-22"]
TEST = ["2013-11-25", "2013-11-26", "2013-11-27", "2013-11-28", "2013-11-29"]
HOLIDAY = ["2013-12-24", "2013-12-25", "2013-12-26", "2013-12-31", "2014-01-01"]
# Confirmatory days (journal v2): weekdays Dec 2-20, sealed until the final run (ANALYSIS_PLAN_v2.md).
CONFIRM = ["2013-12-02", "2013-12-03", "2013-12-04", "2013-12-05", "2013-12-06", "2013-12-09", "2013-12-10",
           "2013-12-11", "2013-12-12", "2013-12-13", "2013-12-16", "2013-12-17", "2013-12-18", "2013-12-19",
           "2013-12-20"]
CONFIRM_OUT = ROOT / "data" / "processed" / "confirm" / f"{os.environ.get('SAFESLICE_DATASET', 'milan')}.npz"
BASE = np.array([45.0, 12.0, 8.0])  # mean Mbps for eMBB, URLLC, mMTC at a typical site
N_ID, N_HOT = 64, 24
HOT_BAND = (1.2, 1.5)  # spatial-shift sites: load relative to the mean ID site (training period)
SEED = 7


def to_sites(arr: np.ndarray) -> np.ndarray:
    """(cells,144,3) [sms, call, internet] -> (sites,144,3) [eMBB, URLLC, mMTC]."""
    R, C = ROWS // BLOCK, COLS // BLOCK
    a = arr.reshape(R, BLOCK, C, BLOCK, 144, 3).sum((1, 3)).reshape(R * C, 144, 3)
    return a[..., [2, 1, 0]]


def load(days):
    return np.stack([to_sites(np.load(DAYS_DIR / f"{d}.npy")) for d in days], 1)  # (sites, D, 144, 3)


def main():
    rng = np.random.default_rng(SEED)
    tr = load(TRAIN)
    site_mean = tr.mean((1, 2))                                      # (sites, 3)
    active = (site_mean > 0).all(1) & (tr.min((1, 2)) >= 0).all(1)
    G = site_mean[active].mean(0)
    load_s = (site_mean / G).mean(1)                                 # a_s
    lo, hi = np.quantile(load_s[active], [0.4, 0.8])
    id_pool = np.where(active & (load_s >= lo) & (load_s <= hi))[0]
    id_sites = np.sort(rng.choice(id_pool, N_ID, replace=False))
    a_id = load_s[id_sites].mean()
    r = load_s / a_id
    hot_pool = np.setdiff1d(np.where(active & (r >= HOT_BAND[0]) & (r <= HOT_BAND[1]))[0], id_sites)
    hot_sites = np.sort(rng.choice(hot_pool, min(N_HOT, len(hot_pool)), replace=False))

    def scale(x, sites):
        # ID sites are provisioned from their own history; unseen sites have no history, so they
        # get the standard (mean ID) provisioning and keep their real, higher load (spatial shift).
        a = load_s[sites] if sites is id_sites else np.full(len(sites), a_id)
        return BASE * x / (G * a[:, None, None, None])

    def episodes(days, sites):
        x = scale(load(days)[sites], sites)                          # (S, D, 144, 3)
        meta = [(int(s), d) for s in sites for d in days]
        return np.maximum(x.reshape(-1, 144, 3), 1e-3).astype(np.float32), meta

    if "--confirm" in sys.argv[1:]:
        # Confirmatory splits: same sites and scaling (all fit on training data), unseen days.
        # Written to a separate, sealed file; only episode counts are printed (no peeking).
        splits = {"confirm_id": episodes(CONFIRM, id_sites), "confirm_spatial": episodes(CONFIRM, hot_sites)}
        CONFIRM_OUT.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(CONFIRM_OUT, **{k: v[0] for k, v in splits.items()})
        CONFIRM_OUT.with_suffix(".json").write_text(json.dumps({
            "days": CONFIRM, "id_sites": id_sites.tolist(), "hot_sites": hot_sites.tolist(),
            "episodes": {k: v[1] for k, v in splits.items()}}, indent=1))
        for k, v in splits.items():
            print(f"{k:15s} episodes={len(v[0]):4d}")
        print("saved", CONFIRM_OUT)
        return

    splits, meta = {}, {}
    for name, days, sites in [("train", TRAIN, id_sites), ("val", VAL, id_sites), ("id_test", TEST, id_sites),
                              ("temporal_shift", HOLIDAY, id_sites), ("spatial_shift", TEST, hot_sites)]:
        splits[name], meta[name] = episodes(days, sites)
        d = splits[name]
        print(f"{name:15s} episodes={len(d):4d} mean={d.mean((0, 1)).round(1)} p95_total={np.quantile(d.sum(2), 0.95):.1f}")
    np.savez_compressed(OUT, **splits)
    (OUT.with_suffix(".json")).write_text(json.dumps({
        "slices": ["eMBB", "URLLC", "mMTC"], "base_mbps": BASE.tolist(), "G": G.tolist(),
        "id_sites": id_sites.tolist(), "hot_sites": hot_sites.tolist(),
        "load_quantiles": {"lo": lo, "hi": hi}, "hot_band_vs_id_mean": HOT_BAND, "episodes": meta}, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
