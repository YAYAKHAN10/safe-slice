"""Turn the aggregated Milan day arrays into per-episode slice demand traces and splits.

Sites: the 100x100 Milan grid is grouped into 4x4 blocks -> 625 sites (~1.5 km^2, a macro-cell site).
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
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DAYS_DIR = ROOT / "data" / "processed" / "days"
OUT = ROOT / "data" / "processed" / "slices.npz"

TRAIN = ["2013-11-04", "2013-11-05", "2013-11-06", "2013-11-07", "2013-11-08", "2013-11-11", "2013-11-12",
         "2013-11-13", "2013-11-14", "2013-11-15", "2013-11-18", "2013-11-19", "2013-11-20"]
VAL = ["2013-11-21", "2013-11-22"]
TEST = ["2013-11-25", "2013-11-26", "2013-11-27", "2013-11-28", "2013-11-29"]
HOLIDAY = ["2013-12-24", "2013-12-25", "2013-12-26", "2013-12-31", "2014-01-01"]
BASE = np.array([45.0, 12.0, 8.0])  # mean Mbps for eMBB, URLLC, mMTC at a typical site
N_ID, N_HOT = 64, 24
HOT_BAND = (1.2, 1.5)  # spatial-shift sites: load relative to the mean ID site (training period)
BLOCK = 4
NS = 100 // BLOCK
SEED = 7


def to_sites(arr: np.ndarray) -> np.ndarray:
    """(10000,144,3) [sms, call, internet] -> (NS*NS,144,3) [eMBB, URLLC, mMTC]."""
    a = arr.reshape(NS, BLOCK, NS, BLOCK, 144, 3).sum((1, 3)).reshape(NS * NS, 144, 3)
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

    splits, meta = {}, {}
    for name, days, sites in [("train", TRAIN, id_sites), ("val", VAL, id_sites), ("id_test", TEST, id_sites),
                              ("temporal_shift", HOLIDAY, id_sites), ("spatial_shift", TEST, hot_sites)]:
        splits[name], meta[name] = episodes(days, sites)
        d = splits[name]
        print(f"{name:15s} episodes={len(d):4d} mean={d.mean((0, 1)).round(1)} p95_total={np.quantile(d.sum(2), 0.95):.1f}"
              f" frac_total>110={np.mean(d.sum(2) > 110):.3f}")
    np.savez_compressed(OUT, **splits)
    (OUT.with_suffix(".json")).write_text(json.dumps({
        "slices": ["eMBB", "URLLC", "mMTC"], "base_mbps": BASE.tolist(), "G": G.tolist(),
        "id_sites": id_sites.tolist(), "hot_sites": hot_sites.tolist(),
        "load_quantiles": {"lo": lo, "hi": hi}, "hot_band_vs_id_mean": HOT_BAND, "episodes": meta}, indent=1))
    print("saved", OUT)


if __name__ == "__main__":
    main()
