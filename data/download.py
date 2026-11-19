"""Download a Telecom Italia Big Data Challenge dataset (Harvard Dataverse) day by day and
immediately aggregate each day into a compact array.

    python data/download.py                              # Milan (doi:10.7910/DVN/EGZHFV)
    SAFESLICE_DATASET=trentino python data/download.py   # Trentino (doi:10.7910/DVN/QLCABU)
    python data/download.py --confirm                    # confirmatory days only (CONFIRM_DAYS)

Each raw day file (~330 MB of TSV) has rows:
    cell_id, epoch_ms, country_code, sms_in, sms_out, call_in, call_out, internet
We sum over country codes and keep, per (cell, 10-minute slot):
    [sms_in + sms_out, call_in + call_out, internet]
-> data/processed/<days dir>/<date>.npy  with shape (cells, 144, 3), float32 (~17-20 MB/day).
The raw file is deleted after aggregation.

The dataset is protected by a Dataverse guestbook that requires an email; set
DATAVERSE_EMAIL in .env (the user agreed to submit their email for this).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
API = "https://dataverse.harvard.edu/api"
# name: (DOI, file prefix, number of grid cells, output folder)
DATASETS = {"milan": ("doi:10.7910/DVN/EGZHFV", "mi", 100 * 100, "days"),
            "trentino": ("doi:10.7910/DVN/QLCABU", "tn", 117 * 98, "trentino_days")}
DOI, PREFIX, N_CELLS, _dir = DATASETS[os.environ.get("SAFESLICE_DATASET", "milan")]
OUT = ROOT / "data" / "processed" / _dir
N_SLOTS = 144
UA = {"User-Agent": "safe-slice-research/1.0"}

# Days used by the experiments (see data/build_dataset.py for the split roles).
DAYS = [
    # train (weekdays, 3 weeks of November 2013) + validation (Nov 21-22)
    "2013-11-04", "2013-11-05", "2013-11-06", "2013-11-07", "2013-11-08",
    "2013-11-11", "2013-11-12", "2013-11-13", "2013-11-14", "2013-11-15",
    "2013-11-18", "2013-11-19", "2013-11-20", "2013-11-21", "2013-11-22",
    # in-distribution test (weekdays)
    "2013-11-25", "2013-11-26", "2013-11-27", "2013-11-28", "2013-11-29",
    # temporal shift test (Christmas / St Stephen / New Year holidays)
    "2013-12-24", "2013-12-25", "2013-12-26", "2013-12-31", "2014-01-01",
]
# Confirmatory test days (journal v2, ANALYSIS_PLAN_v2.md): weekdays Dec 2-20, never used before.
# Downloaded only with --confirm; evaluated once, at the end.
CONFIRM_DAYS = [
    "2013-12-02", "2013-12-03", "2013-12-04", "2013-12-05", "2013-12-06",
    "2013-12-09", "2013-12-10", "2013-12-11", "2013-12-12", "2013-12-13",
    "2013-12-16", "2013-12-17", "2013-12-18", "2013-12-19", "2013-12-20",
]


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def _retry(fn, what: str, tries: int = 8):
    """Harvard Dataverse sometimes answers 404/5xx for a while; back off 30 s, 60 s, ... (max 10 min)."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                raise
            wait = min(30 * 2 ** i, 600)
            print(f"{what}: {e!r}; retrying in {wait} s", flush=True)
            time.sleep(wait)


def file_ids() -> dict[str, int]:
    req = urllib.request.Request(f"{API}/datasets/:persistentId/?persistentId={DOI}", headers=UA)

    def get():
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)
    meta = _retry(get, "dataset metadata")
    ids = {}
    for f in meta["data"]["latestVersion"]["files"]:
        name = f["dataFile"]["filename"]  # sms-call-internet-<mi|tn>-2013-11-01.txt
        ids[name.removeprefix(f"sms-call-internet-{PREFIX}-").removesuffix(".txt")] = f["dataFile"]["id"]
    return ids


def signed_url(file_id: int, email: str) -> str:
    body = json.dumps({"guestbookResponse": {"email": email, "name": os.environ.get("DATAVERSE_NAME", ""),
                                             "institution": os.environ.get("DATAVERSE_INSTITUTION", ""),
                                             "position": "Student", "answers": []}}).encode()
    req = urllib.request.Request(f"{API}/access/datafile/{file_id}", data=body, method="POST",
                                 headers={"Content-Type": "application/json", **UA})
    with urllib.request.urlopen(req) as r:
        return json.load(r)["data"]["signedUrl"]


def aggregate(path: Path) -> np.ndarray:
    df = pd.read_csv(path, sep="\t", header=None,
                     names=["cell", "t", "cc", "sms_in", "sms_out", "call_in", "call_out", "internet"],
                     dtype={"cell": np.int32, "t": np.int64}, na_filter=True).fillna(0.0)
    slot = ((df["t"] - df["t"].min()) // 600_000).astype(np.int32)
    if slot.max() >= N_SLOTS:
        raise ValueError(f"{path.name}: unexpected slot {slot.max()}")
    arr = np.zeros((N_CELLS, N_SLOTS, 3), dtype=np.float64)
    cell = df["cell"].to_numpy() - 1
    s = slot.to_numpy()
    np.add.at(arr, (cell, s, 0), (df["sms_in"] + df["sms_out"]).to_numpy())
    np.add.at(arr, (cell, s, 1), (df["call_in"] + df["call_out"]).to_numpy())
    np.add.at(arr, (cell, s, 2), df["internet"].to_numpy())
    return arr.astype(np.float32)


def fetch_day(day: str, fid: int, email: str) -> str:
    out = OUT / f"{day}.npy"
    if out.exists():
        return f"{day}: cached"
    raw = RAW / f"{day}.txt"
    for attempt in range(5):
        if attempt:
            time.sleep(60 * attempt)   # the server is often briefly unavailable
        try:
            url = signed_url(fid, email)
            subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "--retry-delay", "20",
                            "-o", str(raw), url], check=True)
            arr = aggregate(raw)
            np.save(out, arr)
            raw.unlink(missing_ok=True)
            return f"{day}: ok ({arr.sum(axis=(0, 1)).round(0).tolist()})"
        except Exception as e:  # noqa: BLE001 - retry any network/parse failure
            err = e
            raw.unlink(missing_ok=True)
    return f"{day}: FAILED {err!r}"


def main() -> None:
    load_env()
    email = os.environ.get("DATAVERSE_EMAIL")
    if not email:
        sys.exit("Set DATAVERSE_EMAIL in .env (required by the dataset guestbook).")
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ids = file_ids()
    days = CONFIRM_DAYS if "--confirm" in sys.argv[1:] else DAYS
    workers = int(os.environ.get("DL_WORKERS", "4"))
    failed = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch_day, d, ids[d], email) for d in days]
        for f in as_completed(futs):
            res = f.result()
            failed += "FAILED" in res
            print(res, flush=True)
    if failed:
        sys.exit(f"{failed} day(s) failed; re-run to retry (finished days are cached).")


if __name__ == "__main__":
    main()
