#!/usr/bin/env bash
# Build the sealed confirmatory splits (journal v2, ANALYSIS_PLAN_v2.md) for Milan and Trentino.
# Unattended and resumable (finished days are cached). Keep the Mac awake while it runs:
#   nohup caffeinate -ims bash scripts/build_confirm.sh > logs/confirm_build.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
LOG=logs
mkdir -p "$LOG" data/processed/confirm

echo "== $(date '+%F %T') start"
shasum -a 256 data/processed/slices.npz data/processed/trentino.npz > "$LOG/split_hashes_before_confirm.txt"

for ds in milan trentino; do
  echo "== $(date '+%F %T') download $ds (15 confirmatory days)"
  # Dataverse has intermittent outages: keep retrying for up to ~6 h (finished days are cached).
  for try in $(seq 1 24); do
    DL_WORKERS=2 SAFESLICE_DATASET=$ds $PY data/download.py --confirm && break
    [ "$try" = 24 ] && { echo "FAILED: download $ds after $try attempts"; exit 1; }
    echo "$(date '+%F %T') download $ds attempt $try incomplete; retrying in 15 min"; sleep 900
  done
  echo "== $(date '+%F %T') build $ds"
  SAFESLICE_DATASET=$ds $PY data/build_dataset.py --confirm
done

echo "== $(date '+%F %T') checks"
shasum -a 256 data/processed/slices.npz data/processed/trentino.npz > "$LOG/split_hashes_after_confirm.txt"
diff "$LOG/split_hashes_before_confirm.txt" "$LOG/split_hashes_after_confirm.txt" \
  && echo "existing splits unchanged: OK"
$PY - <<'EOF'
import json
for ds, ref in [("milan", "slices.json"), ("trentino", "trentino.json")]:
    a = json.load(open(f"data/processed/{ref}")); b = json.load(open(f"data/processed/confirm/{ds}.json"))
    assert a["id_sites"] == b["id_sites"] and a["hot_sites"] == b["hot_sites"], ds
    print(f"{ds}: same ID and unseen sites as the development splits: OK")
EOF
shasum -a 256 data/processed/confirm/*.npz | tee "$LOG/confirm_hashes.txt"
echo "== $(date '+%F %T') DONE"
