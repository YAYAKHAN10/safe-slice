#!/usr/bin/env bash
# Amendment v2.6: recalibrate EFF on the two-ray channel, one development closed-loop run, pass criterion.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
echo "$(date '+%F %T') recalibrate EFF (two-ray)"
cp runs/ns3_v2_eff.json runs/ns3_v2_eff_3gppfading.json
$PY ns3_closed_loop.py calibrate --procs 4 || { echo "calibrate FAILED"; exit 1; }
for f in results/ns3_closed_loop_dev.csv results/ns3_closed_loop_dev_flowref.csv; do [ -f "$f" ] && mv "$f" "${f%.csv}_v24b.csv"; done
echo "$(date '+%F %T') development closed-loop run (4 validation surges)"
$PY ns3_closed_loop.py run --split dev --episodes 4 --procs 4 2>&1 | grep -vE "Warning|a.join" || { echo "dev run FAILED"; exit 1; }
echo "$(date '+%F %T') pass criterion"
$PY ns3_closed_loop.py check --procs 4
echo "$(date '+%F %T') DONE"
