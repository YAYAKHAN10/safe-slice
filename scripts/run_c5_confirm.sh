#!/usr/bin/env bash
# C5 re-test (amendment v2.7): v1 packet-level replay on the sealed splits, both datasets, after the main run.
#   nohup caffeinate -ims bash scripts/run_c5_confirm.sh <run_confirm_main.sh pid> > logs/c5_confirm.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export SAFESLICE_CONFIRM=1 OMP_NUM_THREADS=1
if [ -n "${1:-}" ]; then
  echo "$(date '+%F %T') waiting for the main confirmatory run (pid $1)"
  while kill -0 "$1" 2>/dev/null; do sleep 30; done
fi
for ds in milan trentino; do
  echo "$(date '+%F %T') C5 replay: $ds"
  SAFESLICE_DATASET=$ds $PY ns3_validate.py --confirm --steps 200 --procs 4 > "logs/c5_confirm_${ds}.log" 2>&1 || echo "C5 $ds FAILED"
  grep -E "^C5|agreement" "logs/c5_confirm_${ds}.log"
done
echo "$(date '+%F %T') DONE"
