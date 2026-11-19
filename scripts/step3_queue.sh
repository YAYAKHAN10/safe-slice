#!/usr/bin/env bash
# Step 3 jobs on development data, run after the v2.1 repair validation finishes (CPU contention).
#   nohup caffeinate -ims bash scripts/step3_queue.sh <pid-to-wait-for> > logs/step3_queue.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
WAIT_PID=${1:-}
if [ -n "$WAIT_PID" ]; then
  echo "$(date '+%F %T') waiting for pid $WAIT_PID"
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
fi

echo "$(date '+%F %T') closed-loop ns-3 development run (4 validation surge episodes)"
$PY ns3_closed_loop.py run --split dev --episodes 4 --procs 5 > logs/ns3_closed_loop_dev.log 2>&1 \
  && tail -12 logs/ns3_closed_loop_dev.log || echo "closed-loop dev run FAILED (see logs/ns3_closed_loop_dev.log)"

for mode in mismatch aware; do
  for ds in milan trentino; do
    echo "$(date '+%F %T') evaluate: URLLC $mode, $ds (development splits)"
    SAFESLICE_URLLC=$mode SAFESLICE_DATASET=$ds $PY evaluate.py > "logs/evaluate_urllc_${mode}_${ds}.log" 2>&1 \
      || echo "evaluate $mode $ds FAILED"
  done
done
echo "$(date '+%F %T') DONE"
