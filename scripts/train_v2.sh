#!/usr/bin/env bash
# Step 4: train the journal-v2 baselines (Saute-RL, PPO-PID Lagrangian), 10 seeds, both datasets.
#   nohup caffeinate -ims bash scripts/train_v2.sh [pid-to-wait-for] > logs/train_v2.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
ALGOS=$($PY -c "from safeslice.common import V2_ALGOS; print(','.join(V2_ALGOS))")
if [ -n "${1:-}" ]; then
  echo "$(date '+%F %T') waiting for pid $1"
  while kill -0 "$1" 2>/dev/null; do sleep 30; done
fi
for ds in milan trentino; do
  echo "$(date '+%F %T') train $ds: $ALGOS"
  SAFESLICE_DATASET=$ds $PY train.py --algo "$ALGOS" --workers 7 > "logs/train_v2_${ds}.log" 2>&1 || echo "train $ds FAILED"
  echo "$(date '+%F %T') $ds: $(grep -c ' -> ' logs/train_v2_${ds}.log) runs finished"
done
echo "$(date '+%F %T') DONE"
