#!/usr/bin/env bash
# EXPLORATORY sweep extension (ANALYSIS_PLAN_v2 amendment v2.8): train the tighter limits, evaluate only the new
# points on the sealed splits (M/M/1), then the exploratory matched-reward analysis. Registered verdicts unchanged.
#   nohup caffeinate -ims bash scripts/run_sweep_ext.sh > logs/sweep_ext.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
ALGOS=$($PY -c "from safeslice.common import EXT_ALGOS; print(','.join(EXT_ALGOS))")
for ds in milan trentino; do
  echo "$(date '+%F %T') train $ds: $ALGOS"
  SAFESLICE_DATASET=$ds $PY train.py --algo "$ALGOS" --workers 7 > "logs/train_ext_${ds}.log" 2>&1 || { echo "train $ds FAILED"; exit 1; }
  echo "$(date '+%F %T') $ds: $(grep -c ' -> ' logs/train_ext_${ds}.log)/80 runs"
done
export SAFESLICE_CONFIRM=1
for ds in milan trentino; do
  echo "$(date '+%F %T') extend (sealed, exploratory): $ds"
  SAFESLICE_DATASET=$ds $PY confirm.py extend --workers 7 > "logs/sweep_ext_eval_${ds}.log" 2>&1 || echo "extend $ds FAILED"
done
for ds in milan trentino; do
  SAFESLICE_DATASET=$ds $PY confirm.py explore > "logs/sweep_ext_report_${ds}.log" 2>&1 || echo "explore $ds FAILED"
done
cat logs/sweep_ext_report_trentino.log
echo "$(date '+%F %T') DONE"
