#!/usr/bin/env bash
# Main confirmatory run (ANALYSIS_PLAN_v2 §5–6): waits for the Step 4 training, checks every model exists,
# then for Milan and Trentino: confirm.py run (sealed splits, M/M/1 + mismatch), theorem2 (C7), report.
#   nohup caffeinate -ims bash scripts/run_confirm_main.sh <train_v2.sh pid> > logs/confirm_main.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
# one thread per worker: scikit-learn's OpenMP (MPC forecaster) and BLAS would otherwise start a thread per core
# in each of the 6 workers (speed only; predictions are deterministic)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [ -n "${1:-}" ]; then
  echo "$(date '+%F %T') waiting for training (pid $1)"
  while kill -0 "$1" 2>/dev/null; do sleep 30; done
fi
MISSING=$($PY - <<'EOF'
from safeslice.common import ROOT, SEEDS, V2_ALGOS
miss = [str(p) for ds in ["", "trentino"] for a in V2_ALGOS for s in SEEDS
        if not (p := ROOT / "runs" / ds / a / f"seed{s}" / "model.pt").exists()]
print(len(miss))
EOF
)
[ "$MISSING" = "0" ] || { echo "$(date '+%F %T') $MISSING trained models missing: confirmatory run NOT started"; exit 1; }
echo "$(date '+%F %T') all 120 new models present"
export SAFESLICE_CONFIRM=1
for ds in milan trentino; do
  echo "$(date '+%F %T') == $ds: confirm.py run"
  SAFESLICE_DATASET=$ds $PY confirm.py run --workers 6 > "logs/confirm_run_${ds}.log" 2>&1 || { echo "run $ds FAILED"; continue; }
  echo "$(date '+%F %T') == $ds: theorem2"
  SAFESLICE_DATASET=$ds $PY confirm.py theorem2 > "logs/confirm_theorem2_${ds}.log" 2>&1 || echo "theorem2 $ds FAILED"
  echo "$(date '+%F %T') == $ds: report"
  SAFESLICE_DATASET=$ds $PY confirm.py report > "logs/confirm_report_${ds}.log" 2>&1 || echo "report $ds FAILED"
  tail -25 "logs/confirm_report_${ds}.log"
done
echo "$(date '+%F %T') DONE"
