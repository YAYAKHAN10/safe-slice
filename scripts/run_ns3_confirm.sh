#!/usr/bin/env bash
# Registered closed-loop ns-3 run (C10; ANALYSIS_PLAN_v2 v2.2/v2.3/v2.4/v2.6) on the sealed data, Milan and
# Trentino in parallel (4 ns-3 processes each). Only launched after the v2.6 development check was INFORMATIVE
# and reported. Optional arguments: pids to wait for first (so it starts once the CPU is free).
#   nohup caffeinate -ims bash scripts/run_ns3_confirm.sh [pid ...] > logs/ns3_confirm.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
grep -q "D3 development check (amendment v2.6): INFORMATIVE" logs/ns3_devcheck_v26.log \
  || { echo "development check not INFORMATIVE: sealed closed loop not run"; exit 1; }
for p in "$@"; do
  echo "$(date '+%F %T') waiting for pid $p"
  while kill -0 "$p" 2>/dev/null; do sleep 30; done
done
export SAFESLICE_CONFIRM=1
echo "$(date '+%F %T') sealed closed loop: milan + trentino in parallel"
SAFESLICE_DATASET=milan $PY ns3_closed_loop.py run --split confirm --procs 4 > logs/ns3_confirm_milan.log 2>&1 &
M=$!
SAFESLICE_DATASET=trentino $PY ns3_closed_loop.py run --split confirm --procs 4 > logs/ns3_confirm_trentino.log 2>&1 &
T=$!
wait $M; echo "$(date '+%F %T') milan exit $?"
wait $T; echo "$(date '+%F %T') trentino exit $?"
for ds in milan trentino; do echo "== $ds"; grep -vE "Warning|a.join" logs/ns3_confirm_$ds.log | tail -16; done
echo "$(date '+%F %T') DONE"
