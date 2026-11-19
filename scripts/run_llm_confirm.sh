#!/usr/bin/env bash
# Confirmatory LLM claims C3/C4 (ANALYSIS_PLAN_v2 amendment v2.5). Waits for the sealed Milan split, then runs
# one process per model in parallel (separate rate limits), then the C3 closed loop and the report.
#   nohup caffeinate -ims bash scripts/run_llm_confirm.sh > logs/llm_confirm.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export SAFESLICE_CONFIRM=1
echo "$(date '+%F %T') waiting for data/processed/confirm/milan.npz"
while [ ! -f data/processed/confirm/milan.npz ] || [ ! -f data/processed/confirm/milan.json ]; do sleep 30; done
sleep 10   # let the writer finish
echo "$(date '+%F %T') sealed Milan split present: $(shasum -a 256 data/processed/confirm/milan.npz)"

$PY confirm_llm.py model --model openai/gpt-oss-20b --planner > logs/llm_confirm_gpt-oss-20b.log 2>&1 &
P1=$!
$PY confirm_llm.py model --model openai/gpt-oss-120b > logs/llm_confirm_gpt-oss-120b.log 2>&1 &
P2=$!
$PY confirm_llm.py model --model qwen/qwen3.8-27b > logs/llm_confirm_qwen3.8-27b.log 2>&1 &
P3=$!
FAIL=0
for p in $P1 $P2 $P3; do wait $p || FAIL=1; done
echo "$(date '+%F %T') model runs finished (fail=$FAIL)"
tail -2 logs/llm_confirm_*.log

echo "$(date '+%F %T') C3 closed loop (10 seeds, no API calls)"
$PY confirm_llm.py closed > logs/llm_confirm_closed.log 2>&1 || { echo "closed loop FAILED"; FAIL=1; }
$PY confirm_llm.py report > logs/llm_confirm_report.log 2>&1
cat logs/llm_confirm_report.log
echo "$(date '+%F %T') DONE (fail=$FAIL)"
