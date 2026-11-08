#!/usr/bin/env bash
# Safe-Slice: one-command setup + run on Linux/macOS. Needs Python 3.10+ (tested on 3.12).
# Uses the bundled dataset and trained models, so no download or training is needed.
set -e
cd "$(dirname "$0")"
[ -x .venv/bin/python ] || python3 -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt
echo "[tests]";       .venv/bin/python -m pytest -q tests
echo "[evaluate]";    .venv/bin/python evaluate.py
echo "[llm + report]"
.venv/bin/python evaluate_llm.py || echo "LLM step skipped - see README"
.venv/bin/python make_report.py
echo "Done. Results: results/summary.md and results/figures/"
