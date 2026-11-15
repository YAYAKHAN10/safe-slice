@echo off
REM Safe-Slice: one-click setup + run on Windows. Needs Python 3.10+ (tested on 3.12).
REM Uses the bundled dataset and trained models, so no download or training is needed.
cd /d "%~dp0"

if not exist .venv\Scripts\python.exe (
    echo [1/5] Creating virtual environment...
    py -3 -m venv .venv 2>nul || python -m venv .venv || (echo Python not found. Install Python 3.12 from python.org & pause & exit /b 1)
)
echo [2/5] Installing packages (first run only takes a few minutes)...
.venv\Scripts\python -m pip install -q --upgrade pip
.venv\Scripts\python -m pip install -q -r requirements.txt || (echo pip install failed & pause & exit /b 1)

echo [3/5] Unit tests...
.venv\Scripts\python -m pytest -q tests || (pause & exit /b 1)

echo [4/5] Evaluating all trained methods on all test splits...
.venv\Scripts\python evaluate.py || (pause & exit /b 1)

echo [5/5] LLM experiments (replayed from results\llm_cache.jsonl, no API key needed) and report...
.venv\Scripts\python evaluate_llm.py --per-split 4 --only "Safe-Slice (LLM planner)" || (pause & exit /b 1)
.venv\Scripts\python evaluate_llm.py --per-split 1 --splits id_test --only "LLM-only [1],[2] (no verifier)" || (pause & exit /b 1)
.venv\Scripts\python evaluate_intents.py --models openai/gpt-oss-20b,openai/gpt-oss-120b,qwen/qwen3.8-27b
.venv\Scripts\python sensitivity.py
.venv\Scripts\python make_report.py

echo.
echo Done. Results: results\summary.md and results\figures\
pause
