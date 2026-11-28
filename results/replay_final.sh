#!/usr/bin/env bash
# Replay every test run OFFLINE on the final code (saved LLM answers only, no API cost).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}   # Windows. macOS/Linux: PY=.venv/bin/python bash results/...
[ -x "$PY" ] || [ -x "$PY.exe" ] || PY=.venv/bin/python
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_PROGRESS_BARS=1
W=8
$PY -m memlab.eval.run --split test --systems P,B3,B2,B1,B0 --window 6 --tag final_main --keep-cards --offline --workers $W
$PY -m memlab.eval.run --split test --systems P,B3,B2,B1,B0 --window 0 --tag final_newroom --offline --workers $W
$PY -m memlab.eval.run --split test --systems P-soft,P-nopolicy,P-noguard,P-framepm,P-char3,P-char2,P-bm25,P-dense,P-nodecay,P-norerank --tag final_ablation --offline --workers $W
$PY -m memlab.eval.run --split test --systems P,B3,B1 --scale all --scenarios s07,s10,s13,s16,s19,s22,s25,s28 --tag final_scale3k --offline --workers $W
