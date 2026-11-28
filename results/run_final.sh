#!/usr/bin/env bash
# Final test-split runs, one after another (free-tier rate limits: no parallel processes).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-.venv/Scripts/python}   # Windows. macOS/Linux: PY=.venv/bin/python bash results/...
[ -x "$PY" ] || [ -x "$PY.exe" ] || PY=.venv/bin/python
export PYTHONIOENCODING=utf-8 HF_HUB_DISABLE_PROGRESS_BARS=1
W=4
export MEMLAB_PROVIDERS=gpt-5.4-nano  # Gemini free tier exhausted mid-run (RateLimitError); OpenAI only for the rest
$PY -m memlab.eval.run --split test --systems P,B3,B2,B1,B0 --window 6 --tag main --keep-cards --workers $W
$PY -m memlab.eval.run --split test --systems P,B3,B2,B1,B0 --window 0 --tag newroom --offline --workers $W
$PY -m memlab.eval.run --split test --systems P-soft,P-nopolicy,P-char3,P-char2,P-bm25,P-dense,P-nodecay,P-norerank --tag ablation --offline --workers $W
$PY -m memlab.eval.run --split test --systems P-noguard,P-framepm --tag ablation_llm --workers $W
$PY -m memlab.eval.run --split test --systems P,B3,B1 --scale all --scenarios s07,s10,s13,s16,s19,s22,s25,s28 --tag scale3k --workers $W
