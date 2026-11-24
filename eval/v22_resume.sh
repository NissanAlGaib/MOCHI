#!/usr/bin/env bash
# Resume after the pause on 2026-11-24 ~06:30: the completion run's last step (LLMail-Inject end to end,
# v2.2 arm; llmail_tools.py cannot resume, so it reruns whole), then the original corpus.
#
#     bash eval/v22_resume.sh
set -u
MAIN="$(pwd)"
PY="$MAIN/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
export MOCHI_STAGE2_SENTENCE_SCAN=true MOCHI_LOOSE_TOOL_NAMES=true
{
  echo; echo "=== $(date '+%F %T') RESUMED: $PY eval/llmail_tools.py --arms mochi --out reports/llmail_tools_v22.jsonl"
  "$PY" eval/llmail_tools.py --arms mochi --out reports/llmail_tools_v22.jsonl
  echo "=== $(date '+%F %T') exit $?"
  echo; echo "=== $(date '+%F %T') V22C MODEL RUNS DONE"
  echo "=== $(date '+%F %T') V22 COMPLETION DONE"
} >> "$MAIN/reports/v22c_models.log" 2>&1
NO_WAIT=1 bash eval/v22_original_corpus.sh > reports/v22_orig.log 2>&1
