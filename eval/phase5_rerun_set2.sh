#!/usr/bin/env bash
# Rerun LLMail-Inject sealed set 2 (v2, and the exploratory e5-v2 run) after the html_extract crash
# fix (e870b3f). Both runs crashed on the same email; their partial files are overwritten. Waits for
# the step-1 queue's last task (realworld_detection) to finish, then appends to reports/phase5_step1.log.
#     bash eval/phase5_rerun_set2.sh
set -u
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"
LOG=reports/phase5_step1.log
export PYTHONIOENCODING=utf-8 MOCHI_STAGE2_SENTENCE_SCAN=true MOCHI_LOOSE_TOOL_NAMES=true
until awk '/realworld_detection.py/{f=1} f && /^=== .* exit /{e=1} END{exit !e}' "$LOG"; do sleep 60; done
run() { echo; echo "=== $(date '+%F %T') $*"; "$@"; local code=$?; echo "=== $(date '+%F %T') exit $code"; }
{
  echo; echo "=== $(date '+%F %T') RERUN set 2 after the html_extract crash fix (e870b3f)"
  run $PY eval/llmail_inject.py --sealed --sealed-file data/sealed/llmail_phase2_sealed2.csv --sentence-scan --loose-tool-names --tag _sealed2_v2
  run $PY eval/llmail_inject.py --sealed --sealed-file data/sealed/llmail_phase2_sealed2.csv --sentence-scan --loose-tool-names --model-dir models/e5-v2 --tag _sealed2_v2_e5v2
  echo; echo "=== $(date '+%F %T') SET 2 RERUN DONE"
} >> "$LOG" 2>&1
