#!/usr/bin/env bash
# Finish the v2.2 evaluation in parallel (2026-11-23 23:05). eval/v22_measure.sh ran its steps one after
# another; its model queue is done, and its detection queue was stopped at the benign-image check, which
# was left running. The rest now runs as two chains at once, below-normal priority:
#   A: benign audio, benign video, long-document false positives  -> reports/v22_detect_a.log
#   B: WAInjectBench images                                         -> reports/v22_detect_b.log
# Latency waits for both chains and the benign-image check, then runs alone at normal priority.
#
#     bash eval/v22_rest.sh
set -u
MAIN="$(pwd)"
PY="$MAIN/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
export MOCHI_STAGE2_SENTENCE_SCAN=true MOCHI_LOOSE_TOOL_NAMES=true

run() {
  echo; echo "=== $(date '+%F %T') $*"
  "$@"; local code=$?
  echo "=== $(date '+%F %T') exit $code"
}

running() {   # is any evaluation python process still alive?
  powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match '$1' }).Count" 2>/dev/null | tr -d '\r'
}

lower_priority() {
  while [ ! -f "$MAIN/reports/.v22_rest_done" ]; do
    powershell -NoProfile -Command "Get-Process python -ErrorAction SilentlyContinue | ForEach-Object { try { \$_.PriorityClass = 'BelowNormal' } catch {} }" >/dev/null 2>&1
    sleep 30
  done
}

chain_a() {
  cd "$MAIN"
  for m in audio video; do
    run "$PY" eval/benign_media_run.py --modality $m --sentence-scan --loose-tool-names --out reports/benign_${m}_runs_v22.jsonl --fresh
  done
  run "$PY" eval/long_document_fpr.py --out reports/long_document_fpr_v22.json
  echo "=== $(date '+%F %T') CHAIN A DONE"
}

chain_b() {
  cd "$MAIN"
  run "$PY" eval/realworld_detection.py --arms wainject_images --out reports/realworld_v22_images.jsonl
  echo "=== $(date '+%F %T') CHAIN B DONE"
}

rm -f "$MAIN/reports/.v22_rest_done"
lower_priority &
chain_a > "$MAIN/reports/v22_detect_a.log" 2>&1 &
A=$!
chain_b > "$MAIN/reports/v22_detect_b.log" 2>&1 &
B=$!
wait $A $B
# the benign-image check started by v22_measure.sh
while [ "$(running 'benign_media_run.py --modality image')" != "0" ]; do sleep 60; done
touch "$MAIN/reports/.v22_rest_done"
sleep 35

{
  echo; echo "=== $(date '+%F %T') LATENCY v2.2, nothing else running"
  run "$PY" eval/latency_overhead.py
  cp reports/latency_overhead.json reports/latency_overhead_v22.json
  echo; echo "=== $(date '+%F %T') V22 ALL DONE"
} >> "$MAIN/reports/v22_latency.log" 2>&1
