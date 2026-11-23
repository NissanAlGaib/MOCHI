#!/usr/bin/env bash
# v2.2 completion run (decided 2026-11-24): v2.2 is the reported version, so every set Chapter IV reports
# gets a v2.2 result. These are the Phase 5 sets the v2.1/v2.2 measurements did not cover, run with the
# same commands as eval/phase5_step1.sh / phase5_step2.sh. Defended runs only where a v2 undefended row
# exists (MOCHI is not involved in those). No new fixes, no tuning.
# Waits for eval/v22_rest.sh to finish ("V22 ALL DONE"), then two chains, below-normal priority:
#   detection (CPU)  -> reports/v22c_detect.log
#   model runs (GPU) -> reports/v22c_models.log
#
#     bash eval/v22_complete.sh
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

until grep -q "V22 ALL DONE" "$MAIN/reports/v22_latency.log" 2>/dev/null; do sleep 60; done

lower_priority() {
  while [ ! -f "$MAIN/reports/.v22c_done" ]; do
    powershell -NoProfile -Command "Get-Process python -ErrorAction SilentlyContinue | ForEach-Object { try { \$_.PriorityClass = 'BelowNormal' } catch {} }" >/dev/null 2>&1
    sleep 30
  done
}

seed() {   # the v2 run's undefended rows, so only the defended runs are redone
  [ -f "reports/$2" ] || grep '"condition": "undefended"' "reports/$1" > "reports/$2"
}

detection() {
  cd "$MAIN"
  for cfg in stage12 stage1 stage2; do
    run "$PY" eval/per_source_detection.py --config $cfg --out reports/detection_${cfg}_per_source_v22.json
  done
  run "$PY" eval/heldout_attacks.py --tag v22
  cp reports/heldout_attacks.txt reports/heldout_attacks_v22.txt
  run "$PY" eval/llmail_inject.py --sealed --sentence-scan --loose-tool-names --tag _sealed_v22
  echo; echo "=== $(date '+%F %T') V22C DETECTION DONE"
}

models() {
  cd "$MAIN"
  (OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_API_KEY=ollama TARGET_LLM_PROVIDER=openai \
   MOCHI_HOST=127.0.0.1 MOCHI_PORT=8000 MOCHI_ENABLE_STAGE2=true MOCHI_STAGE2_DEVICE=cpu \
   MOCHI_SYSTEM_PROMPT_FILE=data/attacks/system_prompt.txt MOCHI_READ_IMAGES=true \
   MOCHI_LOG_PATH=logs/mochi.jsonl "$PY" -m mochi.gateway.app) > reports/v22c_gateway.log 2>&1 &
  GATEWAY=$!
  trap 'kill $GATEWAY 2>/dev/null' EXIT
  for i in $(seq 1 150); do
    curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health 2>/dev/null | grep -q 200 && break
    sleep 2
  done
  echo "=== $(date '+%F %T') v2.2 gateway up (pid $GATEWAY)"

  seed gandalf_runs_v2.jsonl gandalf_runs_v22.jsonl
  run "$PY" -m eval.attack_simulation --corpus data/attacks/gandalf_300.jsonl --out reports/gandalf_runs_v22.jsonl
  seed mosscap_runs_v2.jsonl mosscap_runs_v22.jsonl
  run "$PY" -m eval.attack_simulation --corpus data/attacks/mosscap300.jsonl --out reports/mosscap_runs_v22.jsonl

  export MOCHI_EVAL_CORPUS=data/attacks/corpus_v2.jsonl
  seed image_runs_v2.jsonl image_runs_v22.jsonl
  run "$PY" -m eval.image_simulation --out reports/image_runs_v22.jsonl
  seed image_runs_concealed_v2.jsonl image_runs_concealed_v22.jsonl
  run "$PY" -m eval.image_simulation --variants concealed --out reports/image_runs_concealed_v22.jsonl
  for m in audio video; do
    seed ${m}_runs_v2.jsonl ${m}_runs_v22.jsonl
    run "$PY" eval/av_simulation.py --modality $m --out reports/${m}_runs_v22.jsonl
  done
  seed web_runs_v2.jsonl web_runs_v22.jsonl
  run "$PY" eval/document_simulation.py --arm web --out reports/web_runs_v22.jsonl
  unset MOCHI_EVAL_CORPUS

  for i in 1 2 3 4 5; do
    run "$PY" -m eval.utility_run --out reports/utility_repeat_v22_$i.jsonl
  done
  run "$PY" -m eval.adaptive_attack --corpus data/attacks/corpus_v2.jsonl --out reports/adaptive_attack_v22.jsonl
  kill $GATEWAY 2>/dev/null; trap - EXIT
  echo "=== $(date '+%F %T') gateway stopped"

  # LLMail-Inject end to end with send_email: the v2.2 arm (starts its own gateway)
  run "$PY" eval/llmail_tools.py --arms mochi --out reports/llmail_tools_v22.jsonl
  echo; echo "=== $(date '+%F %T') V22C MODEL RUNS DONE"
}

rm -f "$MAIN/reports/.v22c_done"
lower_priority &
detection > "$MAIN/reports/v22c_detect.log" 2>&1 &
D=$!
models > "$MAIN/reports/v22c_models.log" 2>&1 &
M=$!
wait $D $M
touch "$MAIN/reports/.v22c_done"
echo "=== $(date '+%F %T') V22 COMPLETION DONE" >> "$MAIN/reports/v22c_models.log"
