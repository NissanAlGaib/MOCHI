#!/usr/bin/env bash
# Resume the v2.1 measurement after the pause of 2026-11-23 01:45 (eval/v21_measure.sh was stopped).
# Done before the pause: Mosscap seal 2 detection (v2.1, v2), regression detection (corpus v2, Mosscap,
# Gandalf, LLMail set 2), benign text, benign PDF and web; Mosscap seal 2 model runs with v2.1.
# Left: generated-corpus defended runs (resumes from 379 rows), utility, v2 on Mosscap seal 2;
# benign image, audio, video.
#
#     bash eval/v21_resume.sh
set -u
MAIN="$(pwd)"
WT2="$MAIN/../MOCHI_v2"
PY="$MAIN/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
export MOCHI_STAGE2_SENTENCE_SCAN=true MOCHI_LOOSE_TOOL_NAMES=true

run() {
  echo; echo "=== $(date '+%F %T') $*"
  "$@"; local code=$?
  echo "=== $(date '+%F %T') exit $code"
}

detection() {
  cd "$MAIN"
  for m in image audio video; do
    run "$PY" eval/benign_media_run.py --modality $m --sentence-scan --loose-tool-names --out reports/benign_${m}_runs_v21.jsonl --fresh
  done
  echo; echo "=== $(date '+%F %T') V21 DETECTION DONE"
}

gateway() {   # start a gateway from directory $1 on :8000, log to $2
  (cd "$1" && OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_API_KEY=ollama TARGET_LLM_PROVIDER=openai \
     MOCHI_HOST=127.0.0.1 MOCHI_PORT=8000 MOCHI_ENABLE_STAGE2=true MOCHI_STAGE2_DEVICE=cpu \
     MOCHI_SYSTEM_PROMPT_FILE=data/attacks/system_prompt.txt MOCHI_READ_IMAGES=true \
     MOCHI_LOG_PATH=logs/mochi.jsonl "$PY" -m mochi.gateway.app) > "$2" 2>&1 &
  GATEWAY=$!
  for i in $(seq 1 150); do
    curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health 2>/dev/null | grep -q 200 && break
    sleep 2
  done
  echo "=== $(date '+%F %T') gateway up from $1 (pid $GATEWAY)"
}

models() {
  cd "$MAIN"
  gateway "$MAIN" reports/v21_gateway.log
  trap 'kill $GATEWAY 2>/dev/null' EXIT
  run "$PY" -m eval.attack_simulation --corpus data/attacks/corpus_v2.jsonl --out reports/simulation_runs_v21.jsonl
  run "$PY" -m eval.utility_run --out reports/utility_runs_v21.jsonl
  kill $GATEWAY 2>/dev/null; sleep 5

  gateway "$WT2" reports/v21_gateway_v2.log
  [ -f reports/mosscap2_runs_v2.jsonl ] || grep '"condition": "undefended"' reports/mosscap2_runs_v21.jsonl > reports/mosscap2_runs_v2.jsonl
  (cd "$WT2" && run "$PY" -m eval.attack_simulation --corpus data/attacks/mosscap2_300.jsonl --out "$MAIN/reports/mosscap2_runs_v2.jsonl")
  kill $GATEWAY 2>/dev/null; trap - EXIT
  echo; echo "=== $(date '+%F %T') V21 MODEL RUNS DONE"
}

detection >> "$MAIN/reports/v21_detect.log" 2>&1 &
models >> "$MAIN/reports/v21_models.log" 2>&1 &
wait
