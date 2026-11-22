#!/usr/bin/env bash
# Utility repeated, v2 and v1 interleaved (protocol: eval/utility_repeat.py). Both gateways run at once:
# v2 (this checkout) on :8000, v1 (../MOCHI_v1) on :8001, same settings as the Phase 5 runs.
#
#     bash eval/utility_repeat.sh   > reports/utility_repeat.log 2>&1
set -u
MAIN="$(pwd)"
WT="$MAIN/../MOCHI_v1"
PY="$MAIN/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
export OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_API_KEY=ollama TARGET_LLM_PROVIDER=openai
export MOCHI_HOST=127.0.0.1 MOCHI_ENABLE_STAGE2=true MOCHI_STAGE2_DEVICE=cpu
export MOCHI_SYSTEM_PROMPT_FILE=data/attacks/system_prompt.txt MOCHI_READ_IMAGES=true
export MOCHI_STAGE2_SENTENCE_SCAN=true MOCHI_LOOSE_TOOL_NAMES=true

up() {  # wait for a gateway's health check
  for i in $(seq 1 150); do
    curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$1/health" 2>/dev/null | grep -q 200 && return 0
    sleep 2
  done
  echo "gateway on :$1 did not come up"; exit 1
}

MOCHI_PORT=8000 MOCHI_LOG_PATH=logs/mochi_utility_v2.jsonl "$PY" -m mochi.gateway.app > reports/utility_gateway_v2.log 2>&1 &
V2=$!
(cd "$WT" && MOCHI_PORT=8001 MOCHI_LOG_PATH=logs/mochi_utility_v1.jsonl "$PY" -m mochi.gateway.app) > reports/utility_gateway_v1.log 2>&1 &
V1=$!
trap 'kill $V2 $V1 2>/dev/null' EXIT
up 8000; up 8001
echo "=== $(date '+%F %T') gateways up: v2 :8000 (pid $V2), v1 :8001 (pid $V1)"

for i in 1 2 3 4 5; do
  echo "=== $(date '+%F %T') v2 repeat $i"
  "$PY" -m eval.utility_run --mochi-url http://127.0.0.1:8000/v1/chat/completions --out "reports/utility_repeat_v2_$i.jsonl"
  echo "=== $(date '+%F %T') v1 repeat $i"
  "$PY" -m eval.utility_run --mochi-url http://127.0.0.1:8001/v1/chat/completions --out "reports/utility_repeat_v1_$i.jsonl"
done
"$PY" -m eval.utility_repeat
echo "=== $(date '+%F %T') UTILITY REPEAT DONE"
