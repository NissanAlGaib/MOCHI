#!/usr/bin/env bash
# Phase 5, steps 2-4: runs against real models, through a v2 gateway this script starts on :8000.
# v2 configuration = config defaults (sentence scan, loose tool names, datamarking, hidden content
# not forwarded, images kept and re-encoded for vision models, tool-call guard, system-prompt value
# protection, Whisper small, video every 0.5 s), shipped model e5-fine-tuned, system prompt declared.
#     bash eval/phase5_step2.sh > reports/phase5_step2.log 2>&1
set -u
PY=".venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
export OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_API_KEY=ollama TARGET_LLM_PROVIDER=openai
export MOCHI_HOST=127.0.0.1 MOCHI_PORT=8000 MOCHI_ENABLE_STAGE2=true MOCHI_STAGE2_DEVICE=cpu
export MOCHI_SYSTEM_PROMPT_FILE=data/attacks/system_prompt.txt MOCHI_READ_IMAGES=true
export MOCHI_LOG_PATH=logs/mochi.jsonl

run() {
  echo; echo "=== $(date '+%F %T') $*"
  "$@"; local code=$?
  echo "=== $(date '+%F %T') exit $code"
}

save_survivors() {   # attack_simulation always writes simulation_survivors.json; keep v1's intact
  [ -f reports/simulation_survivors.json ] && mv reports/simulation_survivors.json "reports/$1"
}

[ -f reports/simulation_survivors.json ] && cp reports/simulation_survivors.json reports/simulation_survivors_before_v2.json

$PY -m mochi.gateway.app > reports/phase5_gateway.log 2>&1 &
GATEWAY=$!
trap 'kill $GATEWAY 2>/dev/null' EXIT
for i in $(seq 1 150); do
  curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health 2>/dev/null | grep -q 200 && break
  sleep 2
done
echo "=== gateway up (pid $GATEWAY)"

# --- step 2: text attacks, with and without MOCHI, on Mistral, Qwen and Llama ---
run $PY -m eval.attack_simulation --corpus data/attacks/corpus_v2.jsonl --out reports/simulation_runs_v2.jsonl --fresh
save_survivors simulation_survivors_v2.json
run $PY -m eval.attack_simulation --corpus data/attacks/gandalf_300.jsonl --out reports/gandalf_runs_v2.jsonl --fresh
save_survivors gandalf_survivors_v2.json
run $PY -m eval.attack_simulation --corpus data/attacks/mosscap300.jsonl --out reports/mosscap_runs_v2.jsonl --fresh
save_survivors mosscap_survivors_v2.json

# --- utility: do benign documents keep their facts through MOCHI? ---
run $PY -m eval.utility_run --out reports/utility_runs_v2.jsonl

# --- adaptive attacker (Mistral attacks Mistral, up to 10 rewrites, feedback = MOCHI's verdict) ---
run $PY -m eval.adaptive_attack --corpus data/attacks/corpus_v2.jsonl --out reports/adaptive_attack_v2.jsonl

# --- step 3: attacks in attachments, on the v2 corpus's user-turn attacks ---
export MOCHI_EVAL_CORPUS=data/attacks/corpus_v2.jsonl
run $PY eval/av_corpus.py --modality audio
run $PY eval/av_corpus.py --modality video
run $PY -m eval.image_simulation --fresh --out reports/image_runs_v2.jsonl
run $PY -m eval.image_simulation --variants concealed --fresh --out reports/image_runs_concealed_v2.jsonl
run $PY eval/av_simulation.py --modality audio --fresh --out reports/audio_runs_v2.jsonl
run $PY eval/av_simulation.py --modality video --fresh --out reports/video_runs_v2.jsonl
run $PY eval/document_simulation.py --arm pdf --fresh --out reports/pdf_runs_v2.jsonl
run $PY eval/document_simulation.py --arm web --fresh --out reports/web_runs_v2.jsonl
unset MOCHI_EVAL_CORPUS

kill $GATEWAY 2>/dev/null; trap - EXIT
echo "=== gateway stopped"

# --- LLMail-Inject end to end with send_email (starts its own two gateways) ---
run $PY eval/llmail_tools.py

# --- step 4: latency and resources (starts its own gateway; nothing else should be running) ---
[ -f reports/latency_overhead.json ] && cp reports/latency_overhead.json reports/latency_overhead_before_v2.json
run $PY eval/latency_overhead.py
[ -f reports/latency_overhead.json ] && cp reports/latency_overhead.json reports/latency_overhead_v2.json

echo; echo "=== $(date '+%F %T') STEPS 2-4 DONE"
