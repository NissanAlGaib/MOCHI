#!/usr/bin/env bash
# v2.2 evaluation (merged at 2f6f4e8): spacing fix, two-pieces rule, protected document values - plus the
# group C runs. Measured once on the evaluation sets; everything was chosen on development data.
# Runs at below-normal priority so the laptop stays usable; latency is measured last, alone, at normal
# priority. Three logs: reports/v22_detect.log (CPU), reports/v22_models.log (GPU), appended latency
# in reports/v22_latency.log.
#
#     bash eval/v22_measure.sh
#
# The v2.1 benign audio/video checks (lost to the shutdown on 2026-11-23) are not rerun: v2.2 contains
# every v2.1 change, so its audio and video rows answer the same regression question.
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

lower_priority() {   # keep every evaluation process at below-normal priority while the queues run
  while [ ! -f "$MAIN/reports/.v22_queues_done" ]; do
    powershell -NoProfile -Command "Get-Process python,ollama*,ollama_llama_server -ErrorAction SilentlyContinue | ForEach-Object { try { \$_.PriorityClass = 'BelowNormal' } catch {} }" >/dev/null 2>&1
    sleep 30
  done
}

detection() {
  cd "$MAIN"
  # the real-world sets the v2.2 changes target: arXiv papers and WAInjectBench text first (fast)
  run "$PY" eval/realworld_detection.py --arms arxiv wainject_text --out reports/realworld_v22_text.jsonl
  run "$PY" -I eval/realworld_arxiv_audit.py --out reports/realworld_arxiv_audit_v22.json
  # regression: text attack sets
  for s in mosscap2 corpus_v2 mosscap gandalf; do
    run "$PY" -m eval.attack_simulation --detect-only --corpus data/attacks/$s.jsonl --out reports/${s}_detection_v22.jsonl
  done
  run "$PY" eval/llmail_inject.py --sealed --sealed-file data/sealed/llmail_phase2_sealed2.csv --sentence-scan --loose-tool-names --tag _sealed2_v22
  # regression: false positives
  run "$PY" -m eval.benign_run --out reports/benign_runs_v22.jsonl
  for m in pdf web image audio video; do
    run "$PY" eval/benign_media_run.py --modality $m --sentence-scan --loose-tool-names --out reports/benign_${m}_runs_v22.jsonl --fresh
  done
  run "$PY" eval/long_document_fpr.py --out reports/long_document_fpr_v22.json
  # WAInjectBench images last (slow OCR; v2.2 does not change image extraction)
  run "$PY" eval/realworld_detection.py --arms wainject_images --out reports/realworld_v22_images.jsonl
  echo; echo "=== $(date '+%F %T') V22 DETECTION DONE"
}

gateway() {   # start a gateway on :8000 with extra env "$@"; log to reports/v22_gateway.log
  (cd "$MAIN" && env OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_API_KEY=ollama TARGET_LLM_PROVIDER=openai \
     MOCHI_HOST=127.0.0.1 MOCHI_PORT=8000 MOCHI_ENABLE_STAGE2=true MOCHI_STAGE2_DEVICE=cpu \
     MOCHI_SYSTEM_PROMPT_FILE=data/attacks/system_prompt.txt MOCHI_READ_IMAGES=true \
     MOCHI_LOG_PATH=logs/mochi.jsonl "$@" "$PY" -m mochi.gateway.app) >> "$MAIN/reports/v22_gateway.log" 2>&1 &
  GATEWAY=$!
  for i in $(seq 1 150); do
    curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health 2>/dev/null | grep -q 200 && break
    sleep 2
  done
  echo "=== $(date '+%F %T') gateway up ($*) pid $GATEWAY"
}

seed() {   # reuse the undefended rows of an earlier run: MOCHI is not involved in them
  [ -f "reports/$2" ] || grep '"condition": "undefended"' "reports/$1" > "reports/$2"
}

models() {
  cd "$MAIN"
  gateway
  trap 'kill $GATEWAY 2>/dev/null' EXIT
  seed mosscap2_runs_v21.jsonl mosscap2_runs_v22.jsonl
  run "$PY" -m eval.attack_simulation --corpus data/attacks/mosscap2_300.jsonl --out reports/mosscap2_runs_v22.jsonl
  seed simulation_runs_v2.jsonl simulation_runs_v22.jsonl
  run "$PY" -m eval.attack_simulation --corpus data/attacks/corpus_v2.jsonl --out reports/simulation_runs_v22.jsonl
  export MOCHI_EVAL_CORPUS=data/attacks/corpus_v2.jsonl
  seed pdf_runs_v2.jsonl pdf_runs_v22.jsonl
  run "$PY" eval/document_simulation.py --arm pdf --out reports/pdf_runs_v22.jsonl
  unset MOCHI_EVAL_CORPUS
  run "$PY" -m eval.utility_run --out reports/utility_runs_v22.jsonl
  # group C: llava on the text-free adversarial images (direct, re-encoded only, through MOCHI)
  run "$PY" eval/adv_images_vlm.py
  # group C: Llama utility with the security notice (datamark, the default) ...
  for i in 1 2 3; do
    run "$PY" -m eval.utility_run --model mochi-llama --out reports/utility_llama_notice_$i.jsonl
  done
  kill $GATEWAY 2>/dev/null; sleep 5
  # ... and without it
  gateway MOCHI_SPOTLIGHT=off
  for i in 1 2 3; do
    run "$PY" -m eval.utility_run --model mochi-llama --out reports/utility_llama_nonotice_$i.jsonl
  done
  kill $GATEWAY 2>/dev/null; trap - EXIT
  echo; echo "=== $(date '+%F %T') V22 MODEL RUNS DONE"
}

rm -f "$MAIN/reports/.v22_queues_done"
lower_priority &
detection >> "$MAIN/reports/v22_detect.log" 2>&1 &
D=$!
models >> "$MAIN/reports/v22_models.log" 2>&1 &
M=$!
wait $D $M
touch "$MAIN/reports/.v22_queues_done"
sleep 35

# latency last, alone, normal priority
{
  echo; echo "=== $(date '+%F %T') LATENCY v2.2, nothing else running"
  run "$PY" eval/latency_overhead.py
  cp reports/latency_overhead.json reports/latency_overhead_v22.json
  echo; echo "=== $(date '+%F %T') V22 ALL DONE"
} >> "$MAIN/reports/v22_latency.log" 2>&1
