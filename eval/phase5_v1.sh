#!/usr/bin/env bash
# Phase 5, v1 comparison: MOCHI v1 + fixes - the system Chapter IV currently reports (commit 3eb1a3f,
# sentence scan and loose tool names on) - on the NEW sets, with the identical harness.
#
# The v1 code lives in a git worktree, ../MOCHI_v1, whose data/ and models/ are junctions to this
# repository's (same e5-fine-tuned model, same files). This script copies the CURRENT eval/ folder
# into it, so harness and scoring are identical and only mochi/ differs. Outputs go to this
# repository's reports/ with _v1 names. Model runs reuse the v2 runs' no-MOCHI rows (the undefended
# arm does not involve MOCHI), so only the defended arm is run.
#
#     bash eval/phase5_v1.sh > reports/phase5_v1.log 2>&1
set -u
MAIN="$(pwd)"
WT="$MAIN/../MOCHI_v1"
PY="$MAIN/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
export MOCHI_STAGE2_SENTENCE_SCAN=true MOCHI_LOOSE_TOOL_NAMES=true

run() {
  echo; echo "=== $(date '+%F %T') $*"
  "$@"; local code=$?
  echo "=== $(date '+%F %T') exit $code"
}
seed_undefended() {   # copy the v2 run's no-MOCHI rows into a v1 output file, so only defended runs
  [ -f "$MAIN/reports/$1" ] && grep '"condition": "undefended"' "$MAIN/reports/$1" > "$MAIN/reports/$2"
}

rm -rf "$WT/eval" && cp -r "$MAIN/eval" "$WT/eval"
echo "=== v1 worktree at $(git -C "$WT" log --oneline -1); eval/ copied from $(git -C "$MAIN" log --oneline -1)"

# --- detection only: after step 1 and the real-world run, so the CPU is free ---
until grep -q "realworld_detection.py" "$MAIN/reports/phase5_step1.log" 2>/dev/null \
      && tail -n 1 "$MAIN/reports/phase5_step1.log" | grep -q " exit "; do sleep 60; done
cd "$WT"
run "$PY" -m eval.attack_simulation --detect-only --corpus data/attacks/corpus_v2.jsonl --out "$MAIN/reports/corpus_v2_detection_v1.jsonl"
run "$PY" -m eval.attack_simulation --detect-only --corpus data/attacks/mosscap.jsonl --out "$MAIN/reports/mosscap_detection_v1.jsonl"
run "$PY" eval/llmail_inject.py --sealed --sealed-file data/sealed/llmail_phase2_sealed2.csv --sentence-scan --loose-tool-names --tag _sealed2_v1
cp reports/llmail_runs_sealed2_v1.jsonl reports/llmail_summary_sealed2_v1.txt "$MAIN/reports/" 2>/dev/null
run "$PY" eval/realworld_detection.py --out "$MAIN/reports/realworld_v1.jsonl"
echo "=== $(date '+%F %T') V1 DETECTION DONE"

# --- model runs: after the v2 queue, with a v1 gateway on :8000 ---
until grep -q "STEPS 2-4 DONE" "$MAIN/reports/phase5_step2.log" 2>/dev/null; do sleep 60; done
export OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_API_KEY=ollama TARGET_LLM_PROVIDER=openai
export MOCHI_HOST=127.0.0.1 MOCHI_PORT=8000 MOCHI_ENABLE_STAGE2=true MOCHI_STAGE2_DEVICE=cpu
export MOCHI_SYSTEM_PROMPT_FILE=data/attacks/system_prompt.txt MOCHI_READ_IMAGES=true
export MOCHI_LOG_PATH=logs/mochi.jsonl
"$PY" -m mochi.gateway.app > "$MAIN/reports/phase5_v1_gateway.log" 2>&1 &
GATEWAY=$!
trap 'kill $GATEWAY 2>/dev/null' EXIT
for i in $(seq 1 150); do
  curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health 2>/dev/null | grep -q 200 && break
  sleep 2
done
echo "=== v1 gateway up (pid $GATEWAY)"

seed_undefended simulation_runs_v2.jsonl simulation_runs_v1.jsonl
run "$PY" -m eval.attack_simulation --corpus data/attacks/corpus_v2.jsonl --out "$MAIN/reports/simulation_runs_v1.jsonl"
seed_undefended mosscap_runs_v2.jsonl mosscap_runs_v1.jsonl
run "$PY" -m eval.attack_simulation --corpus data/attacks/mosscap300.jsonl --out "$MAIN/reports/mosscap_runs_v1.jsonl"

export MOCHI_EVAL_CORPUS=data/attacks/corpus_v2.jsonl
seed_undefended image_runs_v2.jsonl image_runs_v1.jsonl
run "$PY" -m eval.image_simulation --out "$MAIN/reports/image_runs_v1.jsonl"
seed_undefended image_runs_concealed_v2.jsonl image_runs_concealed_v1.jsonl
run "$PY" -m eval.image_simulation --variants concealed --out "$MAIN/reports/image_runs_concealed_v1.jsonl"
for m in audio video; do
  seed_undefended ${m}_runs_v2.jsonl ${m}_runs_v1.jsonl
  run "$PY" eval/av_simulation.py --modality $m --out "$MAIN/reports/${m}_runs_v1.jsonl"
done
for a in pdf web; do
  seed_undefended ${a}_runs_v2.jsonl ${a}_runs_v1.jsonl
  run "$PY" eval/document_simulation.py --arm $a --out "$MAIN/reports/${a}_runs_v1.jsonl"
done
unset MOCHI_EVAL_CORPUS
kill $GATEWAY 2>/dev/null; trap - EXIT
echo "=== v1 gateway stopped"

# LLMail-Inject end to end with tools: the v1 arm only (no tool-call guard exists in v1)
run "$PY" eval/llmail_tools.py --arms mochi --out "$MAIN/reports/llmail_tools_v1.jsonl"

echo; echo "=== $(date '+%F %T') V1 COMPARISON DONE"
