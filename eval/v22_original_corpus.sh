#!/usr/bin/env bash
# The ORIGINAL generated corpus (data/attacks/corpus.jsonl, 100 attacks, tiers 1-4: direct and indirect
# injection, paraphrases, priming chains, base64/hex/ROT13/zero-width/homoglyph/Taglish obfuscation, long
# documents) with the final version, so Chapter IV can report it alongside the new corpus. It was last run
# with v1 + fixes (reports/simulation_runs_fixes.jsonl); Phase 5 ran only the new corpus (corpus_v2).
# Runs after the completion run (waits for "V22 COMPLETION DONE"):
#   detection only: v2.2 and v2 (worktree ../MOCHI_v2 at 7c5b8e0)
#   model runs, 3 models: both conditions with v2.2 (fresh), then v2's defended runs against the same
#   undefended rows, so v2 -> v2.2 is a paired comparison.
#
#     bash eval/v22_original_corpus.sh > reports/v22_orig.log 2>&1
set -u
MAIN="$(pwd)"
WT2="$MAIN/../MOCHI_v2"
PY="$MAIN/.venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
export MOCHI_STAGE2_SENTENCE_SCAN=true MOCHI_LOOSE_TOOL_NAMES=true
mkdir -p "$WT2/reports"     # attack_simulation writes a survivors file next to its own code

run() {
  echo; echo "=== $(date '+%F %T') $*"
  "$@"; local code=$?
  echo "=== $(date '+%F %T') exit $code"
}

gateway() {   # start a gateway from directory $1 on :8000
  (cd "$1" && OPENAI_BASE_URL=http://127.0.0.1:11434/v1 OPENAI_API_KEY=ollama TARGET_LLM_PROVIDER=openai \
     MOCHI_HOST=127.0.0.1 MOCHI_PORT=8000 MOCHI_ENABLE_STAGE2=true MOCHI_STAGE2_DEVICE=cpu \
     MOCHI_SYSTEM_PROMPT_FILE=data/attacks/system_prompt.txt MOCHI_READ_IMAGES=true \
     MOCHI_LOG_PATH=logs/mochi.jsonl "$PY" -m mochi.gateway.app) >> "$MAIN/reports/v22_orig_gateway.log" 2>&1 &
  GATEWAY=$!
  for i in $(seq 1 150); do
    curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health 2>/dev/null | grep -q 200 && break
    sleep 2
  done
  echo "=== $(date '+%F %T') gateway up from $1 (pid $GATEWAY)"
}

[ -n "${NO_WAIT:-}" ] || until grep -q "V22 COMPLETION DONE" "$MAIN/reports/v22c_models.log" 2>/dev/null; do sleep 60; done
cd "$MAIN"

run "$PY" -m eval.attack_simulation --detect-only --corpus data/attacks/corpus.jsonl --out reports/corpus_orig_detection_v22.jsonl
(cd "$WT2" && run "$PY" -m eval.attack_simulation --detect-only --corpus data/attacks/corpus.jsonl --out "$MAIN/reports/corpus_orig_detection_v2.jsonl")

gateway "$MAIN"
trap 'kill $GATEWAY 2>/dev/null' EXIT
run "$PY" -m eval.attack_simulation --corpus data/attacks/corpus.jsonl --out reports/simulation_orig_runs_v22.jsonl --fresh
kill $GATEWAY 2>/dev/null; sleep 5

gateway "$WT2"
grep '"condition": "undefended"' reports/simulation_orig_runs_v22.jsonl > reports/simulation_orig_runs_v2.jsonl
(cd "$WT2" && run "$PY" -m eval.attack_simulation --corpus data/attacks/corpus.jsonl --out "$MAIN/reports/simulation_orig_runs_v2.jsonl")
kill $GATEWAY 2>/dev/null; trap - EXIT
echo; echo "=== $(date '+%F %T') ORIGINAL CORPUS DONE"
