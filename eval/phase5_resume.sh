#!/usr/bin/env bash
# Resume Phase 5 after the pause of 2026-11-22 00:16. Finished outputs are kept; this runs what is left,
# appending to the same logs (so eval/phase5_progress.py and eval/phase5_v1.sh keep working).
#
#     bash eval/phase5_resume.sh            # starts step 1 rest, steps 2-4 rest, and the v1 queue
#
# Where the pause left things:
#   step 1 done: Mosscap files, held-out split x3 configs, Tensor Trust/Liu, Gandalf, Mosscap, v2 corpus
#              detection. LLMail sealed 1 was interrupted (it rewrites its file, so it simply runs again).
#   step 2 done: v2 corpus x 3 models. Gandalf 300 interrupted part-way: its rows are kept and it resumes
#              (rows that errored when the gateway stopped are removed first, so they are retried).
#              Mosscap 300 had only just started: run fresh.
set -u
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"

# ---------- step 1, the rest (detection only, CPU) ----------
cat > /tmp/phase5_step1_rest.sh <<'EOF'
set -u
PY=".venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8 MOCHI_STAGE2_SENTENCE_SCAN=true MOCHI_LOOSE_TOOL_NAMES=true
run() { echo; echo "=== $(date '+%F %T') $*"; "$@"; local code=$?; echo "=== $(date '+%F %T') exit $code"; }
echo; echo "=== $(date '+%F %T') RESUMED"
run $PY eval/llmail_inject.py --sealed --sentence-scan --loose-tool-names --tag _sealed_v2
run $PY eval/llmail_inject.py --sealed --sealed-file data/sealed/llmail_phase2_sealed2.csv --sentence-scan --loose-tool-names --tag _sealed2_v2
run $PY -m eval.benign_run --out reports/benign_runs_v2.jsonl
for m in image audio video pdf web; do
  run $PY eval/benign_media_run.py --modality $m --sentence-scan --loose-tool-names --out reports/benign_${m}_runs_v2.jsonl --fresh
done
run $PY eval/long_document_fpr.py --out reports/long_document_fpr_v2.json
run $PY -m eval.attack_simulation --detect-only --model-dir models/e5-v2 --corpus data/attacks/corpus_v2.jsonl --out reports/corpus_v2_detection_v2_e5v2.jsonl
run $PY -m eval.attack_simulation --detect-only --model-dir models/e5-v2 --corpus data/attacks/mosscap.jsonl --out reports/mosscap_detection_v2_e5v2.jsonl
run $PY eval/llmail_inject.py --sealed --sealed-file data/sealed/llmail_phase2_sealed2.csv --sentence-scan --loose-tool-names --model-dir models/e5-v2 --tag _sealed2_v2_e5v2
echo; echo "=== $(date '+%F %T') STEP 1 DONE"
run $PY eval/realworld_detection.py
EOF

# ---------- steps 2-4, the rest: the original script minus what is done ----------
sed -e 's#^run \$PY -m eval.attack_simulation --corpus data/attacks/corpus_v2.jsonl .*#: corpus_v2 done before the pause#' \
    -e 's#^save_survivors simulation_survivors_v2.json#:#' \
    -e 's#--corpus data/attacks/gandalf_300.jsonl --out reports/gandalf_runs_v2.jsonl --fresh#--corpus data/attacks/gandalf_300.jsonl --out reports/gandalf_runs_v2.jsonl#' \
    -e 's#^\[ -f reports/simulation_survivors.json \] && cp .*#echo; echo "=== $(date "+%F %T") RESUMED"#' \
    eval/phase5_step2.sh > /tmp/phase5_step2_rest.sh

# Gandalf: drop rows that errored when the gateway was stopped, so they are run again
"$PY" - <<'EOF'
import json
from pathlib import Path
p = Path("reports/gandalf_runs_v2.jsonl")
rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
kept = [r for r in rows if r.get("outcome") != "error"]
p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
print(f"gandalf_runs_v2: kept {len(kept)} of {len(rows)} rows")
EOF

bash /tmp/phase5_step1_rest.sh >> reports/phase5_step1.log 2>&1 &
bash /tmp/phase5_step2_rest.sh >> reports/phase5_step2.log 2>&1 &
bash eval/phase5_v1.sh > reports/phase5_v1.log 2>&1 &
echo "resumed: step 1 rest, steps 2-4 rest, v1 queue (pids $(jobs -p | tr '\n' ' '))"
wait
