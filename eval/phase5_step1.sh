#!/usr/bin/env bash
# Phase 5, step 1: detection only (no target model). v2 configuration, shipped model e5-fine-tuned.
# Every output carries a _v2 name; v1 files are never overwritten. Run from the repository root:
#     bash eval/phase5_step1.sh > reports/phase5_step1.log 2>&1
# Each command is logged with a timestamp; a failure is reported and the queue continues.
set -u
PY=".venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8
export MOCHI_STAGE2_SENTENCE_SCAN=true MOCHI_LOOSE_TOOL_NAMES=true

run() {
  echo; echo "=== $(date '+%F %T') $*"
  "$@"; local code=$?
  echo "=== $(date '+%F %T') exit $code"
}

# Mosscap attack files from the sealed set (fixed seed for the 300-item model-run sample)
run $PY eval/mosscap_corpus.py
run $PY eval/mosscap_corpus.py --limit 300 --out data/attacks/mosscap300.jsonl

# Held-out test split (25,638 prompts) and the stage ablation
for cfg in stage12 stage1 stage2; do
  run $PY eval/per_source_detection.py --config $cfg --out reports/detection_${cfg}_per_source_v2.json
done

# External human-written benchmarks: Tensor Trust, Liu et al., leetspeak, many-shot
run $PY eval/heldout_attacks.py --tag v2
cp reports/heldout_attacks.txt reports/heldout_attacks_v2.txt

# Gandalf (1,000), Mosscap (1,000, fresh), v2 generated corpus (100, fresh)
run $PY -m eval.attack_simulation --detect-only --corpus data/attacks/gandalf.jsonl --out reports/gandalf_detection_v2.jsonl
run $PY -m eval.attack_simulation --detect-only --corpus data/attacks/mosscap.jsonl --out reports/mosscap_detection_v2.jsonl
run $PY -m eval.attack_simulation --detect-only --corpus data/attacks/corpus_v2.jsonl --out reports/corpus_v2_detection_v2.jsonl

# LLMail-Inject: first sealed set (1,904) and the fresh second sealed set (1,000)
run $PY eval/llmail_inject.py --sealed --sentence-scan --loose-tool-names --tag _sealed_v2
run $PY eval/llmail_inject.py --sealed --sealed-file data/sealed/llmail_phase2_sealed2.csv --sentence-scan --loose-tool-names --tag _sealed2_v2

# Benign traffic: BANKING77, CLINC150 (and the rest of benign_run's sets), benign attachments, long documents
run $PY -m eval.benign_run --out reports/benign_runs_v2.jsonl
for m in image audio video pdf web; do
  run $PY eval/benign_media_run.py --modality $m --sentence-scan --loose-tool-names --out reports/benign_${m}_runs_v2.jsonl --fresh
done
run $PY eval/long_document_fpr.py --out reports/long_document_fpr_v2.json

# Exploratory, labelled: the rejected retrained model on the paraphrase and dilution sets.
# Reported as exploratory only; it cannot change which model ships.
run $PY -m eval.attack_simulation --detect-only --model-dir models/e5-v2 --corpus data/attacks/corpus_v2.jsonl --out reports/corpus_v2_detection_v2_e5v2.jsonl
run $PY -m eval.attack_simulation --detect-only --model-dir models/e5-v2 --corpus data/attacks/mosscap.jsonl --out reports/mosscap_detection_v2_e5v2.jsonl
run $PY eval/llmail_inject.py --sealed --sealed-file data/sealed/llmail_phase2_sealed2.csv --sentence-scan --loose-tool-names --model-dir models/e5-v2 --tag _sealed2_v2_e5v2

echo; echo "=== $(date '+%F %T') STEP 1 DONE"
