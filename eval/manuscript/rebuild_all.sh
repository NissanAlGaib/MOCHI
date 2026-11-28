#!/usr/bin/env bash
# Rebuild every generated part of the manuscript, in order, from the copy saved before Chapter IV was rewritten.
# Run from the repository root with Word closed:
#
#     bash eval/manuscript/rebuild_all.sh
#
# The base already holds the 24-25 Nov edits made by hand-run scripts (objectives tense, stale-text batches 1
# and 2). Every later change is regenerated here, so a change to the numbers (reports/ch4_numbers.json) or to a
# builder is applied by rerunning this script. The current file is backed up first.
set -euo pipefail
DATA="data"
DOC="$DATA/MOCHI-MANUSCRIPT (1).docx"
BASE="$DATA/MOCHI-MANUSCRIPT (1) BACKUP 2026-11-25 before Chapter IV v2.2.docx"
HL_BASE="$DATA/MOCHI-MANUSCRIPT (1) BACKUP 2026-11-24 before reverting objectives.docx"
PY=".venv/Scripts/python.exe"
export PYTHONIOENCODING=utf-8

STAMP="$DATA/.last_rebuild"                                   # touched when a rebuild finishes
if ls "$DATA" | grep -q '^~\$'; then echo "Word has the manuscript open; close it first." >&2; exit 1; fi
# Edits typed into the Word file are not in any script, so a rebuild would drop them (it starts from the template).
if [ -f "$STAMP" ] && [ "$DOC" -nt "$STAMP" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "The manuscript was edited in Word after the last rebuild ($(date -r "$DOC" '+%F %H:%M')). Those edits would" >&2
  echo "be lost: move them into the scripts first (Acknowledgment: eval/manuscript/acknowledgment.txt; pictures of" >&2
  echo "the researchers' documents: data/appendix_docs/ and researchers_docs.py), then rerun with FORCE=1." >&2
  exit 1
fi
cp -p "$DOC" "$DATA/MOCHI-MANUSCRIPT (1) BACKUP $(date +%F-%H%M) before rebuild.docx"
cp "$BASE" "$DOC"
"$PY" eval/manuscript/tense_pass.py "$DOC"                    # Chapters I-III: past tense (Guide A)
"$PY" eval/ch4_numbers.py
"$PY" eval/manuscript/build_ch4.py "$DOC"                    # Chapter IV, from Design and Development to the end
"$PY" eval/manuscript/ch3_external_note.py "$DOC"            # Chapter III: audio/video tested on generated attacks
"$PY" eval/manuscript/ch1_significance_conversion.py "$DOC"  # Chapter I: conversion for text-only models
"$PY" eval/manuscript/build_ch5.py "$DOC"                    # Chapter V
"$PY" eval/manuscript/write_abstract.py "$DOC"               # Abstract and keywords
"$PY" eval/manuscript/write_acknowledgment.py "$DOC"         # Acknowledgment, from acknowledgment.txt (edit that file)
"$PY" eval/manuscript/sample_cases.py                        # executed test cases -> reports/sample_cases.json
"$PY" eval/manuscript/fig_training.py                        # Stage II training curve
"$PY" eval/manuscript/fig_session.py                         # proxy session figure
"$PY" eval/manuscript/ch3_gaps.py "$DOC"                     # Chapter III: setup, testing, training log, datasets
"$PY" eval/manuscript/ch3_proposal_changes.py "$DOC"         # Chapter III: reason attachments were added
"$PY" eval/manuscript/ch3_phase5.py "$DOC"                   # Chapter III: user testing done (past tense, sample)
"$PY" eval/manuscript/ch3_taglish.py "$DOC"                  # Chapter III: Tagalog translation not adopted, and why
"$PY" eval/manuscript/ch3_figures.py "$DOC"                  # Chapters I-III: in-line figures, v2.2 pictures
"$PY" "data/figures/figure_conversion_pipeline.py"            # draws the attachment conversion pipeline
"$PY" eval/manuscript/ch3_conversion_figure.py "$DOC"        # Chapter III: conversion pipeline figure and paragraph
"$PY" "data/figures/figure_wordcloud.py"                     # draws the training-split word cloud
"$PY" eval/manuscript/ch3_additions.py "$DOC"               # Chapter III: recall, compatibility, data handling, word cloud
"$PY" eval/manuscript/ch_format.py "$DOC"                    # acronyms at first use, heading levels and punctuation
"$PY" eval/manuscript/ch_citations.py "$DOC"                 # Mosscap and WAInjectBench citations; Figure 11 caption
"$PY" eval/manuscript/ch2_drop_blog.py "$DOC"                # Chapter II: the Google Security Blog post no longer cited
"$PY" eval/manuscript/fig_appendix.py                         # Appendix B screenshots (needs reports/pytest_v22_appendix.txt)
"$PY" "data/figures/figure_repo_qr.py"                       # QR code of the repository (Appendix E), decoded back
"$PY" eval/manuscript/build_appendices.py "$DOC"             # Appendices B, E, G and J
"$PY" eval/manuscript/researchers_docs.py "$DOC"             # Appendix F: the ethical clearance (data/appendix_docs/)
"$PY" eval/manuscript/fix_figure_refs.py "$DOC"              # in-text figure numbers from the caption order
"$PY" eval/manuscript/highlight_changes.py "$HL_BASE" "$DOC" # everything since 24 Nov in bright green
if curl -s -m 3 http://127.0.0.1:23119/connector/ping | grep -q "Zotero is running"; then
  powershell.exe -NoProfile -ExecutionPolicy Bypass -File eval/manuscript/zotero_refresh.ps1 -Docx "$(cygpath -w "$PWD/$DOC")"
else
  echo "Zotero is not running: citations not refreshed (run Zotero > Refresh in Word)"
fi
powershell.exe -NoProfile -ExecutionPolicy Bypass -File eval/manuscript/update_fields.ps1 -Docx "$(cygpath -w "$PWD/$DOC")"   # captions, then lists, then contents
touch "$STAMP"
echo "rebuilt $DOC"
