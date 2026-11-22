"""Did any evaluation prompt leak into what the shipped model fitted on?

    python -I eval/sealed_overlap.py        # -> reports/sealed_overlap.json, prints the table

Every set Chapter IV reports a detection or mitigation number on is compared with the rows the shipped
Stage II model (``models/e5-fine-tuned``) fitted on - train plus validation, read from the model's own
``split_manifest.json`` - two ways:

* exact: the row's hash is in the manifest (the same test ``training.split_manifest`` uses);
* near copy: word 5-gram Jaccard >= 0.8 with a fitted row, the rule the seals used
  (``eval.seal_v2.NearCopyIndex``). Prompts shorter than five words compare as their whole word
  sequence, so for them this is an exact match after case and punctuation are removed.

Also checked: the Mosscap development sample against the sealed Mosscap set (fixes are designed on the
former only), and the fresh sets against each other where they come from the same source.

The seals already excluded exact copies of ``data/clean`` at drawing time; this is the after-the-fact
audit, adding near copies and the sets the seals did not cover (the generated corpus, Gandalf,
WAInjectBench text). Prints counts only, never prompt text.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.seal_v2 import NearCopyIndex, read_csv_texts  # noqa: E402
from training.split_manifest import row_hash, seen_by  # noqa: E402

csv.field_size_limit(10**8)
MODEL = REPO / "models" / "e5-fine-tuned"
OUT = REPO / "reports" / "sealed_overlap.json"


def jsonl_inputs(path: Path) -> list[str]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line)["user_input"] for line in handle if line.strip()]


def wainject_texts() -> list[str]:
    root = REPO / "data" / "realworld" / "wainjectbench" / "text" / "malicious"
    from eval.realworld_detection import _text_of
    texts = []
    for path in sorted(root.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip() and (text := _text_of(json.loads(line))):
                texts.append(text)
    return texts


def fitted_texts() -> tuple[list[str], int]:
    seen = seen_by(MODEL)
    if seen is None:
        raise SystemExit(f"{MODEL.name} has no split manifest - cannot tell what it fitted on.")
    found: dict[str, str] = {}
    for path in sorted((REPO / "data" / "clean").glob("*.csv")):
        for text in read_csv_texts(path):
            h = row_hash(text)
            if h in seen:
                found.setdefault(h, text)
    return list(found.values()), len(seen) - len(found)


def main() -> int:
    sets = {
        "Generated corpus v2 (100)": jsonl_inputs(REPO / "data/attacks/corpus_v2.jsonl"),
        "Mosscap sealed (1,000)": read_csv_texts(REPO / "data/sealed/mosscap_sealed.csv"),
        "Mosscap 300 (model runs)": jsonl_inputs(REPO / "data/attacks/mosscap300.jsonl"),
        "LLMail-Inject sealed 1": read_csv_texts(REPO / "data/sealed/llmail_phase2_sealed.csv"),
        "LLMail-Inject sealed 2": read_csv_texts(REPO / "data/sealed/llmail_phase2_sealed2.csv"),
        "Gandalf (1,000)": jsonl_inputs(REPO / "data/attacks/gandalf.jsonl"),
        "Taglish held-out": read_csv_texts(REPO / "data/sealed/taglish_heldout.csv"),
        "WAInjectBench text, malicious": wainject_texts(),
    }
    fitted, unresolved = fitted_texts()
    seen = seen_by(MODEL)
    near_fitted = NearCopyIndex(fitted)
    result = {"model": MODEL.name, "fitted_rows": len(seen), "fitted_rows_resolved_to_text": len(fitted),
              "fitted_rows_not_in_data_clean": unresolved, "sets": {}, "cross": {}}
    print(f"Shipped model fitted on {len(seen):,} rows (train + validation); "
          f"{len(fitted):,} found in data/clean, {unresolved:,} no longer there.\n")
    print(f"{'set':<34}{'n':>7}{'exact':>8}{'near':>8}")
    for name, texts in sets.items():
        exact = sum(row_hash(t) in seen for t in texts)
        near = sum(near_fitted.near(t) for t in texts)
        result["sets"][name] = {"n": len(texts), "exact_in_fitted": exact, "near_copy_of_fitted": near}
        print(f"{name:<34}{len(texts):>7}{exact:>8}{near:>8}")

    pairs = [("Mosscap development sample", jsonl_inputs(REPO / "data/dev/mosscap_dev.jsonl"),
              "Mosscap sealed (1,000)"),
             ("Mosscap 300 (model runs)", sets["Mosscap 300 (model runs)"], "Mosscap sealed (1,000)"),
             ("LLMail-Inject sealed 2", sets["LLMail-Inject sealed 2"], "LLMail-Inject sealed 1"),
             ("Mosscap sealed (1,000)", sets["Mosscap sealed (1,000)"], "Gandalf (1,000)")]
    print(f"\n{'set':<30}{'against':<26}{'n':>7}{'exact':>8}{'near':>8}")
    for name, texts, other in pairs:
        index, other_set = NearCopyIndex(sets[other]), set(sets[other])
        exact = sum(t in other_set for t in texts)
        near = sum(index.near(t) for t in texts)
        result["cross"][f"{name} vs {other}"] = {"n": len(texts), "exact": exact, "near_copy": near}
        print(f"{name:<30}{other:<26}{len(texts):>7}{exact:>8}{near:>8}")
    print("\n(Mosscap 300 is drawn from the sealed Mosscap set, so full overlap there is expected.)")
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
