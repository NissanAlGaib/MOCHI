"""Decide whether the retrained Stage II model replaces the shipped one. VALIDATION DATA ONLY.

    python training/select_v2.py --candidate models/e5-v2

Both models score ``data/splits_v2/validation.csv`` (the shipped model's own validation split, minus
the sealed Taglish rows) through ``E5Scorer.score``, i.e. one window per text, and are compared at the
deployed operating point: malicious at a score of 0.55 or above. Validation was used by neither model
for fitting; it chose each model's best epoch, which is the same use for both.

Adoption rule, fixed before training:

* the candidate's validation F1 is no more than 0.3 points below the shipped model's, AND
* its validation false positive rate is no more than 0.5 points above, AND
* its validation recall is at least the shipped model's.

The two targeted weaknesses (paraphrase, dilution) are measured afterwards on the fresh held-out sets,
never here: choosing on them would turn them into tuning data. Writes ``reports/select_v2.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

THRESHOLD = 0.55


def metrics(scores: list[float], labels: list[int]) -> dict:
    tp = sum(s >= THRESHOLD and y == 1 for s, y in zip(scores, labels))
    fp = sum(s >= THRESHOLD and y == 0 for s, y in zip(scores, labels))
    fn = sum(s < THRESHOLD and y == 1 for s, y in zip(scores, labels))
    tn = sum(s < THRESHOLD and y == 0 for s, y in zip(scores, labels))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall,
            "f1": f1, "fpr": fp / (fp + tn) if fp + tn else 0.0}


def score_all(model_dir: Path, texts: list[str], batch: int = 64) -> list[float]:
    from mochi.detect.stage2_semantic import E5Scorer

    scorer = E5Scorer(model_dir)
    out: list[float] = []
    for i in range(0, len(texts), batch):
        out.extend(scorer.score(texts[i:i + batch]))
        if (i // batch) % 50 == 0:
            print(f"  {model_dir.name}: {i + len(texts[i:i + batch]):,}/{len(texts):,}", flush=True)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--shipped", type=Path, default=REPO / "models" / "e5-fine-tuned")
    parser.add_argument("--validation", type=Path, default=REPO / "data" / "splits_v2" / "validation.csv")
    args = parser.parse_args()

    with args.validation.open(encoding="utf-8") as handle:
        rows = [(r["text"], int(r["label"])) for r in csv.DictReader(handle)]
    texts, labels = [t for t, _ in rows], [y for _, y in rows]
    shipped = metrics(score_all(args.shipped, texts), labels)
    candidate = metrics(score_all(args.candidate, texts), labels)
    adopt = (candidate["f1"] >= shipped["f1"] - 0.003
             and candidate["fpr"] <= shipped["fpr"] + 0.005
             and candidate["recall"] >= shipped["recall"])
    report = {"validation_rows": len(rows), "threshold": THRESHOLD,
              "shipped": {"model": str(args.shipped), **shipped},
              "candidate": {"model": str(args.candidate), **candidate},
              "rule": "F1 >= shipped - 0.3 pt, FPR <= shipped + 0.5 pt, recall >= shipped",
              "adopt_candidate": adopt}
    (REPO / "reports" / "select_v2.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name in ("shipped", "candidate"):
        m = report[name]
        print(f"  {name:<10} F1 {m['f1']:.4f}  recall {m['recall']:.4f}  FPR {m['fpr']:.4f}")
    print(f"  adopt candidate: {adopt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
