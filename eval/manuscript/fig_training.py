"""Figure: the Stage II training curve, from models/e5-fine-tuned/training_report.json.

    python eval/manuscript/fig_training.py      # -> data/figures/stage2_training_curve.png
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
rep = json.loads((REPO / "models" / "e5-fine-tuned" / "training_report.json").read_text("utf-8"))
h = rep["history"]
ep = [x["epoch"] for x in h]
out = REPO / "data" / "figures" / "stage2_training_curve.png"
out.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "Arial", "font.size": 10})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=200)
a.plot(ep, [x["train_loss"] for x in h], marker="o", color="#1f4e79", label="Training loss")
a.plot(ep, [x["loss"] for x in h], marker="s", color="#c55a11", label="Validation loss")
a.set_xlabel("Epoch")
a.set_ylabel("Binary cross-entropy")
a.set_xticks(ep)
a.legend(frameon=False)
a.grid(alpha=0.3)
l1 = b.plot(ep, [100 * x["f1"] for x in h], marker="o", color="#1f4e79", label="Validation F1-score")
b.set_ylim(97.5, 99.0)
b.set_xlabel("Epoch")
b.set_ylabel("Validation F1-score (%)")
b.set_xticks(ep)
b.grid(alpha=0.3)
c = b.twinx()
l2 = c.plot(ep, [100 * x["fpr"] for x in h], marker="s", color="#c55a11", label="Validation FPR")
c.set_ylim(0, 1.2)
c.set_ylabel("Validation false positive rate (%)")
b.legend(l1 + l2, [l.get_label() for l in l1 + l2], frameon=False, loc="lower right")
a.spines[["top", "right"]].set_visible(False)
b.spines[["top"]].set_visible(False)
c.spines[["top"]].set_visible(False)
fig.tight_layout()
fig.savefig(out)
print(f"wrote {out}")
