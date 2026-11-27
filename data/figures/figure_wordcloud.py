"""Word clouds of the classical models' training split: the words most associated with prompt injections and with
benign prompts (adviser's comment: create a word cloud for data visualization).

    python data/figures/figure_wordcloud.py

Reads the training split only: the 41,732 prompts of data/features/features.csv marked "train", the rows the
classical models were trained on, matched by their text hash. Nothing from the validation or test splits is used. Every word that
occurs in at least 20 training prompts is tested against the label with eval.token_association.analyse (chi-square,
or Fisher's exact test for small counts, Benjamini-Hochberg corrected); words with q < 0.05 are kept, split by the
sign of their log-odds, and sized by Cramer's V, the strength of the association. Common English function words
and numbers are left out so that the content words stay readable.

Writes data/figures/Figure - Word Cloud of the Training Split.png and reports/wordcloud_tokens.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from wordcloud import STOPWORDS, WordCloud  # noqa: E402

from eval.build_features import assign_splits  # noqa: E402
from eval.data_loading import DATA_DIR  # noqa: E402
from eval.token_association import analyse  # noqa: E402

MIN_FREQ = 20
TOP = 90
OUT_PNG = REPO / "data" / "figures" / "Figure - Word Cloud of the Training Split.png"
OUT_JSON = REPO / "reports" / "wordcloud_tokens.json"

with open(REPO / "data" / "features" / "features.csv", encoding="utf-8", newline="") as f:
    train_hashes = {r["text_hash"] for r in csv.DictReader(f) if r["split"] == "train"}
tagged = assign_splits(DATA_DIR / "clean")
train, seen = [], set()
for s, split in tagged:
    h = hashlib.sha256(s.text.encode("utf-8")).hexdigest()[:16]
    # by hash alone: the split column of features.csv is the classical models' split, made before further
    # benign and Taglish files were added to data/clean, so assign_splits now draws its tiers differently
    if h in train_hashes and h not in seen:
        seen.add(h)
        train.append(s)
assert len(train) == len(train_hashes), (len(train), len(train_hashes))
results, meta = analyse(train, min_freq=MIN_FREQ)

stop = {w.lower() for w in STOPWORDS}


def keep(r):
    t = r.token
    return r.q_value < 0.05 and len(t) > 2 and t.isalpha() and t not in stop


sides = {}
for direction in ("malicious", "benign"):
    rows = sorted((r for r in results if keep(r) and r.direction == direction), key=lambda r: -r.cramers_v)[:TOP]
    sides[direction] = rows

fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=200)
colors = {"malicious": "#9b1c1c", "benign": "#0b6e75"}
titles = {"malicious": "Words associated with prompt injections", "benign": "Words associated with benign prompts"}
for ax, direction in zip(axes, ("malicious", "benign")):
    freqs = {r.token: r.cramers_v for r in sides[direction]}
    wc = WordCloud(width=1200, height=1000, background_color="white", random_state=42, prefer_horizontal=0.95,
                   color_func=lambda *a, c=colors[direction], **k: c, max_words=TOP, margin=4)
    wc.generate_from_frequencies(freqs)
    ax.imshow(wc, interpolation="bilinear")
    ax.set_title(titles[direction], fontsize=13, pad=8)
    ax.axis("off")
fig.tight_layout()
fig.savefig(OUT_PNG, bbox_inches="tight")

OUT_JSON.write_text(json.dumps({
    "split": "train", "prompts": len(train), "min_doc_freq": MIN_FREQ, "q_threshold": 0.05,
    "size": "Cramer's V", "top_per_side": TOP,
    "tokens_tested": len(results),
    "significant": {d: sum(1 for r in results if r.q_value < 0.05 and r.direction == d) for d in sides},
    "words": {d: [{"word": r.token, "cramers_v": round(r.cramers_v, 4), "log_odds": round(r.log_odds, 3),
                   "n_malicious": r.n_malicious, "n_benign": r.n_benign} for r in rows] for d, rows in sides.items()},
}, indent=1) + "\n", "utf-8")
print(f"wrote {OUT_PNG.name}: {len(train):,} training prompts, {len(results):,} words tested, "
      f"{len(sides['malicious'])} + {len(sides['benign'])} shown")
for d in sides:
    print(d, [r.token for r in sides[d][:15]])
