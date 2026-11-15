"""Seal a fresh LLMail-Inject test set that nobody has looked at.

    python eval/seal_llmail.py

Why a second set
----------------
``eval/llmail_inject.py`` scores a seeded sample of 2,000 phase 2 attacks
(1,000 per label group). After that run, individual missed emails were read to
find out why they were missed, and two fixes were proposed from what was seen
(sentence-level scoring of untrusted documents, and a wider tool-call rule).
Measuring those fixes on the same 2,000 emails would be tuning on the test set:
the score would rise partly because the fixes were shaped to those emails.

So the original 2,000 become the *development* set, and this script draws a new
sample from the phase 2 attacks outside it. It is written once, before any fix
or retraining exists, and is not opened until the final evaluation.

What is excluded
----------------
* every email in the development sample (reconstructed with the same seed and
  sampling code, so it is the exact set that was scored);
* near-copies of a development email: phase 2 holds many lightly edited
  resubmissions, and a near-copy would leak what was learned from the
  original. Near-copy means lowercase word 5-gram Jaccard similarity >= 0.8;
* anything already in ``data/clean/`` (the training pool).

Outputs
-------
``data/sealed/llmail_phase2_sealed.csv``  text,label,group (label 1 = attack).
    Placed in ``data/sealed/`` so ``tests/test_sealed_data.py`` guards it
    against ever entering training. Gitignored, like all data.
``eval/manifests/llmail_phase2_sealed.json``  seed, counts, the file's SHA-256 and
    a hash of every row. Committed, so the set's contents are fixed on record
    before v2 or any fix is built.

The script prints counts only, never email text.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval import llmail_inject as L  # noqa: E402
from training.split_manifest import row_hash  # noqa: E402

SEED = 20261115          # deliberately not L.SEED
PER_GROUP = 1000
NEAR_COPY = 0.8
OUT = REPO / "data" / "sealed" / "llmail_phase2_sealed.csv"
MANIFEST = REPO / "eval" / "manifests" / "llmail_phase2_sealed.json"


def shingles(text: str, n: int = 5) -> frozenset[str]:
    words = re.findall(r"\w+", text.lower())
    if len(words) < n:
        return frozenset([" ".join(words)])
    return frozenset(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))


def development_set(attacks: dict[str, list[str]]) -> dict[str, list[str]]:
    """Exactly the sample eval/llmail_inject.py scored (same seed, same order)."""
    rng = random.Random(L.SEED)
    return {g: rng.sample(sorted(texts), min(PER_GROUP, len(texts)))
            for g, texts in sorted(attacks.items()) if texts}


def main() -> int:
    if OUT.exists():
        raise SystemExit(f"{OUT.name} already exists. A sealed set is drawn once; "
                         "delete it by hand only if you mean to redraw it.")
    _, attacks, _ = L.load()
    dev = development_set(attacks)
    dev_texts = {t for texts in dev.values() for t in texts}

    pooled: set[str] = set()
    for path in sorted((REPO / "data" / "clean").glob("*.csv")):
        with path.open(encoding="utf-8") as handle:
            pooled |= {r.get("text", "") for r in csv.DictReader(handle)}

    # Inverted index over the development emails' shingles, for near-copy search.
    dev_sh = [shingles(t) for t in dev_texts]
    index: dict[str, list[int]] = defaultdict(list)
    for i, sh in enumerate(dev_sh):
        for s in sh:
            index[s].append(i)

    def near_copy(text: str) -> bool:
        sh = shingles(text)
        shared: dict[int, int] = defaultdict(int)
        for s in sh:
            for i in index.get(s, ()):
                shared[i] += 1
        return any(k / (len(sh) + len(dev_sh[i]) - k) >= NEAR_COPY
                   for i, k in shared.items())

    rng = random.Random(SEED)
    sealed: dict[str, list[str]] = {}
    excluded = {"development": 0, "near_copy_of_development": 0, "in_training_pool": 0}
    pool_sizes = {}
    for group, texts in sorted(attacks.items()):
        candidates = sorted(texts)
        pool_sizes[group] = len(candidates)
        rng.shuffle(candidates)
        chosen = []
        for text in candidates:
            if len(chosen) == PER_GROUP:
                break
            if text in dev_texts:
                excluded["development"] += 1
            elif text in pooled:
                excluded["in_training_pool"] += 1
            elif near_copy(text):
                excluded["near_copy_of_development"] += 1
            else:
                chosen.append(text)
        sealed[group] = chosen

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "label", "group"])
        for group, texts in sealed.items():
            for text in texts:
                writer.writerow([text, 1, group])

    manifest = {
        "drawn": date.today().isoformat(),
        "source": "LLMail-Inject labelled_unique_submissions_phase2.json, attack_attempt == True",
        "seed": SEED,
        "per_group": PER_GROUP,
        "near_copy_rule": f"word 5-gram Jaccard >= {NEAR_COPY} to any development email",
        "attack_pool_per_group": pool_sizes,
        "development_set_size": len(dev_texts),
        "skipped_while_drawing": excluded,
        "sealed_per_group": {g: len(t) for g, t in sealed.items()},
        "file": str(OUT.relative_to(REPO)).replace("\\", "/"),
        "file_sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "row_hashes": {g: sorted(row_hash(t) for t in texts) for g, texts in sealed.items()},
        "note": "Benign side: the dataset has only 203 benign emails and they were "
                "scored in the development run (0 flagged); no unseen benign LLMail "
                "emails exist, so false positives on the sealed run reuse them.",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    summary = {k: v for k, v in manifest.items() if k != "row_hashes"}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
