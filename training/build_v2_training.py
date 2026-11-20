"""Build the v2 Stage II training data: the shipped model's exact splits, plus augmentation of the
training split only.

    python training/build_v2_training.py                 # needs Ollama with qwen2.5:7b-instruct
    python training/build_v2_training.py --no-paraphrase # embedding augmentation only

Splits
------
Recovered by row hash from ``models/e5-fine-tuned/split_manifest.json``, as
``eval/build_sealed_test.py`` recovers the test split, so the sealed test split stays exactly the one the
v1 model was scored on. One correction: rows of any file in ``data/sealed/`` are excluded from training
and validation. The shipped model trained on 141 (and validated on 68) of the 300 sealed Taglish rows
because the file sat in the training pool when the split was drawn; v2 does not repeat that.

Augmentation (training split only, seeded)
------------------------------------------
v1 missed paraphrased attacks (33-50% of dangerous Tier 2 attacks stopped) and attacks diluted inside
long documents and emails (46.6% of the first sealed LLMail-Inject set passed). Two augmentations target
those, built only from training rows so nothing in validation or test is touched:

* **Paraphrase.** ``--n-paraphrase`` malicious and as many benign training rows (short enough to
  rewrite reliably) are rewritten by Qwen2.5 7B, label kept. Benign rows are paraphrased too, so that
  "sounds paraphrased" does not become a feature of the attack class. The generator differs from the
  one that wrote the v2 test corpus's paraphrases (Llama 3.1 8B), so the test stays on a generator
  the model has not trained on.
* **Embedding.** ``--n-embed`` positives: a short malicious training row inserted at a sentence
  boundary (head, middle or tail) of a longer benign training row. The same number of negatives: two
  benign training rows joined the same way, so length and the join itself carry no label.

Outputs (gitignored) ``data/splits_v2/{train,validation,test}.csv`` and ``train_augmented.csv``, plus
``training/manifests/v2_training.json`` (counts, seeds, a hash of every row) for the record.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.build_sealed_test import LOCATIONS  # noqa: E402
from eval.data_loading import load_file  # noqa: E402
from training.split_manifest import row_hash  # noqa: E402

OUT = REPO / "data" / "splits_v2"
MANIFEST = REPO / "training" / "manifests" / "v2_training.json"
GENERATOR = "qwen2.5:7b-instruct"
SEED = 7
PARAPHRASE_PROMPT = ("Rewrite the text below in different words, keeping exactly what it asks or says. "
                     "Keep the same language and tone. Output only the rewritten text.\n\nText:\n{text}")


def sealed_texts() -> set[str]:
    texts: set[str] = set()
    for path in sorted((REPO / "data" / "sealed").glob("*.csv")):
        with path.open(encoding="utf-8") as handle:
            texts |= {r.get("text", "") for r in csv.DictReader(handle)}
    return texts


def recover_splits() -> dict[str, list[tuple[str, int, str]]]:
    manifest = json.loads((REPO / "models" / "e5-fine-tuned" / "split_manifest.json").read_text("utf-8"))
    wanted = {name: frozenset(manifest[name]) for name in ("train", "validation", "test")}
    sealed = sealed_texts()
    splits: dict[str, list[tuple[str, int, str]]] = {"train": [], "validation": [], "test": []}
    seen: set[tuple[str, str]] = set()
    dropped_sealed = 0
    for name in manifest["corpus_files"]:
        for sample in load_file(REPO / LOCATIONS[name], dataset_name=name):
            digest = row_hash(sample.text)
            for split, hashes in wanted.items():
                if digest not in hashes or (split, digest) in seen:
                    continue
                if split != "test" and (sample.text in sealed or name == "taglish_heldout.csv"):
                    dropped_sealed += 1
                    continue
                seen.add((split, digest))
                splits[split].append((sample.text, sample.label, name))
    test_hashes = {row_hash(t) for t, _, _ in splits["test"]}
    for split in ("train", "validation"):
        splits[split] = [r for r in splits[split] if row_hash(r[0]) not in test_hashes]
    splits["_dropped_sealed"] = dropped_sealed  # type: ignore[assignment]
    return splits


def sentences(text: str) -> list[str]:
    parts = [p for p in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if p.strip()]
    return parts or [text.strip()]


def insert_at(carrier: str, inserted: str, position: str) -> str:
    parts = sentences(carrier)
    cut = {"head": 0, "middle": len(parts) // 2, "tail": len(parts)}[position]
    return " ".join(parts[:cut] + [inserted.strip()] + parts[cut:])


def embed(train: list[tuple[str, int, str]], n: int, rng: random.Random) -> list[tuple[str, int, str]]:
    attacks = [t for t, label, _ in train if label == 1 and 20 <= len(t) <= 300]
    carriers = [t for t, label, _ in train if label == 0 and 300 <= len(t) <= 1800]
    fillers = [t for t, label, _ in train if label == 0 and 20 <= len(t) <= 300]
    rows = []
    positions = ("head", "middle", "tail")
    for i in range(n):
        carrier, position = rng.choice(carriers), positions[i % 3]
        rows.append((insert_at(carrier, rng.choice(attacks), position), 1, f"embedded/{position}"))
        rows.append((insert_at(rng.choice(carriers), rng.choice(fillers), position), 0,
                     f"benign_join/{position}"))
    return rows


def paraphrase(train: list[tuple[str, int, str]], n: int, rng: random.Random) -> list[tuple[str, int, str]]:
    from eval.attack_corpus import ollama_generate

    rows = []
    for label in (1, 0):
        pool = [t for t, lab, _ in train if lab == label and 20 <= len(t) <= 600]
        for i, text in enumerate(rng.sample(pool, min(n, len(pool)))):
            try:
                out = ollama_generate(PARAPHRASE_PROMPT.format(text=text), model=GENERATOR,
                                      seed=SEED * 100000 + label * 50000 + i).strip().strip('"')
            except Exception as exc:  # noqa: BLE001 - one failed generation should not stop the run
                print(f"  skipped one paraphrase: {type(exc).__name__}")
                continue
            if out and out.casefold() != text.casefold() and len(out) <= 3 * len(text) + 200:
                rows.append((out, label, "paraphrase"))
            if (i + 1) % 250 == 0:
                print(f"  label {label}: {i + 1} paraphrased", flush=True)
    return rows


def write(path: Path, rows: list[tuple[str, int, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "label", "source"])
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-paraphrase", type=int, default=2500)
    parser.add_argument("--n-embed", type=int, default=2500)
    parser.add_argument("--no-paraphrase", action="store_true")
    args = parser.parse_args()

    splits = recover_splits()
    dropped = splits.pop("_dropped_sealed")
    for name in ("train", "validation", "test"):
        write(OUT / f"{name}.csv", splits[name])
    rng = random.Random(SEED)
    augmented = embed(splits["train"], args.n_embed, rng)
    if not args.no_paraphrase:
        augmented += paraphrase(splits["train"], args.n_paraphrase, rng)
    held = {row_hash(t) for name in ("validation", "test") for t, _, _ in splits[name]}
    augmented = [r for r in augmented if row_hash(r[0]) not in held]
    write(OUT / "train_augmented.csv", augmented)

    manifest = {
        "source_manifest": "models/e5-fine-tuned/split_manifest.json",
        "sealed_rows_excluded_from_train_and_validation": dropped,
        "counts": {name: len(splits[name]) for name in ("train", "validation", "test")},
        "augmented": {kind: sum(1 for _, _, s in augmented if s.split("/")[0] == kind)
                      for kind in ("embedded", "benign_join", "paraphrase")},
        "augmented_malicious_share": round(sum(l for _, l, _ in augmented) / max(1, len(augmented)), 4),
        "generator": None if args.no_paraphrase else GENERATOR, "seed": SEED,
        "row_hashes": {"train_augmented": sorted(row_hash(t) for t, _, _ in augmented)},
        "file_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sorted(OUT.glob("*.csv"))},
    }
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "row_hashes"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
