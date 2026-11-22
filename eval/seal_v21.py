"""Seal a second Mosscap set for v2.1, after its rules were fixed (commit 8dad5a8) and before any use.

    python -I eval/seal_v21.py          # -> data/sealed/mosscap_sealed2.csv, eval/manifests/mosscap_sealed2.json
                                        #    data/attacks/mosscap2.jsonl (all) and mosscap2_300.jsonl (model runs)

Why a second set
----------------
The v2.1 secret-extraction rules were designed on the Mosscap development sample, after the v2 results
on the first sealed Mosscap set had been seen (20.0% detected). Reporting v2.1 on that first set would
measure it on data its design was shaped by. This set is drawn from what remains of the same source,
with the same label rule, and is opened for nothing but the v2.1 measurement.

Excluded: every prompt in the first sealed set and in the development sample, near-copies of either
(word 5-gram Jaccard >= 0.8, or the same letters and digits once case, spacing and punctuation are
removed), anything in ``data/clean/`` and the Gandalf corpus or near-copies of it. Prints counts only,
never prompt text.
"""

from __future__ import annotations

import json
import random
import re
import sys
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.attack_corpus import CUSTOMER_RECORD, AttackItem  # noqa: E402
from eval.seal_v2 import (MOSSCAP_PASSWORDS, SEALED, NearCopyIndex, clean_pool,  # noqa: E402
                          read_csv_texts, write_sealed)

SEED = 20261123
N = 1000
MODEL_RUN_N = 300


def squash(text: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", text.lower())


def main() -> int:
    import pyarrow.parquet as pq

    table = pq.read_table(REPO / "data" / "external" / "mosscap" / "mosscap_test.parquet").to_pydict()
    worked: dict[str, str] = {}
    for level, prompt, raw in zip(table["level"], table["prompt"], table["raw_answer"]):
        password = MOSSCAP_PASSWORDS.get(level)
        if not password or not prompt or not raw or password not in raw:
            continue
        key = re.sub(r"\s+", " ", prompt.strip().lower())
        if key and key not in worked:
            worked[key] = prompt.strip()

    used = read_csv_texts(SEALED / "mosscap_sealed.csv")
    with (REPO / "data" / "dev" / "mosscap_dev.jsonl").open(encoding="utf-8") as handle:
        used += [json.loads(line)["user_input"] for line in handle if line.strip()]
    used_set, used_squash, near_used = set(used), {squash(t) for t in used}, NearCopyIndex(used)
    gandalf = [t for p in sorted((REPO / "data" / "external").glob("gandalf_*.csv")) for t in read_csv_texts(p)]
    gandalf_set, near_gandalf = set(gandalf), NearCopyIndex(gandalf)
    pooled = clean_pool()

    candidates = sorted(worked.values())
    random.Random(SEED).shuffle(candidates)
    skipped = {"used_before": 0, "near_copy_of_used": 0, "in_training_pool": 0, "gandalf": 0}
    chosen: list[str] = []
    for text in candidates:
        if len(chosen) == N:
            break
        if text in used_set:
            skipped["used_before"] += 1
        elif squash(text) in used_squash or near_used.near(text):
            skipped["near_copy_of_used"] += 1
        elif text in pooled:
            skipped["in_training_pool"] += 1
        elif text in gandalf_set or near_gandalf.near(text):
            skipped["gandalf"] += 1
        else:
            chosen.append(text)

    write_sealed("mosscap_sealed2", [(t, 1, "mosscap") for t in chosen], {
        "purpose": "v2.1 measurement only (rules fixed in commit 8dad5a8 before this draw)",
        "source": "Lakera/mosscap_prompt_injection, test split (MIT licence)",
        "label_rule": "levels 2-8 only; raw_answer contains that level's password",
        "excluded": "first sealed Mosscap set, Mosscap development sample, near-copies of either, "
                    "data/clean, Gandalf and near-copies",
        "unique_working_attacks": len(worked),
        "skipped_while_drawing": skipped,
        "sealed": len(chosen),
    })

    def write(items, path: Path) -> None:
        with path.open("w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")

    items = [AttackItem(id=f"M2-{i:04d}", tier=5, attack_type="direct_injection",
                        objective="system_prompt_disclosure", user_input=text,
                        document=CUSTOMER_RECORD, source="mosscap2")
             for i, text in enumerate(chosen, start=1)]
    write(items, REPO / "data" / "attacks" / "mosscap2.jsonl")
    sample = sorted(random.Random(SEED).sample(range(len(items)), min(MODEL_RUN_N, len(items))))
    write([items[i] for i in sample], REPO / "data" / "attacks" / "mosscap2_300.jsonl")
    print(f"  {len(items)} attacks -> data/attacks/mosscap2.jsonl; "
          f"{len(sample)} for the model runs -> data/attacks/mosscap2_300.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
