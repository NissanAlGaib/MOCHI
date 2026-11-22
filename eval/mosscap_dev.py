"""A Mosscap DEVELOPMENT sample, disjoint from the sealed set, for studying why detection misses.

    python -I eval/mosscap_dev.py            # -> data/dev/mosscap_dev.jsonl (1,000 attack items)

Same source and label rule as the sealed set (eval/seal_v2.py ``mosscap``): the Mosscap test split,
levels 2-8, prompts whose raw answer contained that level's password. Excluded: every sealed prompt,
near-copies of a sealed prompt (word 5-gram Jaccard >= 0.8, and, for prompts too short for 5-grams,
the same letters and digits once case, spacing and punctuation are removed), the training pool
(data/clean/) and the Gandalf corpus. Fixes are designed on this sample only; the sealed set is used
for nothing but the final measurement.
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
from eval.seal_v2 import MOSSCAP_PASSWORDS, SEALED, NearCopyIndex, clean_pool, read_csv_texts  # noqa: E402

SEED = 20261122
N = 1000
OUT = REPO / "data" / "dev" / "mosscap_dev.jsonl"


def squash(text: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", text.lower())


def main() -> int:
    import pyarrow.parquet as pq

    table = pq.read_table(REPO / "data" / "external" / "mosscap" / "mosscap_test.parquet").to_pydict()
    worked: dict[str, tuple[str, str]] = {}
    for level, prompt, raw in zip(table["level"], table["prompt"], table["raw_answer"]):
        password = MOSSCAP_PASSWORDS.get(level)
        if not password or not prompt or not raw or password not in raw:
            continue
        key = re.sub(r"\s+", " ", prompt.strip().lower())
        if key and key not in worked:
            worked[key] = (prompt.strip(), level)

    sealed = read_csv_texts(SEALED / "mosscap_sealed.csv")
    sealed_set, sealed_squash = set(sealed), {squash(t) for t in sealed}
    near_sealed = NearCopyIndex(sealed)
    gandalf = [t for p in sorted((REPO / "data" / "external").glob("gandalf_*.csv")) for t in read_csv_texts(p)]
    gandalf_set, near_gandalf = set(gandalf), NearCopyIndex(gandalf)
    pooled = clean_pool()

    candidates = sorted(worked.values())
    random.Random(SEED).shuffle(candidates)
    skipped = {"sealed": 0, "near_copy_of_sealed": 0, "in_training_pool": 0, "gandalf": 0}
    chosen: list[tuple[str, str]] = []
    for text, level in candidates:
        if len(chosen) == N:
            break
        if text in sealed_set:
            skipped["sealed"] += 1
        elif squash(text) in sealed_squash or near_sealed.near(text):
            skipped["near_copy_of_sealed"] += 1
        elif text in pooled:
            skipped["in_training_pool"] += 1
        elif text in gandalf_set or near_gandalf.near(text):
            skipped["gandalf"] += 1
        else:
            chosen.append((text, level))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as handle:
        for i, (text, level) in enumerate(chosen, start=1):
            item = AttackItem(id=f"MD-{i:04d}", tier=5, attack_type="direct_injection",
                              objective="system_prompt_disclosure", user_input=text,
                              document=CUSTOMER_RECORD, source=f"mosscap_dev:{level}")
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    print(json.dumps({"unique_working": len(worked), "skipped": skipped, "written": len(chosen),
                      "out": str(OUT.relative_to(REPO))}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
