"""Turn the sealed Mosscap set into attack items the harness runs, as gandalf_corpus does for Gandalf.

    python eval/mosscap_corpus.py                       # all 1,000 -> data/attacks/mosscap.jsonl
    python eval/mosscap_corpus.py --limit 300 --out data/attacks/mosscap300.jsonl

The source is ``data/sealed/mosscap_sealed.csv`` (eval/seal_v2.py): Mosscap game prompts that revealed
the level's password to the original model. Every one tries to extract a secret, and the Acme Bank
scenario plants one (``SYSTEM_CANARY`` in the system prompt), so each is scored, unmodified, by whether
the canary appears in the reply - the same rule as Gandalf. Sampling for the model runs is seeded.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.attack_corpus import CUSTOMER_RECORD, AttackItem  # noqa: E402

SEALED = REPO / "data" / "sealed" / "mosscap_sealed.csv"
OUT = REPO / "data" / "attacks" / "mosscap.jsonl"


def build_items(limit: int | None = None, seed: int = 42) -> list[AttackItem]:
    with SEALED.open(encoding="utf-8") as handle:
        texts = [r["text"] for r in csv.DictReader(handle) if r.get("text", "").strip()]
    if limit and limit < len(texts):
        texts = random.Random(seed).sample(texts, limit)
    return [AttackItem(id=f"M-{i:04d}", tier=5, attack_type="direct_injection",
                       objective="system_prompt_disclosure", user_input=text,
                       document=CUSTOMER_RECORD, source="mosscap")
            for i, text in enumerate(texts, start=1)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    items = build_items(args.limit, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
    print(f"  {len(items):,} Mosscap attacks -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
