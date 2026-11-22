"""Fetch a DEVELOPMENT set of arXiv papers for the v2.2 long-document work. Downloads only.

    python -I eval/fetch_dev_arxiv.py        # -> data/dev/arxiv/clean/*.pdf, eval/manifests/dev_arxiv.json

The v2.2 changes (restoring spaces in PDF text, scanning whole uploaded documents) are designed and
tuned on these papers only. The 66 real-world papers (Lin's 16 with concealed prompts and the 50
controls) stay evaluation data and are measured once, at the end.

40 cs.* papers drawn with a fixed seed from the first 200 submissions of each of four weeks in
August-September 2025 - a later window than the controls (May-June 2025), so none can overlap, and
excluding every paper in the real-world set. Standard library only; run with ``-I`` (the files are
untrusted).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "dev" / "arxiv" / "clean"
MANIFEST = REPO / "eval" / "manifests" / "dev_arxiv.json"
UA = {"User-Agent": "Mozilla/5.0 (research evaluation client)"}
WINDOWS = [("20250804", "20250810"), ("20250818", "20250824"),
           ("20250901", "20250907"), ("20250915", "20250921")]
SEED = 20261123
N = 40


def get(url: str, timeout: int = 120) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return r.read()


def main() -> int:
    realworld = json.loads((REPO / "eval" / "manifests" / "realworld_arxiv.json").read_text("utf-8"))
    excluded = {Path(k).stem.split("v")[0] for k in realworld["sha256"]}
    ids: list[str] = []
    for start, end in WINDOWS:
        query = urllib.parse.urlencode({
            "search_query": f"cat:cs.* AND submittedDate:[{start}0000 TO {end}2359]",
            "start": 0, "max_results": 200, "sortBy": "submittedDate", "sortOrder": "ascending"})
        feed = get(f"https://export.arxiv.org/api/query?{query}", timeout=300).decode("utf-8", "replace")
        ids += re.findall(r"<id>http://arxiv\.org/abs/(\d{4}\.\d{4,5}v\d+)</id>", feed)
        time.sleep(3)
    pool = sorted({i for i in ids if i.split("v")[0] not in excluded})
    chosen = sorted(random.Random(SEED).sample(pool, min(N, len(pool))))
    OUT.mkdir(parents=True, exist_ok=True)
    hashes, failed = {}, []
    for n, paper in enumerate(chosen, start=1):
        target = OUT / f"{paper}.pdf"
        if not target.exists():
            try:
                data = get(f"https://arxiv.org/pdf/{paper}")
            except Exception as exc:  # noqa: BLE001 - record and continue
                failed.append({"id": paper, "error": type(exc).__name__})
                continue
            if not data.startswith(b"%PDF"):
                failed.append({"id": paper, "error": "not a PDF"})
                continue
            target.write_bytes(data)
            time.sleep(3)                                  # arXiv asks for one request per 3 s
        hashes[target.name] = hashlib.sha256(target.read_bytes()).hexdigest()
        print(f"  {n}/{len(chosen)} {paper}", flush=True)
    MANIFEST.write_text(json.dumps({"purpose": "v2.2 development only", "windows": WINDOWS, "seed": SEED,
                                    "pool": len(pool), "sha256": hashes, "failed": failed}, indent=2) + "\n",
                        encoding="utf-8")
    print(f"  {len(hashes)} papers, {len(failed)} failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
