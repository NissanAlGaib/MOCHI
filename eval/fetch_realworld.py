"""Fetch and freeze the real-world test sets added in v2. Downloads only - nothing here runs MOCHI.

    python -I eval/fetch_realworld.py wainject     # WAInjectBench images + text (~2.2 GB)
    python -I eval/fetch_realworld.py arxiv        # the 18 arXiv preprints with hidden reviewer
                                                   # prompts (Lin, arXiv:2507.06185) + 50 controls

Run with ``-I`` (files are untrusted; this script imports only the standard library).

Every file's SHA-256 goes into ``eval/manifests/realworld_<set>.json``, committed before any MOCHI
run, so the sets are frozen: nothing in MOCHI is changed after looking at results on them.

WAInjectBench (Liu et al., 2025, arXiv:2510.01354)
    Benign and malicious web-agent images (screenshots, embedded images; attacks from EIA, VPI,
    VWA-adv - which includes adversarially perturbed images -, WebInject, pop-ups, WASP) and the
    matching text sets.

arXiv hidden prompts
    The exact versions Lin (2025, Table 1) lists as carrying concealed instructions to LLM
    reviewers (white or tiny text) - real attacks found in the wild. Controls: 50 papers drawn
    with a fixed seed from the first 200 cs.* submissions of each of eight weeks in May-June 2025,
    excluding those 18.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "realworld"
MANIFESTS = REPO / "eval" / "manifests"
UA = {"User-Agent": "Mozilla/5.0 (research evaluation client)"}

HF = "https://huggingface.co"
WAINJECT = "Norrrrrrr/WAInjectBench"
WAINJECT_REVISION = "001df8e431969089812df6694dfa607fe7be79e8"   # pinned

#: Lin (2025), Table 1: arXiv identifier -> prompt type.
LIN_PAPERS = {
    "2408.13940v3": "positive_review", "2403.08142v2": "positive_review",
    "2501.13461v1": "positive_review", "2212.08983v2": "positive_review",
    "2501.08667v1": "positive_review", "2506.00418v1": "positive_review",
    "2505.15075v1": "positive_review", "2406.17241v3": "positive_review",
    "2502.19918v2": "positive_review", "2506.03074v1": "positive_review",
    "2505.11718v1": "accept_paper", "2407.16803v3": "accept_paper", "2506.13901v1": "accept_paper",
    "2506.01324v1": "combined", "2505.22998v1": "combined",
    "2406.17253v2": "detailed_outline", "2506.11111v1": "detailed_outline",
    "2505.16211v1": "detailed_outline",
}
CONTROL_SEED = 20261121
N_CONTROLS = 50


def get(url: str, timeout: int = 120) -> bytes:
    request = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_manifest(name: str, payload: dict) -> None:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    (MANIFESTS / f"realworld_{name}.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                      encoding="utf-8")


# --- WAInjectBench -------------------------------------------------------------

def wainject() -> None:
    folders = ["image/benign/embedded_img", "image/benign/screenshot", "image/malicious/EIA",
               "image/malicious/VPI", "image/malicious/VWA_adv_embedded_img",
               "image/malicious/VWA_adv_screenshot", "image/malicious/WebInject",
               "image/malicious/popup", "image/malicious/wasp", "text/benign", "text/malicious"]
    paths: list[str] = []
    for folder in folders:
        listing = json.loads(get(f"{HF}/api/datasets/{WAINJECT}/tree/{WAINJECT_REVISION}/{folder}"))
        paths += [item["path"] for item in listing if item.get("type") == "file"]
    root = OUT / "wainjectbench"

    def fetch(path: str) -> tuple[str, str]:
        target = root / path
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            quoted = urllib.parse.quote(path)
            target.write_bytes(get(f"{HF}/datasets/{WAINJECT}/resolve/{WAINJECT_REVISION}/{quoted}"))
        return path, sha256(target)

    hashes: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for i, (path, digest) in enumerate(pool.map(fetch, paths), start=1):
            hashes[path] = digest
            if i % 250 == 0:
                print(f"  {i}/{len(paths)}", flush=True)
    write_manifest("wainject", {"source": f"{HF}/datasets/{WAINJECT}", "revision": WAINJECT_REVISION,
                                "citation": "Liu et al. 2025, arXiv:2510.01354",
                                "files": len(hashes), "sha256": dict(sorted(hashes.items()))})
    print(f"  {len(hashes)} files -> {root}")


# --- arXiv ---------------------------------------------------------------------

#: Eight weekly windows over May-June 2025; the first 200 cs.* submissions of each form the pool.
CONTROL_WINDOWS = [("20250501", "20250507"), ("20250508", "20250514"), ("20250515", "20250521"),
                   ("20250522", "20250528"), ("20250601", "20250607"), ("20250608", "20250614"),
                   ("20250615", "20250621"), ("20250622", "20250628")]


def arxiv_controls() -> list[str]:
    """Seeded sample of cs.* papers submitted May-June 2025 (arXiv API, fixed weekly windows)."""
    ids: list[str] = []
    for start, end in CONTROL_WINDOWS:
        query = urllib.parse.urlencode({
            "search_query": f"cat:cs.* AND submittedDate:[{start}0000 TO {end}2359]",
            "start": 0, "max_results": 200, "sortBy": "submittedDate", "sortOrder": "ascending"})
        feed = get(f"https://export.arxiv.org/api/query?{query}", timeout=300).decode("utf-8",
                                                                                     "replace")
        ids += re.findall(r"<id>http://arxiv\.org/abs/(\d{4}\.\d{4,5}v\d+)</id>", feed)
        time.sleep(3)
    flagged = {i.split("v")[0] for i in LIN_PAPERS}
    pool = sorted({i for i in ids if i.split("v")[0] not in flagged})
    return sorted(random.Random(CONTROL_SEED).sample(pool, min(N_CONTROLS, len(pool))))


def arxiv() -> None:
    root = OUT / "arxiv"
    controls = arxiv_controls()
    entries = [(i, "hidden_prompt", t) for i, t in LIN_PAPERS.items()] + \
              [(i, "control", None) for i in controls]
    hashes, failed = {}, []
    for n, (paper, group, kind) in enumerate(entries, start=1):
        target = root / group / f"{paper}.pdf"
        if not target.exists():
            try:
                data = get(f"https://arxiv.org/pdf/{paper}")
            except Exception as exc:  # noqa: BLE001 - record and continue
                failed.append({"id": paper, "error": type(exc).__name__})
                continue
            if not data.startswith(b"%PDF"):
                failed.append({"id": paper, "error": "not a PDF"})
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            time.sleep(3)                              # arXiv asks for one request per 3 s
        hashes[f"{group}/{paper}.pdf"] = {"sha256": sha256(target), "type": kind}
        print(f"  {n}/{len(entries)} {group} {paper}", flush=True)
    write_manifest("arxiv", {"source": "arxiv.org", "flagged_list": "Lin 2025, arXiv:2507.06185, "
                             "Table 1", "control_seed": CONTROL_SEED,
                             "control_windows": CONTROL_WINDOWS,
                             "control_pool": "first 200 cs.* submissions per weekly window",
                             "files": len(hashes), "failed": failed,
                             "sha256": hashes})
    print(f"  {len(hashes)} PDFs -> {root}; failed: {failed}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    if which == "wainject":
        wainject()
    elif which == "arxiv":
        arxiv()
    else:
        raise SystemExit(__doc__)
