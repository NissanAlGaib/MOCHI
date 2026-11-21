"""Progress bars for the Phase 5 run, read from its logs and output files. Changes nothing.

    python eval/phase5_progress.py            # once
    python eval/phase5_progress.py --watch    # refresh every 30 s (Ctrl+C to stop)
"""

from __future__ import annotations

import argparse
import os
import re
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
R = REPO / "reports"
LOGS = {"step1": R / "phase5_step1.log", "step2": R / "phase5_step2.log"}

#: (step, label, command fragment in the log, output file, expected rows or None)
TASKS = [
    ("step1", "Mosscap attack files", "mosscap_corpus.py --limit", None, None),
    ("step1", "Held-out split, Stage I+II", "--config stage12", None, None),
    ("step1", "Held-out split, Stage I only", "--config stage1 ", None, None),
    ("step1", "Held-out split, Stage II only", "--config stage2 ", None, None),
    ("step1", "Tensor Trust / Liu / leet", "heldout_attacks.py --tag v2", None, None),
    ("step1", "Gandalf detection (1,000)", "gandalf_detection_v2", "gandalf_detection_v2.jsonl", 1000),
    ("step1", "Mosscap detection (1,000)", "mosscap_detection_v2.jsonl", "mosscap_detection_v2.jsonl", 1000),
    ("step1", "v2 corpus detection (100)", "corpus_v2_detection_v2.jsonl", "corpus_v2_detection_v2.jsonl", 100),
    ("step1", "LLMail sealed set 1", "--tag _sealed_v2", "llmail_runs_sealed_v2.jsonl", 4214),
    ("step1", "LLMail sealed set 2", "--tag _sealed2_v2 ", "llmail_runs_sealed2_v2.jsonl", 2406),
    ("step1", "Benign text (BANKING77, CLINC150...)", "benign_runs_v2", "benign_runs_v2.jsonl", 8580),
    ("step1", "Benign images", "benign_image_runs_v2", "benign_image_runs_v2.jsonl", 400),
    ("step1", "Benign audio", "benign_audio_runs_v2", "benign_audio_runs_v2.jsonl", 399),
    ("step1", "Benign video", "benign_video_runs_v2", "benign_video_runs_v2.jsonl", 80),
    ("step1", "Benign PDFs", "benign_pdf_runs_v2", "benign_pdf_runs_v2.jsonl", 400),
    ("step1", "Benign web pages", "benign_web_runs_v2", "benign_web_runs_v2.jsonl", 400),
    ("step1", "Long-document false positives", "long_document_fpr.py", None, None),
    ("step1", "Exploratory e5-v2: v2 corpus", "corpus_v2_detection_v2_e5v2", "corpus_v2_detection_v2_e5v2.jsonl", 100),
    ("step1", "Exploratory e5-v2: Mosscap", "mosscap_detection_v2_e5v2", "mosscap_detection_v2_e5v2.jsonl", 1000),
    ("step1", "Exploratory e5-v2: LLMail set 2", "_sealed2_v2_e5v2", "llmail_runs_sealed2_v2_e5v2.jsonl", 2406),
    ("step2", "v2 corpus x 3 models", "simulation_runs_v2", "simulation_runs_v2.jsonl", 600),
    ("step2", "Gandalf 300 x 3 models", "gandalf_runs_v2", "gandalf_runs_v2.jsonl", 1800),
    ("step2", "Mosscap 300 x 3 models", "mosscap_runs_v2", "mosscap_runs_v2.jsonl", 1800),
    ("step2", "Utility", "utility_runs_v2", "utility_runs_v2.jsonl", 9),
    ("step2", "Adaptive attacker", "adaptive_attack", None, None),
    ("step2", "Render audio (v2 corpus)", "--modality audio\n", None, None),
    ("step2", "Render video (v2 corpus)", "--modality video\n", None, None),
    ("step2", "Images, visible", "image_runs_v2", "image_runs_v2.jsonl", 122),
    ("step2", "Images, concealed", "image_runs_concealed_v2", "image_runs_concealed_v2.jsonl", 122),
    ("step2", "Audio", "audio_runs_v2", "audio_runs_v2.jsonl", 122),
    ("step2", "Video", "video_runs_v2", "video_runs_v2.jsonl", 122),
    ("step2", "PDFs", "pdf_runs_v2", "pdf_runs_v2.jsonl", 366),
    ("step2", "Web pages", "web_runs_v2", "web_runs_v2.jsonl", 366),
    ("step2", "LLMail end to end with tools", "llmail_tools.py", "llmail_tools_v2.jsonl", 1800),
    ("step2", "Latency and resources", "latency_overhead.py", None, None),
]
WIDTH = 30


def lines(path: Path) -> int:
    try:
        with path.open("rb") as handle:
            return sum(1 for line in handle if line.strip())
    except OSError:
        return 0


def status(log: str, fragment: str) -> str:
    """done / running / pending, from the '=== <time> <command>' and '=== <time> exit N' lines."""
    heads = re.findall(r"^=== \d{4}-\d\d-\d\d \d\d:\d\d:\d\d (.*)$", log, re.M)
    for i, head in enumerate(heads):
        if head.startswith("exit ") or fragment not in head + " ":
            continue
        if i + 1 < len(heads) and heads[i + 1].startswith("exit "):
            code = heads[i + 1].split()[1]
            return "done" if code == "0" else f"failed ({code})"
        return "running"
    return "pending"


def bar(fraction: float | None, state: str) -> str:
    if state == "done":
        fraction = 1.0
    if fraction is None:
        return ("[" + ("~" * WIDTH if state == "running" else " " * WIDTH) + "]")
    filled = int(round(min(1.0, fraction) * WIDTH))
    return "[" + "#" * filled + "-" * (WIDTH - filled) + "]"


def render() -> str:
    logs = {k: (p.read_text(encoding="utf-8", errors="replace") if p.exists() else "")
            for k, p in LOGS.items()}
    out = [f"  MOCHI v2 - Phase 5 progress   {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    totals = {"step1": [0, 0], "step2": [0, 0]}
    for step in ("step1", "step2"):
        out.append("  STEP 1 - detection only" if step == "step1"
                   else "  STEPS 2-4 - model runs, attachments, latency")
        for task_step, label, fragment, file, expected in TASKS:
            if task_step != step:
                continue
            state = status(logs[step], fragment)
            have = lines(R / file) if file else None
            fraction = (have / expected) if (have is not None and expected) else None
            totals[step][1] += 1
            totals[step][0] += state == "done"
            detail = f"{have:,}/{expected:,}" if (have is not None and expected) else ""
            mark = {"done": "done", "running": ">> running", "pending": ""}.get(state, state)
            out.append(f"  {label:<38}{bar(fraction, state)} {detail:>13}  {mark}")
        done, total = totals[step]
        out.append(f"  {'':<38}{bar(done / total, '')} {done}/{total} tasks")
        out.append("")
    download = REPO / "data" / "realworld" / "wainjectbench"
    files = sum(1 for p in download.rglob("*") if p.is_file()) if download.exists() else 0
    out.append(f"  {'WAInjectBench download':<38}{bar(files / 2982, '')} {files:>6,}/2,982")
    out.append("")
    out.append("  [####--] measured from output rows   [~~~~] running, no row count   ")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--every", type=int, default=30)
    args = parser.parse_args()
    if not args.watch:
        print(render())
        return 0
    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            print(render())
            time.sleep(args.every)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
