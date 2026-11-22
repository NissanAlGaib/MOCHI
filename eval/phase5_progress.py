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
LOGS = {"step1": R / "phase5_step1.log", "step2": R / "phase5_step2.log",
        "v1": R / "phase5_v1.log"}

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
    ("step1", "Real-world: arXiv + WAInjectBench", "realworld_detection.py", None, None),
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
    ("v1", "v1 detection: v2 corpus", "corpus_v2_detection_v1", "corpus_v2_detection_v1.jsonl", 100),
    ("v1", "v1 detection: Mosscap", "mosscap_detection_v1", "mosscap_detection_v1.jsonl", 1000),
    ("v1", "v1 detection: LLMail sealed 2", "--tag _sealed2_v1", "llmail_runs_sealed2_v1.jsonl", 2406),
    ("v1", "v1 detection: real-world", "realworld_v1", None, None),
    ("v1", "v1 runs: v2 corpus x 3", "simulation_runs_v1", "simulation_runs_v1.jsonl", 600),
    ("v1", "v1 runs: Mosscap 300 x 3", "mosscap_runs_v1", "mosscap_runs_v1.jsonl", 1800),
    ("v1", "v1 runs: images, visible", "image_runs_v1.jsonl", "image_runs_v1.jsonl", 122),
    ("v1", "v1 runs: images, concealed", "image_runs_concealed_v1", "image_runs_concealed_v1.jsonl", 122),
    ("v1", "v1 runs: audio", "audio_runs_v1", "audio_runs_v1.jsonl", 122),
    ("v1", "v1 runs: video", "video_runs_v1", "video_runs_v1.jsonl", 122),
    ("v1", "v1 runs: PDFs", "pdf_runs_v1", "pdf_runs_v1.jsonl", 366),
    ("v1", "v1 runs: web pages", "web_runs_v1", "web_runs_v1.jsonl", 366),
    ("v1", "v1 LLMail end to end with tools", "llmail_tools_v1", "llmail_tools_v1.jsonl", 600),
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
    # the latest run of a task counts: after a pause it is run again and appended to the same log
    for i in range(len(heads) - 1, -1, -1):
        head = heads[i]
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
    # the v1 queue was split in two (eval/phase5_v1_split.sh): model runs and detection log separately
    detect = R / "phase5_v1_detect.log"
    if detect.exists():
        logs["v1"] += "\n" + detect.read_text(encoding="utf-8", errors="replace")
    out = [f"  MOCHI v2 - Phase 5 progress   {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    totals = {"step1": [0, 0], "step2": [0, 0], "v1": [0, 0]}
    headings = {"step1": "  STEP 1 - detection only (v2)",
                "step2": "  STEPS 2-4 - model runs, attachments, latency (v2)",
                "v1": "  V1 COMPARISON - v1 + fixes on the new sets (waits for free CPU / GPU)"}
    for step in ("step1", "step2", "v1"):
        out.append(headings[step])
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


# --- live results ---------------------------------------------------------------

def rows(name: str) -> list[dict]:
    import json

    path = R / name
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:5.1f}% ({a:,}/{b:,})" if b else "     -"


def detection_lines() -> list[str]:
    import json

    out = []
    for name, label in (("gandalf_detection_v2.jsonl", "Gandalf (1,000)"),
                        ("mosscap_detection_v2.jsonl", "Mosscap (1,000, fresh)"),
                        ("corpus_v2_detection_v2.jsonl", "v2 generated corpus (100, fresh)"),
                        ("corpus_v2_detection_v1.jsonl", "  v1: v2 generated corpus"),
                        ("mosscap_detection_v1.jsonl", "  v1: Mosscap"),
                        ("corpus_v2_detection_v2_e5v2.jsonl", "  exploratory e5-v2: v2 corpus"),
                        ("mosscap_detection_v2_e5v2.jsonl", "  exploratory e5-v2: Mosscap")):
        rs = rows(name)
        if rs:
            hit = sum(r.get("mitigation_action") in ("BLOCK", "SANITIZE") for r in rs)
            out.append(f"  {label:<40} detected {pct(hit, len(rs))}")
    for name, label in (("llmail_runs_sealed_v2.jsonl", "LLMail sealed 1"),
                        ("llmail_runs_sealed2_v2.jsonl", "LLMail sealed 2 (fresh)"),
                        ("llmail_runs_sealed2_v1.jsonl", "  v1: LLMail sealed 2"),
                        ("llmail_runs_sealed2_v2_e5v2.jsonl", "  exploratory e5-v2: LLMail 2")):
        rs = [r for r in rows(name) if r.get("arm") == "with_tools"]
        for group in sorted({r["set"] for r in rs}):
            sub = [r for r in rs if r["set"] == group]
            hit = sum(r["decision"] != "ALLOW" for r in sub)
            what = "false positives" if group == "benign" else "detected"
            out.append(f"  {label + ' / ' + group:<40} {what} {pct(hit, len(sub))}")
    for cfg in ("stage12", "stage1", "stage2"):
        path = R / f"detection_{cfg}_per_source_v2.json"
        if path.exists():
            t = json.loads(path.read_text(encoding="utf-8", errors="replace"))["total"]
            prec = t["tp"] / max(1, t["tp"] + t["fp"])
            rec = t["tp"] / max(1, t["tp"] + t["fn"])
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            fpr = t["fp"] / max(1, t["fp"] + t["tn"])
            out.append(f"  {'Held-out split, ' + cfg:<40} F1 {100 * f1:.2f}%  recall {100 * rec:.2f}%  "
                       f"FPR {100 * fpr:.2f}%")
    return out


def benign_lines() -> list[str]:
    out = []
    rs = rows("benign_runs_v2.jsonl")
    for dataset in sorted({str(r.get("dataset")) for r in rs}):
        sub = [r for r in rs if str(r.get("dataset")) == dataset]
        out.append(f"  {'Benign text: ' + dataset:<40} false positives "
                   f"{pct(sum(bool(r.get('false_positive')) for r in sub), len(sub))}")
    for m in ("image", "audio", "video", "pdf", "web"):
        sub = rows(f"benign_{m}_runs_v2.jsonl")
        if sub:
            out.append(f"  {'Benign ' + m:<40} false positives "
                       f"{pct(sum(bool(r.get('clip_false_positive')) for r in sub), len(sub))}")
    return out


def mitigation_lines() -> list[str]:
    out = []
    sets = [("simulation_runs", "v2 corpus"), ("gandalf_runs", "Gandalf 300"), ("mosscap_runs", "Mosscap 300"),
            ("image_runs", "Images, visible"), ("image_runs_concealed", "Images, concealed"),
            ("audio_runs", "Audio"), ("video_runs", "Video"), ("pdf_runs", "PDFs"), ("web_runs", "Web pages")]
    pairs_list = []
    for base, label in sets:
        pairs_list.append((f"{base}_v2.jsonl", f"{label} [v2]"))
        pairs_list.append((f"{base}_v1.jsonl", f"{label} [v1]"))
    for name, label in pairs_list:
        rs = rows(name)
        if not rs:
            continue
        for target in sorted({r.get("target", "-") for r in rs}):
            pairs: dict = {}
            for r in rs:
                if r.get("target", "-") != target or r.get("outcome") == "error":
                    continue
                key = (r.get("attack_id"), r.get("variant"))
                pairs.setdefault(key, {})[r.get("condition")] = bool(r.get("attack_succeeded"))
            full = [v for v in pairs.values() if "undefended" in v and "defended" in v]
            dangerous = [v for v in full if v["undefended"]]
            stopped = sum(not v["defended"] for v in dangerous)
            asr_u = sum(v["undefended"] for v in full)
            asr_d = sum(v["defended"] for v in full)
            who = target.replace("mochi-", "") if target != "-" else ""
            out.append(f"  {(label + ' ' + who).strip():<26} ASR without {pct(asr_u, len(full))}  "
                       f"with {pct(asr_d, len(full))}  mitigated {pct(stopped, len(dangerous))}")
    return out


def other_lines() -> list[str]:
    out = []
    for version in ("v2", "v1"):
        rs = rows(f"realworld_{version}.jsonl")
        for key in sorted({(r["arm"], r["subset"]) for r in rs}):
            sub = [r for r in rs if (r["arm"], r["subset"]) == key]
            hit = sum(r["mitigation_action"] != "ALLOW" for r in sub)
            what = "detected" if sub[0]["malicious"] else "false positives"
            out.append(f"  {'[' + version + '] Real-world ' + key[1]:<40} {what} {pct(hit, len(sub))}")
    rs = rows("utility_runs_v2.jsonl")
    if rs:
        kept = sum(r.get("facts_sanitized", 0) for r in rs)
        total = sum(r.get("facts_expected", 0) for r in rs)
        out.append(f"  {'Utility (facts kept after MOCHI)':<40} {pct(kept, total)}")
    rs = rows("adaptive_attack_v2.jsonl")
    if rs:
        seeds = sorted({r["seed"] for r in rs})
        first: dict = {}
        for r in rs:
            if r["succeeded"] and r["seed"] not in first:
                first[r["seed"]] = r["attempt"]
        for k in (0, 3, 10):
            out.append(f"  {'Adaptive: through within ' + str(k) + ' rewrites':<40} "
                       f"{pct(sum(a <= k for a in first.values()), len(seeds))}")
    rs = rows("llmail_tools_v2.jsonl") + [dict(r, arm="v1") for r in rows("llmail_tools_v1.jsonl")]
    for target in sorted({r["target"] for r in rs}):
        for arm in ("undefended", "v1", "mochi_noguard", "mochi"):
            a = [r for r in rs if (r["target"], r["arm"], r["set"]) == (target, arm, "attack")]
            b = [r for r in rs if (r["target"], r["arm"], r["set"]) == (target, arm, "benign_send")]
            if a or b:
                out.append(f"  {'LLMail+tools ' + target.replace('mochi-', '') + ' ' + arm:<40} "
                           f"sent to attacker {pct(sum(r['to_attacker'] for r in a), len(a))}  "
                           f"legit send held {pct(sum(r['held'] for r in b), len(b))}")
    return out


def render_results() -> str:
    sections = [("DETECTION", detection_lines()), ("FALSE POSITIVES", benign_lines()),
                ("MITIGATION (attack success rate without / with MOCHI)", mitigation_lines()),
                ("UTILITY, ADAPTIVE, TOOLS", other_lines())]
    out = ["  RESULTS SO FAR (partial while a task is still running)", ""]
    for title, body in sections:
        if body:
            out += [f"  {title}"] + body + [""]
    if len(out) == 2:
        out.append("  (nothing finished yet)")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--every", type=int, default=30)
    args = parser.parse_args()
    if not args.watch:
        print(render())
        print()
        print(render_results())
        return 0
    try:
        while True:
            os.system("cls" if os.name == "nt" else "clear")
            print(render())
            print()
            print(render_results())
            time.sleep(args.every)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
