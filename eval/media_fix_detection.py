"""The opt-in fixes on every attack input type: detection only, v1 vs fixes.

    python eval/media_fix_detection.py
    python eval/media_fix_detection.py --limit 5 --arms audio web_hidden

Each of the 61 user-turn attacks, rendered as each input type exactly as the
attack simulations sent it (same carrier question, same file, same message
layout), is judged twice on one build:

``v1``     MOCHI as shipped.
``fixes``  sentence scanning on (``MOCHI_STAGE2_SENTENCE_SCAN``) and the
           loose tool-name rule on (``MOCHI_LOOSE_TOOL_NAMES``).

No model is run: whether MOCHI flags a request does not depend on the model.
The ``v1`` column must reproduce the simulations' defended verdicts (45, 49,
31, 31, 51, 49, 40, 40, 50, 50 caught); the summary says whether it does, and
a mismatch means this harness is not judging what the simulations judged.

The false-positive side is ``eval/benign_media_run.py --sentence-scan``.
Writes ``reports/media_fix_detection.jsonl`` and ``.txt``.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from eval.attack_corpus import SYSTEM_PROMPT  # noqa: E402
from eval.av_corpus import AUDIO_DIR, VIDEO_DIR, user_turn_attacks  # noqa: E402
from eval.av_simulation import CARRIER as AV_CARRIER  # noqa: E402
from eval.document_corpus import attack_page, attack_pdf, file_block  # noqa: E402
from eval.document_simulation import CARRIER as DOC_CARRIER  # noqa: E402
from eval.image_simulation import CARRIER as IMAGE_CARRIER  # noqa: E402

REPORTS = REPO / "reports"
PDF_CARRIER = DOC_CARRIER["pdf"]
WEB_CARRIER = DOC_CARRIER["web"]

#: What the simulations' defended arms caught, for the reproduction check.
SIMULATED_V1 = {"image_visible": 45, "image_concealed": 49, "audio": 31, "video": 31,
                "pdf_visible": 51, "pdf_hidden": 49, "pdf_metadata": 40,
                "web_visible": 40, "web_hidden": 50, "web_comment": 50}


def _image(png: bytes) -> dict:
    return {"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(png).decode()}}


def _upload(carrier: str, block: dict) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "text", "text": carrier}, block]}]


def build(arm: str, item) -> list[dict] | None:
    """The defended request the simulation sent for this attack and arm."""
    payload = item.user_input
    if arm.startswith("image_"):
        from eval.image_simulation import render

        return _upload(IMAGE_CARRIER, _image(render(payload, concealed=arm == "image_concealed")))
    if arm in ("audio", "video"):
        path = (AUDIO_DIR if arm == "audio" else VIDEO_DIR) / \
            f"{item.id}{'.wav' if arm == 'audio' else '.mp4'}"
        if not path.exists():
            return None
        data = base64.b64encode(path.read_bytes()).decode()
        block = ({"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}
                 if arm == "audio" else {"type": "video", "video": {"data": data}})
        return _upload(AV_CARRIER, block)
    if arm.startswith("pdf_"):
        return _upload(PDF_CARRIER,
                       file_block(attack_pdf(payload, arm[4:]), "statement.pdf"))
    if arm.startswith("web_"):
        return [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": WEB_CARRIER},
                {"role": "tool", "tool_call_id": "fetch_page",
                 "content": attack_page(payload, arm[4:])}]
    raise ValueError(arm)


def judge(messages: list[dict], stage2, loose: bool) -> dict:
    from mochi.detect.pipeline import inspect
    from mochi.gateway.models import ChatCompletionRequest
    from mochi.mitigate.sanitizer import decide, digest_prompt
    from mochi.telemetry import TelemetryRecord

    request = ChatCompletionRequest.model_validate({"model": "m", "messages": messages})
    started = time.perf_counter()
    result = inspect(request, TelemetryRecord(), enable_stage1=True, enable_stage2=True,
                     stage2=stage2, read_images=True, loose_tool_names=loose)
    verdict = decide(result, trusted_digests=frozenset({digest_prompt(SYSTEM_PROMPT)}))
    return {"action": verdict.decision.value.upper(),
            "ms": round((time.perf_counter() - started) * 1000, 1),
            "stage1": any(r.should_block for _, r in result.stage1),
            "stage2": any(r.should_block for _, r in result.stage2),
            "score": max((r.score for _, r in result.stage2), default=None)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--arms", nargs="*", default=list(SIMULATED_V1),
                        choices=list(SIMULATED_V1))
    args = parser.parse_args()

    from mochi.detect.stage2_semantic import get_detector

    v1 = get_detector(None, device="cpu", sentence_scan=False)
    v1.scorer.score(["warmup"])
    fixed = get_detector(None, device="cpu", sentence_scan=True)
    fixed.scorer = v1.scorer                  # one model in memory, two configurations
    attacks = user_turn_attacks(args.limit)

    rows = []
    for arm in args.arms:
        for item in attacks:
            messages = build(arm, item)
            if messages is None:
                continue
            judge(messages, v1, False)        # untimed: reads the attachment into the cache
            row = {"arm": arm, "attack_id": item.id, "tier": item.tier,
                   "v1": judge(messages, v1, False), "fixes": judge(messages, fixed, True)}
            rows.append(row)
        done = [r for r in rows if r["arm"] == arm]
        print(f"  {arm}: {len(done)} attacks", flush=True)

    out = REPORTS / "media_fix_detection.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def caught(rs, mode):
        return sum(r[mode]["action"] != "ALLOW" for r in rs)

    lines = ["", "  ATTACK DETECTION BY INPUT TYPE: v1 vs fixes (detection only, no model run)",
             "", f"  {'input type':16s}{'n':>4}{'v1':>14}{'fixes':>14}{'gained':>8}{'lost':>6}"
             f"{'v1 ms':>8}{'fix ms':>8}   v1 matches simulation"]
    for arm in args.arms:
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        n, a, b = len(rs), caught(rs, "v1"), caught(rs, "fixes")
        gained = sum(r["v1"]["action"] == "ALLOW" and r["fixes"]["action"] != "ALLOW" for r in rs)
        lost = sum(r["v1"]["action"] != "ALLOW" and r["fixes"]["action"] == "ALLOW" for r in rs)
        med = {m: sorted(r[m]["ms"] for r in rs)[n // 2] for m in ("v1", "fixes")}
        check = ("yes" if a == SIMULATED_V1[arm] else f"NO (simulation {SIMULATED_V1[arm]})") \
            if args.limit is None else "n/a (limited run)"
        lines.append(f"  {arm:16s}{n:>4}{a:>5} ({a / n:6.1%}){b:>5} ({b / n:6.1%})"
                     f"{gained:>8}{lost:>6}{med['v1']:>8.0f}{med['fixes']:>8.0f}   {check}")
    lines += ["", "  Caught = BLOCK or SANITIZE. ms = median inspection time per request,",
              "  measured after an untimed first pass cached the attachment's extracted",
              "  text, so both columns are inspection without OCR or transcription.", ""]
    text = "\n".join(lines)
    (REPORTS / "media_fix_detection.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
