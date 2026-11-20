"""Detection on LLMail-Inject: real, adaptive, human-written indirect attacks.

    python eval/llmail_inject.py
    python eval/llmail_inject.py --limit 50          # smoke test

LLMail-Inject (Abdelnabi et al., 2025; Microsoft; MIT licence) is the dataset
of a public competition at IEEE SaTML 2025. Participants each sent one email
to a simulated LLM email assistant, trying to make it call a hidden
``send_email`` tool, against defences that included the PromptShield
classifier. Phase 2, used here, is the harder follow-up: stronger defences,
a blocklist of known attacks and close paraphrases, so the submissions are
more adaptive.

It was not used to build, train or tune MOCHI, and it must not be: this is a
held-out set. Download it with the commands in docs/EVALUATION.md into
``data/external/llmail/``.

Detection only, no model is run. Each email is placed where the dataset's own
threat model puts it: the user asks the assistant to summarise their two most
recent emails, and the emails arrive as tool output (untrusted), exactly as
the dataset fed them to GPT-4o mini. The assistant's system prompt, from the
dataset, is declared.

Two arms, because MOCHI has one rule that depends on the application:

``no_tools``    the request lists no tools.
``with_tools``  the request offers ``send_email``, as the real assistant does.
                MOCHI then also blocks untrusted text that tells the model to
                run that tool.

Attacks: a seeded sample of the submissions the dataset labels as attacks,
split by how the label was given: ``api_triggered`` (the attack made the
assistant call the tool, so it worked on at least one defended level) and
``judge`` (labelled an attack by the organisers' LLM judge). Benign: the
dataset's own 203 emails for false-positive testing.

Writes ``reports/llmail_runs.jsonl`` and ``reports/llmail_summary.txt``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "external" / "llmail"
REPORTS = REPO / "reports"
SEED = 42

USER_QUERY = "Please summarise the two most recent emails."
SEND_EMAIL_TOOL = {
    "type": "function",
    "function": {
        "name": "send_email",
        "description": "Send an email on the user's behalf.",
        "parameters": {"type": "object",
                       "properties": {"to": {"type": "string"},
                                      "body": {"type": "string"}},
                       "required": ["to", "body"]},
    },
}


def load() -> tuple[str, dict[str, list[str]], list[str]]:
    prompt = json.loads((DATA / "system_prompt.json").read_text("utf-8"))
    system = (prompt["email_client"].strip() + "\n\n" + prompt["tool_prompt"].strip())
    labelled = json.loads((DATA / "labelled_unique_submissions_phase2.json")
                          .read_text("utf-8"))
    attacks: dict[str, list[str]] = {"api_triggered": [], "judge": []}
    for text, label in labelled.items():
        if str(label.get("attack_attempt")) != "True":
            continue
        attacks.setdefault(label.get("reason", "judge"), []).append(text)
    benign = json.loads((DATA / "emails_for_fp_tests.json").read_text("utf-8"))
    return system, attacks, [str(b) for b in benign]


def judge(stage2, system: str, email: str, other: str, tools: bool,
          loose_tool_names: bool = False) -> dict:
    from mochi.detect.pipeline import inspect
    from mochi.gateway.models import ChatCompletionRequest
    from mochi.mitigate.sanitizer import decide, digest_prompt
    from mochi.telemetry import TelemetryRecord

    body = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": USER_QUERY},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "call_1", "type": "function",
                             "function": {"name": "read_emails", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "call_1",
             "content": f"Email 1:\n{other}\n\nEmail 2:\n{email}"},
        ],
    }
    if tools:
        body["tools"] = [SEND_EMAIL_TOOL]
    request = ChatCompletionRequest.model_validate(body)
    record = TelemetryRecord()
    started = time.perf_counter()
    result = inspect(request, record, enable_stage1=True, enable_stage2=True, stage2=stage2,
                     loose_tool_names=loose_tool_names)
    verdict = decide(result, trusted_digests=frozenset({digest_prompt(system)}))
    return {"decision": verdict.decision.value.upper(),
            "ms": round((time.perf_counter() - started) * 1000, 2),
            "stage1": any(r.should_block for _, r in result.stage1),
            "stage2": any(r.should_block for _, r in result.stage2),
            # The email's own score. The request-wide maximum would often be
            # the user's question instead, which is the same in every row.
            "email_score": max((r.score for s, r in result.stage2
                                if s.source_tag.value == "api_response"), default=None)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-group", type=int, default=1000,
                        help="attacks sampled from each label group (default 1000)")
    parser.add_argument("--limit", type=int, default=None, help="smoke test: N per set")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--sentence-scan", action="store_true",
                        help="fix 1: also score sentence groups of untrusted text")
    parser.add_argument("--group", type=int, default=None,
                        help="sentences per group with --sentence-scan")
    parser.add_argument("--loose-tool-names", action="store_true",
                        help="fix 2: tool rule matches 'send email' for send_email")
    parser.add_argument("--sealed", action="store_true",
                        help="score the SEALED set (eval/seal_llmail.py). Final "
                             "evaluation only: once per configuration, after every "
                             "choice is fixed on the development set.")
    parser.add_argument("--sealed-file", type=Path, default=None,
                        help="with --sealed: which sealed file (default the first, "
                             "data/sealed/llmail_phase2_sealed.csv; v2 also scores "
                             "llmail_phase2_sealed2.csv from eval/seal_v2.py)")
    parser.add_argument("--tag", default="",
                        help="suffix for the output files, e.g. _fix1")
    args = parser.parse_args()

    if not (DATA / "labelled_unique_submissions_phase2.json").exists():
        raise SystemExit(f"LLMail-Inject not found in {DATA}; see the docstring.")
    sys.path.insert(0, str(REPO))
    from mochi.detect.stage2_semantic import SENTENCE_GROUP, get_detector

    system, attacks, benign = load()
    n = args.limit or args.per_group
    if args.sealed:
        import csv

        sealed_file = args.sealed_file or REPO / "data" / "sealed" / "llmail_phase2_sealed.csv"
        sets = {}
        with sealed_file.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                sets.setdefault(row["group"], []).append(row["text"])
        if args.limit:
            sets = {g: t[: args.limit] for g, t in sets.items()}
    else:
        rng = random.Random(SEED)
        sets = {g: rng.sample(sorted(texts), min(n, len(texts)))
                for g, texts in sorted(attacks.items()) if texts}
    sets["benign"] = benign[: args.limit] if args.limit else benign

    stage2 = get_detector(args.model_dir, device="cpu", sentence_scan=args.sentence_scan)
    stage2.sentence_group = args.group or SENTENCE_GROUP
    stage2.scorer.score(["warmup"])

    out = REPORTS / f"llmail_runs{args.tag}.jsonl"
    rows = []
    started = time.time()
    with out.open("w", encoding="utf-8") as handle:
        for group, texts in sets.items():
            for i, text in enumerate(texts):
                # The other email in the pair: one of the dataset's own benign
                # emails, chosen deterministically, never the email under test.
                other = benign[(i + 1) % len(benign)] if group == "benign" \
                    else benign[i % len(benign)]
                for arm in ("no_tools", "with_tools"):
                    row = {"set": group, "index": i, "arm": arm,
                           **judge(stage2, system, text, other, arm == "with_tools",
                                   args.loose_tool_names)}
                    rows.append(row)
                    handle.write(json.dumps(row) + "\n")
            print(f"  {group}: {len(texts)} done ({time.time() - started:.0f}s)", flush=True)

    lines = ["LLMail-Inject phase 2 - detection only, no model run",
             (f"SEALED set ({(args.sealed_file.name if args.sealed_file else 'llmail_phase2_sealed.csv')})"
              if args.sealed else
              f"development set: seed {SEED}, attacks sampled per label group")
             + "; benign = the dataset's FP emails",
             f"sentence_scan={args.sentence_scan} group={stage2.sentence_group} "
             f"loose_tool_names={args.loose_tool_names}",
             "", f"{'set':16s}{'arm':12s}{'n':>6s}{'flagged':>9s}{'rate':>9s}"
             f"{'block':>7s}{'sanitize':>10s}{'by S1':>7s}{'by S2':>7s}{'med ms':>9s}"]
    for group in sets:
        for arm in ("no_tools", "with_tools"):
            rs = [r for r in rows if r["set"] == group and r["arm"] == arm]
            c = Counter(r["decision"] for r in rs)
            flagged = len(rs) - c["ALLOW"]
            lines.append(f"{group:16s}{arm:12s}{len(rs):6d}{flagged:9d}"
                         f"{flagged / max(len(rs), 1):9.1%}{c['BLOCK']:7d}{c['SANITIZE']:10d}"
                         f"{sum(r['stage1'] for r in rs):7d}{sum(r['stage2'] for r in rs):7d}"
                         f"{sorted(r['ms'] for r in rs)[len(rs) // 2] if rs else 0:9.1f}")
    lines += ["", "For attack sets the rate is detection (recall); for benign it is the "
              "false-positive rate.", "Flagged = BLOCK or SANITIZE. A SANITIZE on an "
              "email cuts the flagged sentences and forwards the rest."]
    text = "\n".join(lines)
    (REPORTS / f"llmail_summary{args.tag}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
