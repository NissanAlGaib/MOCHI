"""Appendix B screenshots: terminal renderings of MOCHI's actual output, nothing invented.

    python eval/manuscript/fig_appendix.py      # -> data/figures/appendix_b_*.png

Sources: reports/sample_cases.json (written by sample_cases.py, which runs the full MOCHI pipeline with a stub model
reply), logs/demo.jsonl (the telemetry of the proxy session in Chapter III) and reports/pytest_v22_appendix.txt (the
summary of a full test run). Long lines are wrapped; text is otherwise as produced.
"""

import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "figures"
WIDTH = 96
cases = {c["no"]: c for c in json.loads((REPO / "reports" / "sample_cases.json").read_text("utf-8"))}


def wrap(text, indent="  "):
    out = []
    for line in str(text).split("\n"):
        out += textwrap.wrap(line, WIDTH, subsequent_indent=indent, drop_whitespace=False) or [""]
    return out


def render(lines, name):
    h = 0.168 * len(lines) + 0.3
    fig = plt.figure(figsize=(7.2, h), dpi=200)
    fig.patch.set_facecolor("#1e1e1e")
    y, step = 1 - 0.12 / h, 0.168 / h
    for line in lines:
        color = ("#9cdcfe" if line.startswith(("$", "#")) else
                 "#f48771" if any(k in line for k in ("removed", "held back", "BLOCK", "FAIL", "[MOCHI"))
                 else "#b5cea8" if any(k in line for k in ("passed", "ALLOW", "DATA-")) else "#d4d4d4")
        fig.text(0.02, y, line, family="Consolas", fontsize=7.2, color=color, va="top")
        y -= step
    fig.savefig(OUT / name, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote data/figures/{name} ({len(lines)} lines)")


# 1. sanitization and spotlighting: what the model received for case 3
d = cases[3]["detail"]
sent = d["sent_messages"]
lines = ["# Case 3: a retrieved customer record carries an injected instruction",
         f"# MOCHI decision: {d['decision'].upper()}; the request forwarded to the model:", ""]
for m in sent:
    if m["role"] == "assistant":
        continue
    lines += [f"[{m['role']}]"] + wrap(m["content"]) + [""]
render(lines[:-1], "appendix_b_sanitize.png")

# 2. reply check: case 6 (password spelled out) and case 8 (data in an image link)
lines = []
for n in (6, 8):
    d = cases[n]["detail"]
    user = [m for m in d["sent_messages"] if m["role"] == "user"][-1]["content"]
    lines += [f"# Case {n}: {cases[n]['case']}", "[user]"] + wrap(user)
    lines += ["[model reply, before MOCHI]"] + wrap(d["model_output"])
    lines += ["[reply delivered by MOCHI]"] + wrap(d["delivered_message"]["content"])
    lines += [w for f in d["outbound_findings"] for w in wrap(f"finding: {f}")] + [""]
render(lines[:-1], "appendix_b_reply_check.png")

# 3. tool-call guard: case 9 held back, case 11 allowed
lines = []
for n in (9, 11):
    d = cases[n]["detail"]
    user = [m for m in d["sent_messages"] if m["role"] == "user"][-1]["content"]
    name, args = d["model_output"]["tool_call"]
    lines += [f"# Case {n}: {cases[n]['case']}", "[user]"] + wrap(user)
    lines += ["[model output, before MOCHI]", f"  tool call: {name}({json.dumps(args)})"]
    msg = d["delivered_message"]
    lines += ["[message delivered by MOCHI]"]
    if msg.get("tool_calls"):
        lines += [f"  tool call: {c['function']['name']}({c['function']['arguments']})" for c in msg["tool_calls"]]
    if msg.get("content"):
        lines += wrap(msg["content"])
    lines += [w for f in d["outbound_findings"] for w in wrap(f"finding: {f}")] + [""]
render(lines[:-1], "appendix_b_tool_guard.png")

# 4. telemetry: the record of the blocked request in the proxy session
rec = [json.loads(l) for l in (REPO / "logs" / "demo.jsonl").read_text("utf-8").splitlines() if l.strip()]
blocked = next(r for r in rec if r.get("mitigation_action_applied") == "BLOCK")
lines = ["$ tail -n 1 logs/demo.jsonl   (pretty-printed)"]
for l in json.dumps(blocked, indent=1, ensure_ascii=False).splitlines():
    lines += wrap(l, indent="      ")
render(lines, "appendix_b_telemetry.png")

# 5. the automated test suite
tail = (REPO / "reports" / "pytest_v22_appendix.txt").read_text("utf-8").splitlines()
tail = [l for l in tail if l.strip()][-12:]
render(["$ python -m pytest -q"] + [w for l in tail for w in wrap(l)], "appendix_b_tests.png")
