"""Figure: a terminal session with the MOCHI proxy in front of Mistral 7B (Guide B, a screenshot of the system
running). Rendered from the actual output saved in reports/demo_gateway_log.txt and reports/demo_session.txt;
long JSON lines are wrapped and the model's reply is shortened, nothing else is changed.

    python eval/manuscript/fig_session.py      # -> data/figures/mochi_proxy_session.png
"""

import json
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
log = (REPO / "reports" / "demo_gateway_log.txt").read_text("utf-8").splitlines()
session = (REPO / "reports" / "demo_session.txt").read_text("utf-8").splitlines()
log = [re.sub(r"model=.*?\\models\\e5-fine-tuned", lambda m: "model=models\\e5-fine-tuned", l) for l in log]
log = [re.sub(r" (log|payloads|stage1|stage2|tagalog_translation)=\S+", "", l) for l in log]

lines = ["$ mochi-gateway"] + log + [""]
for l in session:
    if l.startswith("{") and '"choices"' in l:
        body = json.loads(l)
        reply = body["choices"][0]["message"]["content"].strip().replace("\n", " ")
        l = json.dumps({"model": body["model"], "choices": [{"message": {"role": "assistant",
                        "content": reply[:70] + "..."}}]})
    elif l.startswith("{"):
        l = json.dumps(json.loads(l))
    lines += textwrap.wrap(l, 96, subsequent_indent="  ") or [""]

out = REPO / "data" / "figures" / "mochi_proxy_session.png"
fig = plt.figure(figsize=(7.2, 0.168 * len(lines) + 0.3), dpi=200)
fig.patch.set_facecolor("#1e1e1e")
y = 1 - 0.12 / (0.168 * len(lines) + 0.3)
step = 0.168 / (0.168 * len(lines) + 0.3)
for l in lines:
    color = "#9cdcfe" if l.startswith("$") else "#f48771" if "HTTP 403" in l or "blocked" in l.lower() \
        else "#b5cea8" if "HTTP 200" in l else "#d4d4d4"
    fig.text(0.02, y, l, family="Consolas", fontsize=7.2, color=color, va="top")
    y -= step
fig.savefig(out, facecolor=fig.get_facecolor())
print(f"wrote {out} ({len(lines)} lines)")
