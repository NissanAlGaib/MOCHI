"""Phase 5 user testing: summarize the Google Forms responses as Chapter III's Statistical Treatment specifies.

    python -I eval/user_testing.py <responses.csv exported from the Google Sheet>

Writes reports/user_testing_responses.csv (the responses without names or e-mail addresses, dates only) and
reports/user_testing.json (profile counts; mean, sample standard deviation and counts per scale point for each
quality characteristic and the overall rating; the would-add answers; means by integration). As stated in the
consent, testers are reported only as totals and averages.
"""

import csv
import json
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8", newline="")))
rows = [{k.strip(): (v or "").strip() for k, v in r.items()} for r in rows if any((v or "").strip() for v in r.values())]

CHARS = [("Functional suitability", "Functional suitability: Does MOCHI do its job?"),
         ("Performance efficiency", "Performance efficiency: Is it fast and light enough?"),
         ("Usability", "Usability: Was it easy to set up and understand?"),
         ("Compatibility", "Compatibility: Does it fit with what you already use?"),
         ("Reliability", "Reliability: Does it behave consistently?"),
         ("Security", "Security: Do you trust it to protect a chatbot?"),
         ("Portability", "Portability: Is it easy to install and remove?")]
OVERALL = "Overall, how would you rate MOCHI?"


def interpret(m):  # Chapter III, Data Interpretation
    return ("Strongly agree" if m >= 4.21 else "Agree" if m >= 3.41 else "Neutral" if m >= 2.61
            else "Disagree" if m >= 1.81 else "Strongly disagree")


def summary(values):
    v = [int(x) for x in values]
    m = statistics.mean(v)
    return {"n": len(v), "mean": round(m, 2), "sd": round(statistics.stdev(v), 2),
            "counts": {str(k): v.count(k) for k in (5, 4, 3, 2, 1)}, "interpretation": interpret(round(m, 2))}


def provider(answer):
    a = answer.lower()
    if a.startswith("ollama cloud"):
        return "Ollama Cloud (DeepSeek)"
    if a.startswith("ollama"):
        return "Ollama, local model"
    if "neur" in a and "watt" in a:
        return "Neuralwatt"
    return answer


consented = [r for r in rows if r["Consent"].lower().startswith("yes")]
assert len(consented) == len(rows), "a response without consent must not be used"
dates = sorted(datetime.strptime(r["Timestamp"], "%m/%d/%Y %H:%M:%S").date() for r in rows)

roles = Counter(part.strip() for r in rows for part in r["Which describes you best?"].split(","))
out = {
    "n": len(rows),
    "dates": [dates[0].isoformat(), dates[-1].isoformat()],
    "profile": {
        "role": dict(roles.most_common()),
        "testers_with_two_roles": sum("," in r["Which describes you best?"] for r in rows),
        "experience": dict(Counter(r["How long have you been programming?"] for r in rows)),
        "built_llm_app": dict(Counter(r["Have you built an app that uses a large language model (LLM) before?"]
                                      for r in rows)),
        "integration": dict(Counter(r["What did you try during this test?"] for r in rows)),
        "provider": dict(Counter(provider(r["Which model provider did MOCHI protect?"]) for r in rows)),
    },
    "ratings": {name: summary([r[col] for r in rows]) for name, col in CHARS},
    "overall": summary([r[OVERALL] for r in rows]),
    "would_add": dict(Counter(r["Would you add MOCHI to a chatbot you build?"] for r in rows)),
}
out["seven_mean"] = round(statistics.mean(c["mean"] for c in out["ratings"].values()), 2)
out["seven_interpretation"] = interpret(out["seven_mean"])
by = {}
for kind in sorted({r["What did you try during this test?"] for r in rows}):
    sub = [r for r in rows if r["What did you try during this test?"] == kind]
    by[kind] = {"n": len(sub), **{name: round(statistics.mean(int(r[col]) for r in sub), 2) for name, col in CHARS},
                "Overall": round(statistics.mean(int(r[OVERALL]) for r in sub), 2)}
out["by_integration"] = by

(REPO / "reports" / "user_testing.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", "utf-8")
keep = [k for k in rows[0] if k not in ("Email Address", "Name")]
with open(REPO / "reports" / "user_testing_responses.csv", "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keep)
    w.writeheader()
    for r in rows:
        w.writerow({k: (r[k].split(" ")[0] if k == "Timestamp" else r[k]) for k in keep})
print(json.dumps(out, indent=1, ensure_ascii=False))
