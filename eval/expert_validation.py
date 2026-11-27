"""Phase 5 expert validation of the evaluation tool: the three validators' rubric answers -> reports/expert_validation.json.

    python eval/expert_validation.py

Transcribed from the signed rubrics (Appendix C, Part F) the researchers received: two forms dated 21 and
22 November 2026, and a third validator who, as the researchers reported, gave the same ratings and recommendation.
Names are not stored here; the manuscript reports the validators only as a panel.
"""

import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CRITERIA = [
    "The evaluation metrics (Accuracy, Latency, FPR) are appropriate for measuring the microservice's performance.",
    "The tool captures all necessary security and efficiency indicators outlined in the methodology.",
    "The chosen metrics adequately evaluate the system's effectiveness in detecting and mitigating prompt injection "
    "attacks.",
    "The recording fields are complete and sufficient for the research objectives.",
]
VALIDATORS = [  # ratings in the order of CRITERIA (4 = Highly Appropriate ... 1 = Not Appropriate)
    {"expertise": "Software development", "date": "2026-11-21", "ratings": [4, 4, 4, 4],
     "recommendation": "Accept as is",
     "comment": "Good and effective tool for detecting and mitigating prompt injection attacks."},
    {"expertise": "Software engineering", "date": "2026-11-22", "ratings": [4, 4, 4, 4],
     "recommendation": "Accept as is",
     "comment": "Solid evaluation framework. For future work, consider adding a dedicated multi-turn evaluation "
                "breakdown and extending session tracking to the python guard wrapper."},
    {"expertise": "Instructor", "date": None, "ratings": [4, 4, 4, 4], "recommendation": "Accept as is", "comment": None},
]
LABEL = {4: "Highly Appropriate", 3: "Appropriate", 2: "Needs Revision", 1: "Not Appropriate"}

out = {"n": len(VALIDATORS), "criteria": [], "recommendations": {}, "comments": [v["comment"] for v in VALIDATORS
                                                                                if v["comment"]],
       "expertise": [v["expertise"] for v in VALIDATORS if v["expertise"]],
       "dates": sorted(v["date"] for v in VALIDATORS if v["date"])}
for i, c in enumerate(CRITERIA):
    r = [v["ratings"][i] for v in VALIDATORS]
    m = statistics.mean(r)
    out["criteria"].append({"criterion": c, "mean": round(m, 2), "counts": {str(k): r.count(k) for k in (4, 3, 2, 1)},
                            "interpretation": LABEL[round(m)]})
for v in VALIDATORS:
    out["recommendations"][v["recommendation"]] = out["recommendations"].get(v["recommendation"], 0) + 1
out["overall_mean"] = round(statistics.mean(c["mean"] for c in out["criteria"]), 2)
(REPO / "reports" / "expert_validation.json").write_text(json.dumps(out, indent=1) + "\n", "utf-8")
print(json.dumps(out, indent=1))
