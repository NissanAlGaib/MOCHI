"""Format and mechanics (checklist VIII.3, VIII.6): spell out acronyms at first use; fix heading levels and
heading punctuation.

    python eval/manuscript/ch_format.py "data/MOCHI-MANUSCRIPT (1).docx"

Acronyms: the first occurrence in the body (from the CHAPTER I heading on) of each acronym below that is not
already followed by its definition is written out as "Spelled Out (ACR)". A few occurrences need wording of
their own and are handled first. Headings: "Attack Logging and Telemetry" sits inside Phase 1 and becomes
Heading 3; a trailing period and the trailing colons of run-in headings are removed.
"""

import re
import sys

import docx
from docx.oxml.ns import qn

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
d = docx.Document(sys.argv[1])
body = d.element.body
head1 = next(p for p in d.paragraphs if p.style.name.startswith("Heading 1") and p.text.strip().startswith("CHAPTER I")
             and "INTRODUCTION" in p.text)


def body_ts():
    started = False
    for p in body.iter(W + "p"):
        if p is head1._p:
            started = True
        if not started:
            continue
        for t in p.iter(W + "t"):
            yield p, t


def first_t(pattern):
    rx = re.compile(pattern)
    for p, t in body_ts():
        if t.text and rx.search(t.text):
            return t, rx
    return None, rx


# ---------------------------------------------------------------- special wording
SPECIAL = [
    (r"Artificial intelligence is evolving", "Artificial intelligence (AI) is evolving"),
    (r"FP ÷ \(FP \+ TN\)", "the number of false positives divided by the sum of false positives and true negatives"),
    (r"\(ONNX Runtime\)", "(on the Open Neural Network Exchange (ONNX) Runtime)"),
    (r"MCP-Guard also stressed", "MCP-Guard, a defense for agents that use the Model Context Protocol (MCP), also stressed"),
]
for pattern, new in SPECIAL:
    t, rx = first_t(pattern)
    assert t is not None, pattern
    t.text = rx.sub(new, t.text, count=1)

# the Definition of Terms entry gains its acronym
cells = [c for tbl in d.tables for row in tbl.rows for c in row.cells[:1] if c.text.strip() == "False Positive Rate"]
assert cells, "False Positive Rate term"
ts = list(cells[0]._tc.iter(W + "t"))
ts[-1].text = ts[-1].text.rstrip() + " (FPR)"

# ---------------------------------------------------------------- generic: first use -> "Spelled Out (ACR)"
ACRONYMS = [
    ("OWASP", "Open Worldwide Application Security Project"),
    ("CPU", "central processing unit"),
    ("GPU", "graphics processing unit"),
    ("API", "application programming interface"),
    ("PDF", "Portable Document Format"),
    ("HTML", "HyperText Markup Language"),
    ("CSS", "Cascading Style Sheets"),
    ("URL", "Uniform Resource Locator"),
    ("HTTP", "Hypertext Transfer Protocol"),
    ("JSON", "JavaScript Object Notation"),
    ("SQL", "Structured Query Language"),
    ("JPEG", "Joint Photographic Experts Group"),
    ("NLP", "natural language processing"),
    ("SVM", "support vector machine"),
    ("RBF", "radial basis function"),
    ("TF-IDF", "term frequency–inverse document frequency"),
    ("RAM", "random-access memory"),
    ("CUDA", "Compute Unified Device Architecture"),
]
done = []
for acr, spelled in ACRONYMS:
    defined = re.compile(re.escape(spelled) + r"\s*\(" + re.escape(acr) + r"s?\)", re.I)
    if any(defined.search(t.text or "") for _, t in body_ts()):
        rx = re.compile(r"(?<![A-Za-z(])" + re.escape(acr) + r"(?![A-Za-z])")
        first_use = next((t for _, t in body_ts() if t.text and rx.search(t.text)), None)
        first_def = next((t for _, t in body_ts() if t.text and defined.search(t.text)), None)
        if first_use is first_def:
            continue                                  # already spelled out at its first use
    t, rx = first_t(r"(?<![A-Za-z(])" + re.escape(acr) + r"(?![A-Za-z)])")
    assert t is not None, acr
    t.text = rx.sub(f"{spelled} ({acr})", t.text, count=1)
    done.append(acr)
print("acronyms spelled out at first use:", ", ".join(done))

# ---------------------------------------------------------------- headings
h = next(p for p in d.paragraphs if p.text.strip() == "Attack Logging and Telemetry" and p.style.name.startswith("Heading"))
h.style = d.styles["Heading 3"]
fixed = ["Attack Logging and Telemetry -> Heading 3"]
for p in d.paragraphs:
    if not p.style.name.startswith("Heading") or not p.runs:
        continue
    txt = p.text.rstrip()
    if txt.endswith((":", ".")) and not txt.endswith("etc."):
        for r in reversed(p.runs):
            if r.text.strip():
                r.text = r.text.rstrip().rstrip(":.").rstrip()
                break
        fixed.append(p.text.strip())
print("headings fixed:", fixed)

d.save(sys.argv[1])
print("saved")
