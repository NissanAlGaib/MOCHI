"""Set the number in every in-text figure reference from the order of the figure captions.

    python eval/manuscript/fix_figure_refs.py "data/MOCHI-MANUSCRIPT (1).docx"

Figure references in the text are typed ("Figure 8 shows ..."), not cross-reference fields, so a figure added
earlier in the document leaves them pointing at the wrong figure. Each reference below names the caption it means;
its number is recomputed as that caption's position among the numbered (SEQ Figure) captions, which is the number
Word shows after the fields are updated. Run after every step that adds or removes a figure.
"""

import re
import sys

import docx
from docx.oxml.ns import qn

REFS = [  # (pattern with one (\d+) group, caption title it refers to)
    (r"as shown in Figure (\d+)\.", "Conceptual Framework of MOCHI"),
    (r"Figure (\d+) compares the two setups", "Typical Integration and Integration with MOCHI"),
    (r"threat handling \(Figure (\d+)\)", "MOCHI System Architecture"),
    (r"Figure (\d+) shows the conversion pipeline", "Attachment Conversion Pipeline"),
    (r"Figure (\d+) shows the words most strongly associated", "Word Cloud of the Training Split"),
    (r"Figure (\d+) summarizes the decision", "Trust-Based Decision Logic"),
    (r"Figure (\d+) shows the configuration", "Deployment Configuration"),
    (r"Figure (\d+) shows a record", "Attack Logging and Telemetry in JSON Format"),
    (r"as Figure (\d+) shows", "Experimental Protocol"),
    (r"as shown in Figure (\d+):", "Paired Comparison Procedure"),
    (r"McNemar's exact test \(Figure (\d+)\)", "Paired Comparison Procedure"),
]

d = docx.Document(sys.argv[1])
body = d.element.body


def text(p):
    return "".join(t.text or "" for t in p.iter(qn("w:t")))


# numbered figure captions, in document order
number = {}
n = 0
for p in body.iter(qn("w:p")):
    instr = "".join(x.text or "" for x in p.iter(qn("w:instrText")))
    if re.search(r"SEQ\s+Figure", instr) and text(p).startswith("Figure"):
        n += 1
        title = re.sub(r"^Figure\s*\S*\s*", "", text(p)).lstrip(". ").strip()
        number[title] = n


def caption_number(title):
    hits = [v for k, v in number.items() if k.startswith(title)]
    assert len(hits) == 1, (title, hits)
    return hits[0]


changed = []
for pattern, title in REFS:
    rx = re.compile(pattern)
    want = str(caption_number(title))
    found = 0
    for p in body.iter(qn("w:p")):
        style = p.find(qn("w:pPr") + "/" + qn("w:pStyle"))
        if style is not None and (style.get(qn("w:val")) in ("Caption", "TableofFigures")
                                  or style.get(qn("w:val")).startswith("TOC")):
            continue
        full = text(p)
        for m in rx.finditer(full):
            found += 1
            start, end = m.span(1)
            pos = 0
            for t in p.iter(qn("w:t")):
                s = t.text or ""
                if pos <= start and end <= pos + len(s):
                    if s[start - pos:end - pos] != want:
                        t.text = s[:start - pos] + want + s[end - pos:]
                        changed.append(f"{m.group(0)} -> Figure {want}")
                    break
                pos += len(s)
            else:
                raise AssertionError(("number split across runs", pattern))
    assert found, ("reference not found", pattern)
d.save(sys.argv[1])
print(f"{len(number)} numbered figures; references updated: {changed or 'none'}")
