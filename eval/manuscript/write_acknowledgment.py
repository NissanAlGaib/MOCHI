"""Write the Acknowledgment page from eval/manuscript/acknowledgment.txt, in place of the template's placeholder.

    python eval/manuscript/write_acknowledgment.py "data/MOCHI-MANUSCRIPT (1).docx"

The text file is the one to edit (the rebuild starts from the template, so an edit made in Word would be lost).
Lines starting with # are notes; paragraphs are separated by blank lines; the last block is the signature, one
bold, flush-right line per name. Bracketed parts still to be filled in are counted and reported.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402

from docx_tools import Doc, Writer  # noqa: E402

SRC = Path(__file__).resolve().parent / "acknowledgment.txt"
lines = [l.rstrip() for l in SRC.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("#")]
blocks = [b for b in re.split(r"\n\s*\n", "\n".join(lines)) if b.strip()]
assert len(blocks) > 1, "acknowledgment.txt needs at least one paragraph and the signature"
# body paragraphs are joined into one line each; the signature keeps one line per name
paras = [" ".join(b.split()) for b in blocks[:-1]]
signature = [l.strip() for l in blocks[-1].splitlines() if l.strip()]

D = Doc(sys.argv[1])
ps = D.d.paragraphs
i = next(j for j, p in enumerate(ps) if p.text.strip() == "Acknowledgment" and p.style.name.startswith("Heading"))
holder = ps[i + 1]
assert holder.text.startswith("<This section recognizes"), holder.text[:40]
w = Writer(D, after=holder._p)
for text in paras:
    last = w.para(holder, text)
last.paragraph_format.keep_with_next = True          # the signature never stands alone on a page
for k, name in enumerate(signature):               # the signature: as the researchers set it in Word (Normal style,
    P = w.para(holder, name)                         # single-spaced, bold, flush right), the names kept on one page
    ppr = P._p.get_or_add_pPr()
    for tag in ("w:spacing", "w:ind"):
        for el in ppr.findall(qn(tag)):
            ppr.remove(el)
    P.style = D.d.styles["Normal"]
    P.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    P.paragraph_format.keep_with_next = k < len(signature) - 1
    for r in P.runs:
        r.bold = True
holder._p.getparent().remove(holder._p)
D.d.save(sys.argv[1])
left = sum(len(re.findall(r"\[[^\]]+\]", t)) for t in paras + signature)
print(f"acknowledgment: {len(paras)} paragraphs, {sum(len(t.split()) for t in paras)} words, "
      f"signed by {len(signature)}" + (f"; {left} bracketed parts still to fill in (eval/manuscript/acknowledgment.txt)"
                                       if left else ""))
