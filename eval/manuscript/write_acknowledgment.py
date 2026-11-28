"""Write the Acknowledgment page from eval/manuscript/acknowledgment.txt, in place of the template's placeholder.

    python eval/manuscript/write_acknowledgment.py "data/MOCHI-MANUSCRIPT (1).docx"

The text file is the one to edit (the rebuild starts from the template, so an edit made in Word would be lost).
Lines starting with # are notes; paragraphs are separated by blank lines; the last paragraph is the signature,
set flush right. Bracketed parts still to be filled in are counted and reported.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx.enum.text import WD_ALIGN_PARAGRAPH  # noqa: E402

from docx_tools import Doc, Writer  # noqa: E402

SRC = Path(__file__).resolve().parent / "acknowledgment.txt"
lines = [l.rstrip() for l in SRC.read_text(encoding="utf-8").splitlines() if not l.lstrip().startswith("#")]
paras = [" ".join(b.split()) for b in re.split(r"\n\s*\n", "\n".join(lines)) if b.strip()]
assert paras, "acknowledgment.txt is empty"

D = Doc(sys.argv[1])
ps = D.d.paragraphs
i = next(j for j, p in enumerate(ps) if p.text.strip() == "Acknowledgment" and p.style.name.startswith("Heading"))
holder = ps[i + 1]
assert holder.text.startswith("<This section recognizes"), holder.text[:40]
w = Writer(D, after=holder._p)
for k, text in enumerate(paras):
    P = w.para(holder, text)
    if k == len(paras) - 1 and len(paras) > 1:      # the signature line
        P.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        P.paragraph_format.first_line_indent = 0
holder._p.getparent().remove(holder._p)
D.d.save(sys.argv[1])
left = sum(len(re.findall(r"\[[^\]]+\]", t)) for t in paras)
print(f"acknowledgment: {len(paras)} paragraphs, {sum(len(t.split()) for t in paras)} words"
      + (f"; {left} bracketed parts still to fill in (eval/manuscript/acknowledgment.txt)" if left else ""))
