"""Put the researchers' own documents into the appendices the build leaves to them (Appendix F, Ethical Clearance).

    python eval/manuscript/researchers_docs.py "data/MOCHI-MANUSCRIPT (1).docx"

The rebuild starts from the 25 November template, so a picture pasted into the Word file by hand is lost on the next
rebuild. The pictures therefore live in data/appendix_docs/ and are placed here, in the layout the researchers used
on 28 November 2026: the first page in place of the "Insert an image here." placeholder, an empty line, then the
second page, at the widths they set. A missing file is reported and its place left as it is.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Emu  # noqa: E402
from docx.text.paragraph import Paragraph  # noqa: E402

from docx_tools import Doc  # noqa: E402

DOCS = Path(__file__).resolve().parents[2] / "data" / "appendix_docs"
# Appendix F, Ethical Clearance: (file, width in EMU as set by the researchers in Word)
CLEARANCE = [("appendix_f_ethical_clearance_1.jpeg", 5390707), ("appendix_f_ethical_clearance_2.jpeg", 5486400)]

D = Doc(sys.argv[1])


def ptext(p):
    return "".join(t.text or "" for t in p.iter(qn("w:t"))).strip()


heads = [p for p in D.body.findall(qn("w:p"))
         if ptext(p).startswith("Appendix F:") and p.find(qn("w:pPr") + "/" + qn("w:pStyle")) is None]
assert len(heads) == 1, len(heads)
placeholder = heads[0].getnext()
assert ptext(placeholder) == "Insert an image here.", ptext(placeholder)
second = placeholder.getnext().getnext()        # the template's two empty lines: keep one, the second page in the other
assert second.tag == qn("w:p") and not ptext(second), ptext(second)

placed = 0
for (name, width), p in zip(CLEARANCE, (placeholder, second)):
    path = DOCS / name
    if not path.exists():
        print(f"Appendix F: {path} not found; its place is left as it is")
        continue
    for r in p.findall(qn("w:r")):
        p.remove(r)
    Paragraph(p, D.d._body).add_run().add_picture(str(path), width=Emu(width))
    placed += 1
D.d.save(sys.argv[1])
print(f"Appendix F: {placed} of {len(CLEARANCE)} ethical clearance pages placed; saved")
