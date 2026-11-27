"""Chapter III, Attachment Conversion: the conversion pipeline as one figure, with a paragraph that walks through it.

    python eval/manuscript/ch3_conversion_figure.py "data/MOCHI-MANUSCRIPT (1).docx"

The figure is drawn by data/figures/figure_conversion_pipeline.py. Its number in the text is set by
fix_figure_refs.py, which runs later in rebuild_all.sh.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx.text.paragraph import Paragraph  # noqa: E402

from docx_tools import Doc, Writer  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
D = Doc(sys.argv[1])
head = D.heading("Attachment Conversion")
paras = []
el = head._p.getnext()
while el is not None and not (el.tag.endswith("}p") and Paragraph(el, head._parent).style.name.startswith("Heading")):
    if el.tag.endswith("}p") and Paragraph(el, head._parent).text.strip():
        paras.append(Paragraph(el, head._parent))
    el = el.getnext()
assert len(paras) == 2 and paras[0].text.startswith("When attachment reading is enabled"), [p.text[:40] for p in paras]

CAP = next(p for p in D.d.paragraphs if p.style.name == "Caption" and p.text.endswith("MOCHI System Architecture"))
FIGPAR = Paragraph(CAP._p.getprevious(), CAP._parent)

w = Writer(D, after=paras[-1]._p)
w.para(paras[0], "Figure 0 shows the conversion pipeline as a whole. Each attachment is identified by its kind and "
                 "converted to text by the reader for its medium. The text a person reading the file would see or "
                 "hear is kept apart from hidden text and metadata, and both pass through normalization and the two "
                 "detection stages exactly as typed text does. After the decision, a model that reads only text "
                 "receives the visible text in place of the file, marked as outside data, and a model that reads "
                 "images receives the re-encoded image. Hidden text and metadata are inspected but never forwarded, "
                 "and an attachment that MOCHI cannot read is replaced by a notice rather than passed on unchecked.")
w.figure(FIGPAR, REPO / "data" / "figures" / "Figure - Attachment Conversion Pipeline.png", 6.0)
w.caption(CAP, "Attachment Conversion Pipeline")
D.d.save(sys.argv[1])
print("Attachment Conversion: pipeline figure and its paragraph added; saved")
