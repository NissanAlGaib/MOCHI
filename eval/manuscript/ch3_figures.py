"""Figures in Chapters I to III: make every figure an in-line picture with its caption below, and update four
figures for v2.2.

    python eval/manuscript/ch3_figures.py "data/MOCHI-MANUSCRIPT (1).docx"

1. Several figures were floating pictures held in place by empty spacer paragraphs, some with their caption in a
   floating text box with no wrapping. When the text above them moved, a caption could land on other text (the
   Figure 8 caption covered the heading "Attack Logging and Telemetry"). Each caption is taken out of its text box,
   each floating picture becomes an in-line picture in its own centered paragraph, the spacer paragraphs between
   the picture and its caption are removed, and the caption is placed directly below the picture. Captions keep
   their SEQ fields, so the numbering still updates with F9.
2. The pictures of the System Architecture, Stage II Detection Process, Trust-Based Decision Logic and Deployment
   Configuration figures are replaced with their v2.2 versions (data/figures/*.png, drawn by the scripts beside
   them); each keeps its width and takes the new picture's proportions.
"""

import copy
import io
import sys
from pathlib import Path

import docx
from docx.oxml.ns import qn
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
d = docx.Document(sys.argv[1])
body = d.element.body


def text(el):
    return "".join(t.text or "" for t in el.iter(W + "t"))


def is_spacer(el):
    """An empty paragraph: no text, picture, field, section or page break."""
    if el is None or el.tag != W + "p" or text(el).strip():
        return False
    if list(el.iter(A + "blip")) or list(el.iter(W + "drawing")) or list(el.iter(W + "pict")):
        return False
    if el.find(".//" + W + "sectPr") is not None or el.find(".//" + W + "fldChar") is not None:
        return False
    return not any(b.get(W + "type") == "page" for b in el.iter(W + "br"))


def run_of(el):
    while el.tag != W + "r":
        el = el.getparent()
    return el


def para_of(el):
    while el.tag != W + "p":
        el = el.getparent()
    return el


# ---------------------------------------------------------------- 1a. captions out of floating text boxes
moved = 0
for anc in list(body.iter(WP + "anchor")):
    inner = list(anc.iter(W + "p"))
    if len(inner) == 1 and text(inner[0]).startswith("Figure"):
        cap = inner[0]
        r = run_of(anc)
        host = para_of(r)
        r.getparent().remove(r)
        host.addnext(cap)
        moved += 1
print(f"captions taken out of text boxes: {moved}")

# a centered in-line picture paragraph to copy (the System Architecture figure's)
arch_cap = next(p for p in d.paragraphs if p.style.name == "Caption" and p.text.endswith("MOCHI System Architecture"))
IMG_PAR = arch_cap._p.getprevious()
assert list(IMG_PAR.iter(WP + "inline")), "the architecture figure should already be in-line"


def to_inline(anchor):
    inline = anchor.makeelement(WP + "inline", {"distT": "0", "distB": "0", "distL": "0", "distR": "0"})
    for tag in ("extent", "effectExtent", "docPr", "cNvGraphicFramePr"):
        el = anchor.find(WP + tag)
        if el is not None:
            inline.append(copy.deepcopy(el))
    inline.append(copy.deepcopy(anchor.find(A + "graphic")))
    return inline


# ---------------------------------------------------------------- 1b. floating pictures -> in-line, caption below
converted = 0
for cap_p in [p for p in d.paragraphs if p.style.name == "Caption" and p.text.startswith("Figure")]:
    cap = cap_p._p
    el, host = cap.getprevious(), None
    for _ in range(10):
        if el is None:
            break
        if list(el.iter(A + "blip")):
            host = el
            break
        el = el.getprevious()
    if host is None:
        continue
    anchors = [a for a in host.iter(WP + "anchor") if list(a.iter(A + "blip"))]
    if not anchors:
        continue
    anchor = anchors[0]
    r = run_of(anchor)
    new_run = copy.deepcopy(r)
    for child in list(new_run):
        if child.tag != W + "rPr":
            new_run.remove(child)
    drawing = new_run.makeelement(W + "drawing", {})
    drawing.append(to_inline(anchor))
    new_run.append(drawing)
    r.getparent().remove(r)
    pic = copy.deepcopy(IMG_PAR)
    for child in list(pic):
        if child.tag != W + "pPr":
            pic.remove(child)
    pic.append(new_run)
    # remove the spacers between the picture's old paragraph and the caption
    nxt = host.getnext()
    while nxt is not None and nxt is not cap and is_spacer(nxt):
        after = nxt.getnext()
        body.remove(nxt)
        nxt = after
    host.addnext(pic)
    pic.addnext(cap)
    if is_spacer(host):
        body.remove(host)
    converted += 1
print(f"floating pictures made in-line: {converted}")


# ---------------------------------------------------------------- 2. replace pictures with their v2.2 versions
def picture_before(caption_end):
    caps = [p for p in d.paragraphs if p.style.name == "Caption" and p.text.startswith("Figure")
            and p.text.endswith(caption_end)]
    assert len(caps) == 1, (caption_end, len(caps))
    el = caps[0]._p.getprevious()
    assert list(el.iter(A + "blip")), caption_end
    return el


for caption_end, png in [("MOCHI System Architecture", "Figure 3 - System Architecture.png"),
                         ("Stage II Detection Process", "Figure 5 - Stage II Detection Process.png"),
                         ("Trust-Based Decision Logic", "Figure 6 - Trust-Based Decision Logic.png"),
                         ("Deployment Configuration", "Figure 7 - Deployment Configuration.png")]:
    par = picture_before(caption_end)
    blips = list(par.iter(A + "blip"))
    assert len(blips) == 1, (caption_end, len(blips))
    data = (REPO / "data" / "figures" / png).read_bytes()
    d.part.related_parts[blips[0].get(qn("r:embed"))]._blob = data
    w, h = Image.open(io.BytesIO(data)).size
    inline = blips[0]
    while inline.tag != WP + "inline":
        inline = inline.getparent()
    ext = inline.find(WP + "extent")
    cx = int(ext.get("cx"))
    cy = int(cx * h / w)
    ext.set("cy", str(cy))
    for e in inline.iter(A + "ext"):
        if e.get("cx") is not None:
            e.set("cx", str(cx))
            e.set("cy", str(cy))
    print(f"replaced the picture of {caption_end}: {cx / 914400:.2f} x {cy / 914400:.2f} in")

# ---------------------------------------------------------------- 3. Figure 1: show the whole framework
# The picture had been cropped to its lower part and set wider than the text block. The crop is removed and the
# whole picture is scaled to fit the page (at most 6 in wide and 7.6 in tall).
par = picture_before("Conceptual Framework of MOCHI")
blip = next(par.iter(A + "blip"))
for src in list(par.iter(A + "srcRect")):
    for k in list(src.attrib):
        del src.attrib[k]
w, h = Image.open(io.BytesIO(d.part.related_parts[blip.get(qn("r:embed"))].blob)).size
scale = min(6.0 / (w / 96), 7.6 / (h / 96))   # leaves room for the caption on the same page
cx, cy = int(w / 96 * scale * 914400), int(h / 96 * scale * 914400)
inline = blip
while inline.tag != WP + "inline":
    inline = inline.getparent()
inline.find(WP + "extent").set("cx", str(cx))
inline.find(WP + "extent").set("cy", str(cy))
for e in inline.iter(A + "ext"):
    if e.get("cx") is not None:
        e.set("cx", str(cx))
        e.set("cy", str(cy))
print(f"Figure 1 uncropped: {cx / 914400:.2f} x {cy / 914400:.2f} in")

d.save(sys.argv[1])
print("saved")
