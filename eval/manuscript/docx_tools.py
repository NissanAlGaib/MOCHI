"""Helpers for the manuscript scripts: find paragraphs, and insert paragraphs, captions, tables and figures that copy
the manuscript's own formatting, with live Zotero citations copied from elsewhere in the document."""

from __future__ import annotations

import copy
import re

import docx
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from docx.text.paragraph import Paragraph

TOKEN = re.compile(r"\{c:([^}]+)\}|\*\*([^*]+)\*\*")
TOTAL = 8640   # text width in twips (6 in)


class Doc:
    def __init__(self, path):
        self.path = path
        self.d = docx.Document(path)
        self.body = self.d.element.body
        self._cites = None

    # ---------------------------------------------------------------- finding
    def paragraphs(self):
        return self.d.paragraphs

    def heading(self, text):
        hits = [p for p in self.d.paragraphs if p.text.strip() == text and p.style.name.startswith("Heading")]
        assert len(hits) == 1, (text, len(hits))
        return hits[0]

    def starts(self, text, style=None):
        hits = [p for p in self.d.paragraphs if p.text.startswith(text)
                and not p.style.name.lower().startswith("toc") and (style is None or p.style.name == style)]
        assert len(hits) == 1, (text, len(hits))
        return hits[0]

    def caption(self, title_end, kind="Table"):
        hits = [p for p in self.d.paragraphs if p.style.name == "Caption" and p.text.startswith(kind)
                and p.text.endswith(title_end)]
        assert len(hits) == 1, (title_end, len(hits))
        return hits[0]

    def table_after(self, caption_par):
        el = caption_par._p.getnext()
        while el is not None and el.tag != qn("w:tbl"):
            el = el.getnext()
        return el

    # ---------------------------------------------------------------- citations
    def cite(self, fragment):
        if self._cites is None:
            self._cites = {}
            for p in self.body.iter(qn("w:p")):
                runs = list(p.iter(qn("w:r")))
                i = 0
                while i < len(runs):
                    fc = runs[i].find(qn("w:fldChar"))
                    if fc is not None and fc.get(qn("w:fldCharType")) == "begin":
                        j, g, ok = i, [runs[i]], False
                        while j + 1 < len(runs):
                            j += 1
                            g.append(runs[j])
                            f2 = runs[j].find(qn("w:fldChar"))
                            if f2 is not None and f2.get(qn("w:fldCharType")) == "end":
                                ok = True
                                break
                        instr = "".join(x.text or "" for r in g for x in r.iter(qn("w:instrText")))
                        if ok and "ZOTERO_ITEM" in instr and instr.count('"itemData"') == 1:
                            m = re.search(r'"title":"([^"]{0,80})', instr)
                            if m and m.group(1) not in self._cites:
                                self._cites[m.group(1)] = [copy.deepcopy(r) for r in g]
                        i = j
                    i += 1
        hits = [k for k in self._cites if k.startswith(fragment)]
        assert len(hits) == 1, (fragment, hits)
        return [copy.deepcopy(r) for r in self._cites[hits[0]]]


class Writer:
    """Inserts elements one after another, starting after (or before) a given element."""

    def __init__(self, doc: Doc, after=None, before=None):
        self.doc = doc
        self.after = after
        self.before = before

    def _place(self, el):
        if self.before is not None:
            self.before.addprevious(el)
        else:
            self.after.addnext(el)
            self.after = el
        return el

    def para(self, template_par, text, size=None):
        e = copy.deepcopy(template_par._p)
        for r in e.findall(qn("w:r")) + e.findall(qn("w:hyperlink")) + e.findall(qn("w:fldSimple")):
            e.remove(r)
        for d_ in e.findall(qn("w:drawing")):
            e.remove(d_)
        self._place(e)
        P = Paragraph(e, template_par._parent)
        fill(self.doc, P, text, size)
        return P

    def caption(self, template_caption, title):
        e = self._place(copy.deepcopy(template_caption._p))
        ts = list(e.iter(qn("w:t")))
        ts[-1].text = ". " + title
        return e

    def figure(self, template_figure_par, image_path, width_in=5.8):
        e = copy.deepcopy(template_figure_par._p)
        for r in e.findall(qn("w:r")):
            e.remove(r)
        self._place(e)
        P = Paragraph(e, template_figure_par._parent)
        P.add_run().add_picture(str(image_path), width=Inches(width_in))
        return P

    def table(self, template_tbl, header, rows, weights, size=None):
        if size is None and len(header) >= 6:
            size = 10
        t = copy.deepcopy(template_tbl)
        trs = t.findall(qn("w:tr"))
        head_tpl, body_tpl = trs[0], trs[1]
        for tr in trs:
            t.remove(tr)
        widths = [int(TOTAL * w / sum(weights)) for w in weights]
        widths[-1] = TOTAL - sum(widths[:-1])
        tblPr = t.find(qn("w:tblPr"))
        for tag, attrs in (("w:tblW", {qn("w:w"): str(TOTAL), qn("w:type"): "dxa"}), ("w:tblLayout", {qn("w:type"): "fixed"})):
            el = tblPr.find(qn(tag))
            if el is None:
                el = tblPr.makeelement(qn(tag), {})
                tblPr.append(el)
            for k, v in attrs.items():
                el.set(k, v)
        grid = t.find(qn("w:tblGrid"))
        for g in grid.findall(qn("w:gridCol")):
            grid.remove(g)
        for w in widths:
            grid.append(grid.makeelement(qn("w:gridCol"), {qn("w:w"): str(w)}))

        def make_row(tpl, values):
            tr = copy.deepcopy(tpl)
            tcs = tr.findall(qn("w:tc"))
            first = tcs[0]
            for tc in tcs:
                tr.remove(tc)
            for v, w in zip(values, widths):
                tc = copy.deepcopy(first)
                tcpr = tc.find(qn("w:tcPr"))
                tcw = tcpr.find(qn("w:tcW")) if tcpr is not None else None
                if tcw is not None:
                    tcw.set(qn("w:w"), str(w))
                    tcw.set(qn("w:type"), "dxa")
                for vm in (tcpr.findall(qn("w:gridSpan")) if tcpr is not None else []):
                    tcpr.remove(vm)
                ps_ = tc.findall(qn("w:p"))
                for extra in ps_[1:]:
                    tc.remove(extra)
                pe = ps_[0]
                for r in pe.findall(qn("w:r")):
                    pe.remove(r)
                tr.append(tc)
                fill(self.doc, Paragraph(pe, None), str(v), size)
            t.append(tr)

        make_row(head_tpl, header)
        for r in rows:
            make_row(body_tpl, r)
        self._place(t)
        return t


def fill(doc: Doc, P: Paragraph, text: str, size=None):
    """Add `text` to paragraph P: **bold** spans and {c:Title fragment} live citations."""
    pos = 0

    def run(s, bold=False):
        r = P.add_run(s)
        r.bold = bold or None
        if size:
            r.font.size = Pt(size)

    for m in TOKEN.finditer(text):
        if m.start() > pos:
            run(text[pos:m.start()])
        if m.group(1):
            for r in doc.cite(m.group(1)):
                if size:
                    rpr = r.find(qn("w:rPr"))
                    if rpr is None:
                        rpr = r.makeelement(qn("w:rPr"), {})
                        r.insert(0, rpr)
                    for old in rpr.findall(qn("w:sz")):
                        rpr.remove(old)
                    rpr.append(rpr.makeelement(qn("w:sz"), {qn("w:val"): str(size * 2)}))
                P._p.append(r)
        else:
            run(m.group(2), bold=True)
        pos = m.end()
    if pos < len(text):
        run(text[pos:])
