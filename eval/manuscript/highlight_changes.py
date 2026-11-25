"""Highlight, in one colour, every word of the manuscript that differs from an earlier copy.

    python eval/manuscript/highlight_changes.py BASELINE.docx CURRENT.docx [--color green]

Paragraphs whose text already appears in the baseline are left alone. A changed paragraph is matched to its
closest baseline paragraph and only the inserted or reworded words are highlighted; a paragraph with no close
match (new text) is highlighted whole. Table cells are compared the same way, so an unchanged value stays
plain. Caption numbers are ignored (they are fields). Deletions cannot be shown. Existing highlights in other
colours are kept, except on the words this script marks.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import re

import docx
from docx.oxml.ns import qn

CAPTION_NO = re.compile(r"^(Table|Figure)\s+\d+\s*[.:]\s*")


def norm(text: str) -> str:
    text = text.replace(" ", " ")
    text = CAPTION_NO.sub("", text.strip())
    return re.sub(r"\s+", " ", text)


def all_paragraphs(d):
    """Every w:p in the body, including those inside tables, in document order."""
    return list(d.element.body.iter(qn("w:p")))


def ptext(p) -> str:
    return "".join(t.text or "" for t in p.iter(qn("w:t")))


def in_field(run, field_runs) -> bool:
    return id(run) in field_runs


def field_run_ids(p):
    """Runs that belong to a field (citations, SEQ numbers): never split them."""
    ids, depth = set(), 0
    for r in p.iter(qn("w:r")):
        fc = r.find(qn("w:fldChar"))
        if fc is not None and fc.get(qn("w:fldCharType")) == "begin":
            depth += 1
        if depth:
            ids.add(id(r))
        if fc is not None and fc.get(qn("w:fldCharType")) == "end":
            depth -= 1
    return ids


def set_highlight(run, color):
    rpr = run.find(qn("w:rPr"))
    if rpr is None:
        rpr = run.makeelement(qn("w:rPr"), {})
        run.insert(0, rpr)
    hl = rpr.find(qn("w:highlight"))
    if hl is None:
        hl = rpr.makeelement(qn("w:highlight"), {})
        rpr.append(hl)
    hl.set(qn("w:val"), color)


def changed_spans(old: str, new: str):
    """Character spans of `new` that are inserted or replaced relative to `old` (word granularity)."""
    tok = list(re.finditer(r"\S+\s*", new))
    new_words = [m.group().strip() for m in tok]
    old_words = old.split()
    sm = difflib.SequenceMatcher(None, old_words, new_words, autojunk=False)
    spans = []
    for op, _, _, j1, j2 in sm.get_opcodes():
        if op in ("insert", "replace") and j1 < j2:
            spans.append((tok[j1].start(), tok[j2 - 1].start() + len(tok[j2 - 1].group().rstrip())))
    return spans


def highlight_spans(p, spans, color):
    fields = field_run_ids(p)
    pos = 0
    for r in list(p.iter(qn("w:r"))):
        ts = r.findall(qn("w:t"))
        if len(ts) != 1:                      # tabs, breaks, field codes: no text to split
            if ts:
                text = "".join(t.text or "" for t in ts)
                if any(a < pos + len(text) and b > pos for a, b in spans):
                    set_highlight(r, color)
                pos += len(text)
            continue
        text = ts[0].text or ""
        start, end = pos, pos + len(text)
        pos = end
        cuts = sorted({c for a, b in spans for c in (a, b) if start < c < end})
        overl = [(max(a, start), min(b, end)) for a, b in spans if a < end and b > start]
        if not overl:
            continue
        if in_field(r, fields) or not cuts:
            set_highlight(r, color)
            continue
        bounds = [start] + cuts + [end]
        prev = r
        pieces = []
        for a, b in zip(bounds, bounds[1:]):
            nr = copy.deepcopy(r)
            t = nr.find(qn("w:t"))
            t.text = text[a - start:b - start]
            t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            if any(a < y and b > x for x, y in overl):
                set_highlight(nr, color)
            pieces.append(nr)
        for nr in pieces:
            prev.addnext(nr)
            prev = nr
        r.getparent().remove(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("current")
    ap.add_argument("--color", default="green")
    args = ap.parse_args()
    base = docx.Document(args.baseline)
    cur = docx.Document(args.current)
    base_texts = [norm(ptext(p)) for p in all_paragraphs(base)]
    base_set = set(base_texts)
    long_base = [t for t in set(base_texts) if len(t) > 40]
    whole = partial = 0
    for p in all_paragraphs(cur):
        t = norm(ptext(p))
        if not t or t in base_set:
            continue
        match = difflib.get_close_matches(t, long_base, n=1, cutoff=0.6) if len(t) > 40 else []
        raw = ptext(p).replace(" ", " ")
        if match:
            # spans are computed on the raw text so they line up with the runs
            spans = changed_spans(match[0], raw)
            if spans:
                highlight_spans(p, spans, args.color)
                partial += 1
        else:
            highlight_spans(p, [(0, len(raw))], args.color)
            whole += 1
    cur.save(args.current)
    print(f"highlighted {whole} new paragraphs/cells whole and {partial} changed ones word by word")


if __name__ == "__main__":
    main()
