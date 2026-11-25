"""Live Zotero citations for the Mosscap dataset and WAInjectBench, and a numbered citation in the Figure 11 caption.

    python eval/manuscript/ch_citations.py "data/MOCHI-MANUSCRIPT (1).docx"

Both sources were added to the group library (collection "Prompt Injection Attacks") on 2026-11-26:
Mosscap = Lakera AI's Hugging Face dataset (item LYZJGHRU), WAInjectBench = Liu et al., arXiv 2510.01354 (item
FAK5V3XK); data/references/mosscap_wainjectbench.bib holds the same records. Each new field is a copy of an existing
Zotero citation field with its item replaced; its number shows as [?] until Zotero > Refresh renumbers every
citation and adds both entries to the reference list.
"""

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx.oxml.ns import qn  # noqa: E402

from docx_tools import Doc  # noqa: E402

GROUP = "http://zotero.org/groups/6438243/items/"
ITEMS = {
    "mosscap": {"key": "LYZJGHRU", "data": {
        "type": "dataset", "title": "Mosscap Prompt Injection Dataset", "publisher": "Hugging Face",
        "URL": "https://huggingface.co/datasets/Lakera/mosscap_prompt_injection",
        "author": [{"literal": "Lakera AI"}], "issued": {"date-parts": [["2023", 12]]},
        "accessed": {"date-parts": [["2026", 11, 26]]}}},
    "wainject": {"key": "FAK5V3XK", "data": {
        "type": "article", "title": "WAInjectBench: Benchmarking Prompt Injection Detections for Web Agents",
        "publisher": "arXiv", "number": "arXiv:2510.01354", "DOI": "10.48550/arXiv.2510.01354",
        "URL": "https://arxiv.org/abs/2510.01354",
        "author": [{"family": "Liu", "given": "Yinuo"}, {"family": "Wang", "given": "Xilong"},
                   {"family": "Xu", "given": "Ruohan"}, {"family": "Jia", "given": "Yuqi"},
                   {"family": "Gong", "given": "Neil Zhenqiang"}],
        "issued": {"date-parts": [["2025", 10, 1]]}}},
}

D = Doc(sys.argv[1])
TEMPLATE = D.cite("Tensor Trust")
n_field = 0


def field(which):
    global n_field
    n_field += 1
    item = ITEMS[which]
    uri = GROUP + item["key"]
    data = dict(item["data"], id=uri)
    code = {"citationID": f"mochi{which}{n_field}",
            "properties": {"unsorted": False, "formattedCitation": "[?]", "plainCitation": "[?]", "noteIndex": 0},
            "citationItems": [{"id": uri, "uris": [uri], "itemData": data}],
            "schema": "https://github.com/citation-style-language/schema/raw/master/csl-citation.json"}
    runs = [copy.deepcopy(r) for r in TEMPLATE]
    instr = [x for r in runs for x in r.iter(qn("w:instrText"))]
    instr[0].text = " ADDIN ZOTERO_ITEM CSL_CITATION " + json.dumps(code, ensure_ascii=False) + " "
    for x in instr[1:]:
        x.text = ""
    res = [x for r in runs for x in r.iter(qn("w:t"))]
    res[0].text = "[?]"
    for x in res[1:]:
        x.text = ""
    return runs


def cite_after(par_start, anchor, which, nth=1):
    """Insert ' [cite]' right after the nth `anchor` in the body paragraph that starts with `par_start`."""
    pars = [p for p in D.body.iter(qn("w:p"))
            if "".join(t.text or "" for t in p.iter(qn("w:t"))).startswith(par_start)]
    assert len(pars) == 1, (par_start, len(pars))
    seen = 0
    for t in pars[0].iter(qn("w:t")):
        k = (t.text or "").find(anchor)
        while k >= 0:
            seen += 1
            if seen == nth:
                r = t.getparent()
                before, after = t.text[:k + len(anchor)], t.text[k + len(anchor):]
                t.text = before + " "
                t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                tail = copy.deepcopy(r)
                for x in tail.iter(qn("w:t")):
                    x.text = after
                    x.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                prev = r
                for fr in field(which):
                    prev.addnext(fr)
                    prev = fr
                if after:
                    prev.addnext(tail)
                return
            k = t.text.find(anchor, k + 1)
    raise AssertionError((par_start, anchor, "anchor not inside one text run"))


# Chapter III, Data Collection: first mention of each
cite_after("For the revised versions of MOCHI, new test sets", "Lakera's Mosscap game", "mosscap")
cite_after("For the revised versions of MOCHI, new test sets", "WAInjectBench", "wainject")
# Chapter III, External Validity
cite_after("Second, ecological validity was addressed", "players of the Mosscap game", "mosscap")
cite_after("Second, ecological validity was addressed", "collected in WAInjectBench", "wainject")
# Chapter IV: first mention in the chapter
cite_after("The held-out split measures how well MOCHI learned", "Lakera's Mosscap game", "mosscap")
cite_after("Two sets test MOCHI on content it was not built around", "WAInjectBench", "wainject")

# Figure 11 caption: "(following MELON, 2025)" -> "(following MELON [n])", MELON as a live citation
cap = next(p for p in D.d.paragraphs if p.style.name == "Caption" and p.text.endswith("(following MELON, 2025)"))
t = next(t for t in cap._p.iter(qn("w:t")) if "(following MELON, 2025)" in (t.text or ""))
r = t.getparent()
t.text = t.text.replace("(following MELON, 2025)", "(following MELON ")
t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
close = copy.deepcopy(r)
for x in close.iter(qn("w:t")):
    x.text = ")"
prev = r
for fr in D.cite("MELON"):
    prev.addnext(fr)
    prev = fr
prev.addnext(close)

D.d.save(sys.argv[1])
print(f"added {n_field} citations (Mosscap, WAInjectBench) and the MELON citation in the Figure 11 caption; saved")
