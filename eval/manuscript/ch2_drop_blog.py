"""Chapter II, Prevalence and Effectiveness: drop the Google Security Blog post (Brunner et al., "AI threats in the
wild"), since only published research may be cited (checklist VII.4, the researchers, 28 November 2026).

    python eval/manuscript/ch2_drop_blog.py "data/MOCHI-MANUSCRIPT (1).docx"

The post was cited five times. The two figures only it reported (Google's repeated Common Crawl scans, the 32% rise in
the malicious share) are removed; Khodayari et al. [36] still carry the prevalence of web injections. Its claim that
link exfiltration is rare on the web is replaced by what a published paper shows: Greshake et al. (AISec 2023)
demonstrated data exfiltration through indirect injection in real LLM-integrated applications. Zotero > Refresh then
renumbers the citations and drops the post from the reference list (it is no longer cited anywhere).
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx.oxml.ns import qn  # noqa: E402

from docx_tools import Doc  # noqa: E402

BLOG = re.compile(r'"title":\s*"AI threats in the wild')   # spaced or compact JSON
D = Doc(sys.argv[1])
D.cite("Not What You")                 # builds the citation-field cache before any field is moved
n_new = 0


def text(p):
    return "".join(t.text or "" for t in p.iter(qn("w:t")))


def fields(p):
    """Zotero citation fields of paragraph p, each as its list of runs (begin ... end)."""
    runs, out, i = list(p.iter(qn("w:r"))), [], 0
    while i < len(runs):
        fc = runs[i].find(qn("w:fldChar"))
        if fc is not None and fc.get(qn("w:fldCharType")) == "begin":
            g = [runs[i]]
            while True:
                i += 1
                g.append(runs[i])
                f2 = runs[i].find(qn("w:fldChar"))
                if f2 is not None and f2.get(qn("w:fldCharType")) == "end":
                    break
            out.append(g)
        i += 1
    return out


def instr(g):
    return "".join(x.text or "" for r in g for x in r.iter(qn("w:instrText")))


def replace(p, old, new):
    """Replace `old` in paragraph p, across runs (the new text goes into the run where `old` starts)."""
    ts = list(p.iter(qn("w:t")))
    full = "".join(t.text or "" for t in ts)
    assert full.count(old) == 1, (old, full[:80])
    start = full.index(old)
    end, pos, first = start + len(old), 0, True
    for t in ts:
        s_, e_ = pos, pos + len(t.text or "")
        pos = e_
        if e_ <= start or s_ >= end:
            continue
        a_, b_ = max(start, s_) - s_, min(end, e_) - s_
        t.text = t.text[:a_] + (new if first else "") + t.text[b_:]
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        first = False


def greshake_field():
    global n_new
    n_new += 1
    runs = D.cite("Not What You")                       # a fresh copy of the field each time
    for x in (x for r in runs for x in r.iter(qn("w:instrText"))):
        if x.text and re.search(r'"citationID":\s*"', x.text):          # a fresh citation ID for each copy
            x.text = re.sub(r'"citationID":\s*"[^"]*"', f'"citationID": "mochigreshake{n_new}"', x.text)
    return runs


def drop_blog(p, swap=False):
    """Remove the blog's citation field from p, or put a Greshake et al. citation in its place."""
    g = [g for g in fields(p) if BLOG.search(instr(g))]
    assert len(g) == 1, len(g)
    g = g[0]
    if swap:
        prev = g[-1]
        for r in greshake_field():
            prev.addnext(r)
            prev = r
    for r in g:
        r.getparent().remove(r)


pars = [p for p in D.body.iter(qn("w:p")) if BLOG.search("".join(x.text or "" for x in p.iter(qn("w:instrText"))))]
assert len(pars) == 5, len(pars)
by = {}
for p in pars:
    t = text(p)
    key = next(k for k in ("Google's repeated scans", "and growing:", "Data exfiltration through links is rare",
                           "Medium and rising", "Rare on the web") if k in t)
    by[key] = p

# 1. Prevalence, sources: the Common Crawl scans go
p = by["Google's repeated scans"]
drop_blog(p)
replace(p, ", and Google's repeated scans of Common Crawl measured how the malicious share changes over time .", ".")
# 2. indirect injection: the 32% rise goes, and with it "and growing"
p = by["and growing:"]
drop_blog(p)
replace(p, "present at scale and growing:", "present at scale:")
replace(p, ", and the malicious share rose by 32% between November 2025 and February 2026 .", ".")
# 3. link exfiltration: demonstrated (Greshake et al.) instead of "rare on the web"
p = by["Data exfiltration through links is rare"]
drop_blog(p, swap=True)
replace(p, "Data exfiltration through links is rare on the web and unsophisticated where it appears ",
        "Data exfiltration through links and images has been demonstrated against real LLM-integrated applications ")
replace(p, ", but its impact when it succeeds is high.", ", and its impact when it succeeds is high.")
# 4. Table, indirect injection: prevalence without the rise
p = by["Medium and rising"]
drop_blog(p)
replace(p, "Medium and rising: 15.3K web instances ", "Medium: 15.3K web instances ")
replace(p, "; +32% malicious ", "")
# 5. Table, data exfiltration: demonstrated, not counted
p = by["Rare on the web"]
drop_blog(p, swap=True)
replace(p, "Rare on the web ", "Demonstrated in research, not counted ")

left = sum(bool(BLOG.search("".join(x.text or "" for x in p.iter(qn("w:instrText"))))) for p in D.body.iter(qn("w:p")))
assert left == 0, left
D.d.save(sys.argv[1])
print(f"Chapter II: the Google Security Blog post is no longer cited (5 citations removed, {n_new} replaced by "
      "Greshake et al.); Zotero > Refresh renumbers the references; saved")
