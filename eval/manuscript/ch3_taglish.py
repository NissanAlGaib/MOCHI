"""Chapter III, Text Normalization: translation of Tagalog was considered and not adopted (adviser's comments on
code-switching, a Tagalog-English content filter, translating Tagalog entries and a Tagalog dictionary).

    python eval/manuscript/ch3_taglish.py "data/MOCHI-MANUSCRIPT (1).docx"

MOCHI as evaluated reads Tagalog and Taglish directly: the Stage II classifier was fine-tuned on Taglish prompts and
Stage I has Tagalog variants of its patterns. An optional translation filter exists in the code
(mochi/preprocess/code_switch.py, off by default) but was not used in the evaluation, so the manuscript states only
that translation was not adopted, and why.
"""

import sys

import docx
from docx.oxml.ns import qn

START = "Each transformation raises a flag"
OLD = "rather than treated as foreign."
NEW = ("rather than treated as foreign. Translating Tagalog into English before detection, and filtering out words of "
       "other languages, were considered and not adopted. The Stage II classifier was fine-tuned on Taglish prompts and "
       "reads Tagalog and Taglish directly, and Stage I includes Tagalog variants of its patterns, so a translation step "
       "would have added processing to every request without being needed. Detection of Tagalog and Taglish attacks is "
       "reported in Chapter IV.")

d = docx.Document(sys.argv[1])
ps = [p for p in d.paragraphs if p.text.startswith(START)]
assert len(ps) == 1, len(ps)
P = ps[0]
assert P.text.count(OLD) == 1 and P.text.endswith(OLD), "the paragraph is not worded as expected"
ts = [t for t in P._p.iter(qn("w:t")) if t.text]
last = ts[-1]
assert last.text.endswith(OLD), "the sentence end spans several runs; edit it run by run instead"
last.text = last.text[: -len(OLD)] + NEW
last.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
d.save(sys.argv[1])
print("Text Normalization: translation of Tagalog stated as not adopted; saved")
