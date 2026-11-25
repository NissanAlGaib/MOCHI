"""Chapter I, Significance of the Study: the benefit of attachment conversion for text-only models.

    python eval/manuscript/ch1_significance_conversion.py "data/MOCHI-MANUSCRIPT (1).docx"
"""

import sys

import docx

d = docx.Document(sys.argv[1])
p = [p for p in d.paragraphs if p.text.startswith("Software Developers and Engineers")]
assert len(p) == 1
r = p[0].runs[-1]
OLD = "security integration for LLM applications that protects against prompt injection."
assert r.text.endswith(OLD), r.text
r.text += (" Applications built on smaller or locally hosted models that accept only text can also receive images, "
           "audio, video, PDF documents and web pages through MOCHI, which converts them to text and inspects them "
           "before the model reads them.")
d.save(sys.argv[1])
print("saved")
