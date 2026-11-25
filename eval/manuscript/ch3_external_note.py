"""Chapter III, Data Collection: state that audio and video were tested on generated attacks only.

    python eval/manuscript/ch3_external_note.py "data/MOCHI-MANUSCRIPT (1).docx"
"""

import sys

import docx
from docx.oxml.ns import qn

PATH = sys.argv[1]
d = docx.Document(PATH)
OLD = "as controls. The data is divided into the following operational areas"
NEW = ("as controls. No public collection of prompt injections delivered as audio or video was found, so those "
       "channels were tested with the generated attacks only. The data is divided into the following operational areas")
hits = [t for t in d.element.body.iter(qn("w:t")) if OLD in (t.text or "")]
assert len(hits) == 1, len(hits)
hits[0].text = hits[0].text.replace(OLD, NEW)
d.save(PATH)
print("saved")
