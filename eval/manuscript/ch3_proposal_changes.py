"""Chapter III, Changes from the Approved Proposal: the reason attachments were added, stated in full.

    python eval/manuscript/ch3_proposal_changes.py "data/MOCHI-MANUSCRIPT (1).docx"

The fourth change used to give no reason for adding attachments. It now says why a text-only scope was not enough
(an injection moved into an attachment would pass a filter that reads only typed text), what the literature showed
about injections in images, audio and documents, with live citations, and what converting attachments to text adds.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx.oxml.ns import qn  # noqa: E402

from docx_tools import Doc, Writer  # noqa: E402

OLD = ("Fourth, the scope grew beyond typed text to attachments (images, audio, video, PDF documents and web pages) "
       "and to Tagalog and Taglish inputs, and the attack simulations were repeated on three target models.")
NEW = ("Fourth, the scope grew beyond typed text to attachments (images, audio, video, PDF documents and web pages) "
       "and to Tagalog and Taglish inputs, and the attack simulations were repeated on three target models. "
       "Attachments were added because a scope limited to typed text would have left a simple way around MOCHI. "
       "Indirect prompt injection reaches a model through the content an application reads, not only through what "
       "the user types {c:Not What You}, and that content is no longer only text: instructions have been hidden in "
       "images and audio clips {c:Abusing Images and Sounds}, in medical images read by vision-language models "
       "{c:Prompt injection attacks on vision}, in text rendered as pictures {c:FigStep} and in white or tiny text "
       "inside submitted papers {c:Hidden Prompts in Manuscripts}. LLM applications now routinely accept uploaded "
       "documents, screenshots and voice notes, so a filter that reads only the typed message could be bypassed by "
       "moving the same instruction into an attachment. Each attachment is therefore converted to text, and the text "
       "can be forwarded in place of the file, for three reasons. First, MOCHI has to read every attachment to "
       "inspect it, so forwarding the text it read costs no further processing. Second, the model then receives "
       "exactly the text MOCHI inspected; when the original file is forwarded, the model may read something the "
       "inspection did not, such as an image built to show different text once it is resized. Third, it serves the "
       "aim of a lightweight middleware: the small, locally hosted models the study targets accept only text, and "
       "conversion lets them serve applications that receive images, audio, video and documents without being "
       "replaced by a larger multimodal model. The pipeline is described under Attachment Conversion, and its "
       "fidelity and speed are reported in Chapter IV.")

D = Doc(sys.argv[1])
P = [p for p in D.d.paragraphs if p.text.startswith("The study followed the approved proposal")]
assert len(P) == 1, len(P)
P = P[0]
assert P._p.find(".//" + qn("w:fldChar")) is None, "the paragraph has fields; edit it run by run instead"
assert P.text.count(OLD) == 1, "the fourth change is not worded as expected"
before, after = P.text.split(OLD)
Writer(D, after=P._p).para(P, (before + NEW + after).replace("**", ""))
P._p.getparent().remove(P._p)
D.d.save(sys.argv[1])
print("Changes from the Approved Proposal: reason for attachments added; saved")
