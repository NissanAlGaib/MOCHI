"""Chapter III, Phase 5: the expert validation (three validators, November 2026) and the user testing (17 to 27
November 2026, five testers) were carried out, so their sentences move to the past tense (Guide A) and the actual
samples are stated. The Multi-Turn Session Risk section also states that session risk is kept by the proxy only.
The Research Ethics Committee's clearance was obtained (Appendix F), so the Ethical Considerations sentences move to
the past tense too, and the user testing form is pointed to in Appendix C.

    python eval/manuscript/ch3_phase5.py "data/MOCHI-MANUSCRIPT (1).docx"
"""

import json
import sys
from pathlib import Path

import docx
from docx.oxml.ns import qn

REPO = Path(__file__).resolve().parents[2]
UT = json.loads((REPO / "reports" / "user_testing.json").read_text("utf-8"))
WORD = {3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight", 9: "Nine", 10: "Ten"}
d0, d1 = UT["dates"]
SAMPLE = (f"{WORD[UT['n']]} testers took part, from {int(d0[8:])} to {int(d1[8:])} November 2026. "
          if d0[:7] == d1[:7] else f"{WORD[UT['n']]} testers took part, from {d0} to {d1}. ")

EDITS = [  # (paragraph start, old, new)
    # ---- expert validation (three validators, November 2026)
    ("To assess the practical viability of MOCHI",
     "Phase 5 uses a quantitative descriptive design in two parts. While Phases 2 and 3 measure detection and "
     "mitigation, Phase 5 asks people. First, experts validate the evaluation tool",
     "Phase 5 used a quantitative descriptive design in two parts. While Phases 2 and 3 measured detection and "
     "mitigation, Phase 5 asked people. First, experts validated the evaluation tool"),
    ("To assess the practical viability of MOCHI", " for appropriateness, clarity and completeness before actual testing.",
     " for appropriateness, clarity and completeness."),
    ("The study will utilize purposive sampling",
     "The study will utilize purposive sampling to select a panel of expert evaluators who represent the technical "
     "domain of the system. The participants will consist of IT professionals, backend developers, cybersecurity "
     "practitioners, or academic experts.",
     "The study used purposive sampling to select a panel of expert validators who represent the technical domain "
     "of the system, drawn from IT professionals, backend developers, cybersecurity practitioners and academic "
     "experts."),
    ("Inclusion Criteria:", "Participants must have fundamental knowledge",
     "Participants were required to have fundamental knowledge"),
    ("Sample Size:", "A curated panel of 3 to 5 expert validators will be recruited to ensure rigorous and reliable "
     "feedback on the evaluation criteria.",
     "A panel of 3 to 5 expert validators was planned to ensure rigorous and reliable feedback on the evaluation "
     "criteria; three took part in November 2026: two from software development and software engineering, and one "
     "instructor."),
    ("Validators will utilize a 4-point Likert scale", "Validators will utilize", "Validators used"),
    ("To ensure standardized evaluation, each participant",
     "each participant will be provided with", "each participant was provided with"),
    ("To ensure standardized evaluation, each participant",
     "Evaluators will be tasked with reviewing", "Evaluators were tasked with reviewing"),
    ("The expert validation follows a systematic", "The expert validation follows", "The expert validation followed"),
    ("Pre-Test Briefing:", "Participants will receive a brief orientation", "Participants received a brief orientation"),
    ("Independent Review:", "Participants will independently evaluate", "Participants independently evaluated"),
    ("Post-Test Assessment:", "the evaluators will accomplish the Expert Validation rubric",
     "the evaluators accomplished the Expert Validation rubric"),
    ("The validation data collected from the 4-point scale", "will be tallied and averaged", "were tallied and averaged"),
    ("The validation data collected from the 4-point scale",
     "will be thematically organized to guide specific revisions", "was organized by theme to guide revisions"),
    ("The overall validity of the MOCHI evaluation tool", "will be interpreted based on", "was interpreted based on"),
    ("The overall validity of the MOCHI evaluation tool", "Instruments receiving a majority recommendation of",
     "An instrument receiving a majority recommendation of"),
    ("The overall validity of the MOCHI evaluation tool",
     " will be finalized for the actual testing phase, incorporating any suggested minor adjustments",
     " was to be finalized, incorporating any suggested minor adjustments,"),
    # ---- session risk is kept by the proxy only (pointed out by an expert validator)
    ("Stages I and II judge one request at a time",
     "a clean turn is never refused because of the conversation's history alone.",
     "a clean turn is never refused because of the conversation's history alone. Session risk is kept by the "
     "proxy, which identifies a conversation by its session identifier; the guard() wrapper inspects each call on "
     "its own and keeps no session risk."),
    # ---- ethics: the Research Ethics Committee's clearance was obtained (the researchers, 27 November 2026)
    ("The researchers shall seek approval from the Research Ethics Committee",
     "The researchers shall seek approval from the Research Ethics Committee of the institution before collecting data "
     "from human participants. The study designs and evaluates a software security solution; people take part only in "
     "Phase 5,",
     "The researchers obtained the approval of the Research Ethics Committee of the institution before collecting data "
     "from human participants; the clearance is in Appendix F. The study designed and evaluated a software security "
     "solution; people took part only in Phase 5,"),
    ("Phase 5 involves two groups of participants",
     "Phase 5 involves two groups of participants: expert validators of the evaluation tool and user testers of MOCHI. "
     "Informed consent is obtained from both before they take part. The expert validators are briefed on the research "
     "goals of MOCHI and the criteria they will review; the user testers read a consent statement in the first section "
     "of the online form, which must be accepted before the form continues.",
     "Phase 5 involved two groups of participants: expert validators of the evaluation tool and user testers of MOCHI. "
     "Informed consent was obtained from both before they took part. The expert validators were briefed on the "
     "research goals of MOCHI and the criteria they would review; the user testers read a consent statement in the "
     "first section of the online form, which had to be accepted before the form continued."),
    ("Participation is voluntary, and participants may stop",
     "Participation is voluntary, and participants may stop or withdraw",
     "Participation was voluntary, and participants could stop or withdraw"),
    ("The prompts used to build and test MOCHI", "the user-testing form records an email address",
     "the user-testing form recorded an email address"),
    # ---- user testing
    ("To assess the practical viability of MOCHI",
     "Second, users set up and use MOCHI themselves and rate it", "Second, users set up and used MOCHI themselves and rated it"),
    ("The user testing also uses purposive sampling",
     "The user testing also uses purposive sampling", "The user testing also used purposive sampling"),
    ("The user testing also used purposive sampling",
     "LLM application. The form records each tester's role, programming experience and whether they have built an "
     "LLM application before, so that the ratings can be read against",
     "LLM application. " + SAMPLE + "The form recorded each tester's role, programming experience and whether they "
     "had built an LLM application before, so that the ratings could be read against"),
    ("The user testing uses an online form", "The user testing uses an online form (Google Forms).",
     "The user testing used an online form (Google Forms), reproduced in Appendix C after the expert validation "
     "instrument."),
    ("The user testing used an online form",
     "Its first section is the consent statement, which must be accepted before the form continues.",
     "Its first section was the consent statement, which had to be accepted before the form continued."),
    ("The user testing used an online form", "The second records the tester", "The second recorded the tester"),
    ("The user testing used an online form", "whether they have built an LLM application before, which",
     "whether they had built an LLM application before, which"),
    ("The user testing used an online form", "The third has one statement", "The third had one statement"),
    ("Maintainability, the eighth", "and is not rated. The section ends with", "and was not rated. The section ended with"),
    ("In the user testing, each tester", "each tester sets up MOCHI", "each tester set up MOCHI"),
    ("In the user testing, each tester", "and then uses the chatbot, observing how MOCHI handles their requests.",
     "and then used the chatbot, observing how MOCHI handled their requests."),
    ("The user testing follows the same three steps", "The user testing follows", "The user testing followed"),
    ("The user testing followed", "the tester sets up and uses MOCHI", "the tester set up and used MOCHI"),
    ("The user testing followed", "No answers are recorded unless the tester gives consent",
     "No answers were recorded unless the tester gave consent"),
    ("The user-testing ratings are summarized", "The user-testing ratings are summarized",
     "The user-testing ratings were summarized"),
    ("The user-testing ratings were summarized", "The background questions are summarized",
     "The background questions were summarized"),
    ("The mean user-testing rating", "is interpreted on the following scale", "was interpreted on the following scale"),
    ("The mean user-testing rating", "is taken as rated favorably", "was taken as rated favorably"),
]

d = docx.Document(sys.argv[1])


def replace(p, old, new):
    """Replace `old` in paragraph p, also when it spans several runs: the new text goes into the run where `old`
    starts and the rest of `old` is cut from the runs after it, so the formatting of each run is kept."""
    ts = list(p._p.iter(qn("w:t")))
    full = "".join(t.text or "" for t in ts)
    start = full.index(old)
    end = start + len(old)
    pos = 0
    first = True
    for t in ts:
        s_, e_ = pos, pos + len(t.text or "")
        pos = e_
        if e_ <= start or s_ >= end:
            continue
        a_, b_ = max(start, s_) - s_, min(end, e_) - s_
        t.text = t.text[:a_] + (new if first else "") + t.text[b_:]
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        first = False


for start, old, new in EDITS:
    ps = [p for p in d.paragraphs if p.text.startswith(start)]
    assert len(ps) == 1, (start, len(ps))
    assert ps[0].text.count(old) == 1, (start, old)
    replace(ps[0], old, new)
d.save(sys.argv[1])
print(f"Phase 5 user testing in the past tense ({len(EDITS)} edits); saved")
