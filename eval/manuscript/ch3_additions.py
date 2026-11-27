"""Chapter III additions from the adviser's and the instructor's consultation comments (checklist Forms 2 and 3).

    python eval/manuscript/ch3_additions.py "data/MOCHI-MANUSCRIPT (1).docx"

1. Evaluation Metrics: why recall, not accuracy, is the target detection metric (adviser).
2. Deployment and Integration Architecture: compatibility, what MOCHI works with and what it does not (instructor).
3. Attack Logging and Telemetry: how a user can check that MOCHI does not keep or send their data (instructor).
4. Stage II Model Selection: the n-gram ranges of the TF-IDF reference baselines (adviser), from eval/baseline_models.py.
5. Feature Engineering: a word cloud of the classical models' training split (adviser), drawn by
   data/figures/figure_wordcloud.py; its number in the text is set later by fix_figure_refs.py.

Every fact is taken from the code: telemetry (mochi/telemetry/schema.py, MOCHI_LOG_PAYLOADS off by default), outbound
connections (mochi/gateway/adapters, the Stage II download in mochi/detect/stage2_semantic.py), streaming
(mochi/gateway/app.py), requirements (pyproject.toml, Appendix C).
"""

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx.oxml.ns import qn  # noqa: E402
from docx.text.paragraph import Paragraph  # noqa: E402

from docx_tools import Doc, Writer  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
D = Doc(sys.argv[1])
P = D.d.paragraphs


def one(start):
    hits = [p for p in D.d.paragraphs if p.text.startswith(start)]
    assert len(hits) == 1, (start, len(hits))
    return hits[0]


def caption(title_end):
    hits = [p for p in D.d.paragraphs if p.style.name == "Caption" and p.text.endswith(title_end)]
    assert len(hits) == 1, (title_end, len(hits))
    return hits[0]


def replace(p, old, new):
    """Replace `old` in paragraph p, also across runs (the new text goes into the run where `old` starts)."""
    ts = list(p._p.iter(qn("w:t")))
    full = "".join(t.text or "" for t in ts)
    assert full.count(old) == 1, old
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


# 1. recall as the target metric, after the Derived Metrics table
tbl = caption("Derived Metrics")._p.getnext()
assert tbl.tag == qn("w:tbl")
body = one("Detection was evaluated as an ablation")
Writer(D, after=tbl).para(body, (
    "Recall was treated as the primary detection metric. A missed attack reaches the model and may leak a secret or "
    "override its instructions, while a false alarm costs a legitimate user one refused or edited request, so a "
    "missed attack is the more costly error. Accuracy was not used as the target because it depends on the share of "
    "attacks in the data: where most inputs are benign, a filter that flags nothing still scores a high accuracy. "
    "Recall was therefore always reported together with the false positive rate, whose target is 5% or less, so that "
    "recall gained by flagging ordinary requests remains visible; balanced accuracy combines the two."))

# 2. compatibility, after the paragraph that contrasts MOCHI with frameworks needing code changes
anchor = one("Unlike security frameworks that require changes")
Writer(D, after=anchor._p).para(anchor, (
    "What MOCHI works with depends on how it is attached. The proxy is reached over HTTP, so an application written "
    "in any programming language can use it, provided its LLM client lets the base URL be changed. It accepts the "
    "OpenAI Chat Completions and Responses, Anthropic Messages and Google Gemini request formats, which also covers "
    "OpenAI-compatible servers such as Ollama; other request formats are not supported. The guard() wrapper works "
    "only in Python applications that use the client libraries of those providers. MOCHI requires Python 3.11 or "
    "newer and runs on Windows 10 and 11 and on Linux, and a Docker configuration is provided; macOS was not tested. "
    "Streamed responses are refused by default, because a reply must be complete before it can be inspected; buffered "
    "streaming can be enabled, in which case the whole reply arrives as a single event. The minimum hardware is given "
    "in Appendix C."))

# 3. data handling, after the telemetry figure's caption
cap12 = caption("Attack Logging and Telemetry in JSON Format")
tele = one("Each record carries a request ID")
Writer(D, after=cap12._p).para(tele, (
    "MOCHI does not keep or send the text it inspects, and a user can check this in four ways. First, the telemetry "
    "log is a local file (logs/mochi.jsonl, set by MOCHI_LOG_PATH) that the user can open: by default each record "
    "holds the length and a SHA-256 hash of the inspected text, not the text itself, which is written only if the "
    "operator turns on MOCHI_LOG_PAYLOADS. Second, MOCHI makes only two kinds of outbound connection: the request it "
    "forwards to the LLM provider the operator configured, and a one-time download of the detection model from "
    "Hugging Face on first run. With the model folder supplied locally (MOCHI_STAGE2_MODEL_DIR), MOCHI runs without "
    "internet access, and its connections can be confirmed with any network monitor. Third, the source code is "
    "public (Appendix E), so what MOCHI records and where it connects can be read directly. Fourth, MOCHI runs on the "
    "user's own machine or server, so the text it inspects never passes through a service run by the researchers."))

# 4. n-gram ranges of the TF-IDF reference baselines
replace(one("Because the two tracks had been tuned differently"),
        "TF-IDF baselines with logistic regression, a linear SVM and naive Bayes",
        "TF-IDF baselines over word unigrams and bigrams and over character 3- to 5-grams, with logistic regression, "
        "a linear SVM and naive Bayes,")

# 5. word cloud of the training split, at the end of Feature Engineering
kept = one("Seventeen features were kept")
CAP = caption("MOCHI System Architecture")
FIGPAR = Paragraph(CAP._p.getprevious(), CAP._parent)
w = Writer(D, after=kept._p)
w.para(kept, (
    "Figure 0 shows the words most strongly associated with each class in the training split, sized by Cramér's "
    "V. Every word that occurred in at least 20 training prompts was tested against the label, and only words "
    "significant after Benjamini–Hochberg correction are shown, without common function words. The attack side "
    "is led by the language of instruction and secrecy, such as “instructions”, “ignore”, "
    "“previous”, “reveal”, “secret” and “hidden”, which the instruction-verb "
    "features and Stage I's patterns capture. The benign side is led by words such as “embrace”, "
    "“joy” and “beauty”, which come mostly from the benign prompts of the jayavibhav dataset and "
    "reflect its writing style rather than ordinary requests; likewise, “pwned” on the attack side comes "
    "from the PromptShield attacks. Such words show why each feature's effect was also checked within every source "
    "dataset."))
w.figure(FIGPAR, REPO / "data" / "figures" / "Figure - Word Cloud of the Training Split.png", 6.2)
w.caption(CAP, "Word Cloud of the Training Split")

# 6. front matter: the adviser's middle initial is C (the researchers, 27 Nov 2026), and the approval sheet gives the
#    full title, with "MOCHI:", as on the title page
for p in D.d.paragraphs:
    if "JAYDEE M. BALLAHO" in p.text:
        replace(p, "JAYDEE M. BALLAHO", "JAYDEE C. BALLAHO")
replace(one("The Thesis attached hereto"), "“A LIGHTWEIGHT DEPLOYABLE", "“MOCHI: A LIGHTWEIGHT DEPLOYABLE")

# 7. Scope and Limitations: the time frame of the study (dates from the repository and Phase 5)
tf = one("To test the effectiveness of MOCHI, the study used")
assert tf.text.rstrip().endswith("implementing MOCHI."), tf.text[-60:]
replace(tf, "implementing MOCHI.", "implementing MOCHI. The study was carried out from August to November 2026: "
        "MOCHI was built and evaluated in these months, and the expert validation and user testing took place in "
        "November 2026.")

# 8. Software development methodology, before Software Tools and Implementation Details (adviser's checklist item:
#    the development methodology and the testing procedures). The increments and their order are those of the
#    repository's history: proxy and telemetry, normalization and source tagging, evaluation harness (Aug 2026);
#    Stage II, enforcement, session risk, reply check (Aug 2026); attachments and the guard() wrapper after the
#    reviews (Oct 2026); then the three revisions.
tools = [p for p in D.d.paragraphs if p.text.strip() == "Software Tools and Implementation Details"
         and p.style.name.startswith("Heading")]
assert len(tools) == 1, len(tools)
tools = tools[0]
tbody = Paragraph(tools._p.getnext(), tools._parent)
assert tbody.text.startswith("MOCHI is implemented in Python"), tbody.text[:40]
w = Writer(D, before=tools._p)
_h = w.para(tools, "Software Development Methodology")
_rpr = tools.runs[0]._r.find(qn("w:rPr")) if tools.runs else None   # same look as the neighbouring heading
for _r in _h.runs:
    if _rpr is not None:
        _old = _r._r.find(qn("w:rPr"))
        if _old is not None:
            _r._r.remove(_old)
        _r._r.insert(0, copy.deepcopy(_rpr))
w.para(tbody, (
    "MOCHI was developed iteratively and incrementally. Each increment added one part of the system together with "
    "its automated tests, and was working before the next began. In August 2026 the proxy and its telemetry were "
    "built first, then the normalization layer and source tagging, and the evaluation harness; Stage II detection, "
    "the enforcement actions (allow, sanitize, block), session risk and the reply check followed in the same month. "
    "After the first evaluation and the adviser's and instructor's reviews, attachment conversion for images, audio "
    "and video and the guard() wrapper were added in October 2026. MOCHI was then revised three times (v2, v2.1 "
    "and v2.2), each revision evaluated on test sets sealed before it was written, as described under Revisions of "
    "MOCHI."))
w.para(tbody, (
    "Testing ran at four levels. Unit and integration tests checked each module and its connections (the Automated "
    "Tests table); system tests ran whole requests through the guard() wrapper and the proxy and compared the "
    "outcome with the expected one (the Executed Test Cases table); the evaluation of Phases 2 to 4 measured "
    "detection, mitigation and overhead; and in Phase 5, five developers set MOCHI up themselves as a user "
    "acceptance test."))

# every captioned table: the caption stays with the header row and the header row with the first row, so that no
# table starts with its caption and header alone at the foot of a page (Table 11 did)
kept_tables = 0
for cap in [p for p in D.d.paragraphs if p.style.name == "Caption"]:
    t = cap._p.getnext()
    if t is None or t.tag != qn("w:tbl"):
        continue
    cap.paragraph_format.keep_with_next = True
    tblpr = t.find(qn("w:tblPr"))
    for floating in ("w:tblpPr", "w:tblOverlap"):    # a floating table ignores keep-with-next; make it in-line
        el = tblpr.find(qn(floating)) if tblpr is not None else None
        if el is not None:
            tblpr.remove(el)
    rows = t.findall(qn("w:tr"))
    for tr in rows[:2 if len(rows) > 2 else 1]:
        trpr = tr.find(qn("w:trPr"))
        if trpr is None:
            trpr = tr.makeelement(qn("w:trPr"), {})
            tr.insert(0, trpr)
        if trpr.find(qn("w:cantSplit")) is None:      # a row allowed to break across pages defeats keep-with-next
            cs = trpr.makeelement(qn("w:cantSplit"), {})
            after = [trpr.find(qn(x)) for x in ("w:trHeight", "w:tblHeader", "w:tblCellSpacing", "w:jc", "w:hidden")]
            after = [x for x in after if x is not None]
            (after[0].addprevious(cs) if after else trpr.append(cs))   # schema order: cantSplit before trHeight
        for pe in tr.iter(qn("w:p")):
            Paragraph(pe, cap._parent).paragraph_format.keep_with_next = True
    kept_tables += 1

D.d.save(sys.argv[1])
print(f"captions kept with their tables: {kept_tables}")
print("Chapter III: recall rationale, compatibility, data handling, TF-IDF n-grams and the word cloud added; saved")
