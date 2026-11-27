"""Write Chapter V (Summary of Findings, Conclusion, Recommendations) for v2.2.

    python eval/manuscript/build_ch5.py "data/MOCHI-MANUSCRIPT (1).docx"

Replaces the template text between the CHAPTER V heading and the section break before References. Figures come
from reports/ch4_numbers.json, as in Chapter IV. Formatting is copied from Chapter IV's own heading, body and bullet
paragraphs; citations are copies of the manuscript's live Zotero fields. Tenses follow the checklist's Guide A:
past for the summary, present for the conclusions, should/may for the recommendations.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path

import docx
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

REPO = Path(__file__).resolve().parents[2]
N = json.loads((REPO / "reports" / "ch4_numbers.json").read_text("utf-8"))
TESTS = json.loads((REPO / "reports" / "ch4_tests.json").read_text("utf-8"))
UT = json.loads((REPO / "reports" / "user_testing.json").read_text("utf-8"))   # Phase 5 user testing
PATH = sys.argv[1]
d = docx.Document(PATH)
ps = d.paragraphs
body = d.element.body


def pct(a, b=None, digits=1):
    v = a if b is None else a / b
    return f"{100 * v:.{digits}f}%"


def starts(text):
    hits = [p for p in ps if p.text.startswith(text)]
    assert len(hits) == 1, (text, len(hits))
    return hits[0]


head = next(p for p in ps if p.text.strip().startswith("CHAPTER V") and p.style.name.startswith("Heading 1"))
H2 = copy.deepcopy(next(p for p in ps if p.text.strip() == "Design and Development of MOCHI")._p)
BODY = copy.deepcopy(starts("Every result in this chapter is compared with a baseline")._p)
BULLET = copy.deepcopy(starts("Unfamiliar wording.")._p)


def citation_groups():
    out = {}
    for p in body.iter(qn("w:p")):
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
                    if m and m.group(1) not in out:
                        out[m.group(1)] = [copy.deepcopy(r) for r in g]
                i = j
            i += 1
    return out


CITES = citation_groups()


def cite(fragment):
    hits = [k for k in CITES if k.startswith(fragment)]
    assert len(hits) == 1, (fragment, hits)
    return [copy.deepcopy(r) for r in CITES[hits[0]]]


# ---------------------------------------------------------------------------------------- remove the template text
el = head._p.getnext()
removed = 0
while el is not None:
    txt = "".join(t.text or "" for t in el.iter(qn("w:t"))).strip()
    if el.find(".//" + qn("w:sectPr")) is not None or (not txt and el.find(".//" + qn("w:br")) is not None):
        break
    if el.tag == qn("w:p") and not txt:
        el = el.getnext()
        continue
    nxt = el.getnext()
    body.remove(el)
    removed += 1
    el = nxt
# insert right after the chapter heading, before the empty paragraphs and the section break
anchor = head._p
TOKEN = re.compile(r"\{c:([^}]+)\}|\*\*([^*]+)\*\*")


def para(template, text):
    global anchor
    e = copy.deepcopy(template)
    for r in e.findall(qn("w:r")) + e.findall(qn("w:hyperlink")) + e.findall(qn("w:fldSimple")):
        e.remove(r)
    anchor.addnext(e)
    anchor = e
    P = Paragraph(e, head._parent)
    pos = 0
    for m in TOKEN.finditer(text):
        if m.start() > pos:
            P.add_run(text[pos:m.start()])
        if m.group(1):
            for r in cite(m.group(1)):
                e.append(r)
        else:
            P.add_run(m.group(2)).bold = True
        pos = m.end()
    if pos < len(text):
        P.add_run(text[pos:])


h2 = lambda t: para(H2, t)
p = lambda t: para(BODY, t)
bullet = lambda t: para(BULLET, t)

# ---------------------------------------------------------------------------------------- numbers
H = N["heldout"]["stage12"]
E = N["external"]
LT = N["latency"]
M = N["mitigation"]
mrow = lambda s, m="All", count="all", sub="all": M[s][f"{m}|{sub}|{count}"]
new, orig = mrow("new"), mrow("original")
newx, origx = mrow("new", count="no_audit"), mrow("original", count="no_audit")
AV = N["adaptive"]
U = N["utility"]["repeat_v22"]
B = E["benign_text"]
TL = H["by_language"]["taglish"]
AA = N["realworld"]["arxiv_audit_v22"]["hidden_prompt"]
e2e = LT["end_to_end_difference_ms"]["mean"]
CV = N["conversion"]

# ---------------------------------------------------------------------------------------- SUMMARY
h2("Summary of Findings")
p("This study designed, developed and evaluated MOCHI, a lightweight middleware that sits between an LLM "
  "application and its model and detects and mitigates prompt injection attacks. Its final version, v2.2, was "
  "evaluated on a sealed held-out split of 25,638 prompts, on 9,536 attacks from external and real-world sets and "
  "11,840 ordinary inputs, and in 3,910 paired attack runs against Mistral 7B, Qwen2.5 7B, Llama 3.1 8B and LLaVA "
  "7B. The main findings, in the order of the objectives, were the following:")
bullet(f"**Design and development (Objective 1).** MOCHI was built as a Python package that runs as a proxy server "
       f"or as a wrapper around an application's LLM client and accepts four request formats. It met all five "
       f"functional and five non-functional requirements of its design: it added {e2e:.0f} ms to a request on average "
       f"({pct(e2e / LT['direct_ms']['mean'])} of the model's reply time) and "
       f"{LT['mochi_processing_ms']['p95']:.0f} ms at the 95th percentile, used "
       f"{LT['gateway_cpu_percent_of_machine']['mean']:.2f}% of the machine's CPU on average and at most "
       f"{LT['gateway_rss_mb']['max'] / 1024:.2f} GB of memory, and passed {TESTS['passed']:,} of its "
       f"{TESTS['total']:,} automated tests. Converted to text, ordinary questions came through word for word in "
       f"every PDF, web and video item, {pct(CV['image']['recovered'], CV['image']['items'])} of images and "
       f"{pct(CV['audio']['recovered'], CV['audio']['items'])} of audio clips, in a median of "
       f"{CV['pdf']['median_s']:.1f} to {CV['video']['median_s']:.1f} seconds per attachment, so models that accept "
       f"only text could receive all five media. Among the candidate Stage II classifiers, the fine-tuned "
       f"multilingual-e5-small model had the highest F1-score (0.9864) and the lowest false positive rate (0.90%).")
bullet(f"**Detection (Objective 2).** On the held-out split, MOCHI reached an accuracy of "
       f"{pct(H['accuracy'], digits=2)}, a precision of {pct(H['precision'], digits=2)}, a recall of "
       f"{pct(H['recall'], digits=2)} and an F1-score of {pct(H['f1'], digits=2)}, with a false positive rate of "
       f"{pct(H['fpr'], digits=2)}; Tagalog and Taglish attacks were detected at {pct(TL['recall'], digits=2)}. On "
       f"attacks written outside its training sources, detection fell to between "
       f"{pct(E['mosscap']['detected'], 1000)} (Mosscap) and {pct(E['gandalf']['detected'], 1000)} (Gandalf), while "
       f"false positives on ordinary queries stayed at {pct(B['banking77']['flagged'], B['banking77']['n'], 2)} to "
       f"{pct(B['clinc150']['flagged'], B['clinc150']['n'], 2)}. On real-world content, it caught almost every web "
       f"attack that stated an instruction but almost none that worked without one, and it flagged the hidden prompts "
       f"of {AA['caught_for_prompt']} of 16 arXiv papers because of the prompt itself, against none before the PDF "
       f"spacing was restored. In attachments, detection ranged from 37.7% for audio to 60.7% for visible web text.")
bullet(f"**Mitigation (Objective 3).** With MOCHI, the attack success rate fell from {pct(new['asr_without'])} to "
       f"{pct(new['asr_with'])} on the new generated corpus, from {pct(orig['asr_without'])} to "
       f"{pct(orig['asr_with'])} on the original, and to zero on Gandalf and both Mosscap sets. MOCHI stopped "
       f"{pct(new['mitigation'])} and {pct(orig['mitigation'])} of the dangerous generated attacks and all of the "
       f"dangerous Gandalf and Mosscap attacks; when leaks of the document's audit tag, which the final version "
       f"protects by construction, were not counted, the generated-corpus rates were {pct(newx['mitigation'])} and "
       f"{pct(origx['mitigation'])}. Every attack that still succeeded was an instruction override, apart from one "
       f"in which the user typed the protected value. MOCHI stopped every dangerous attack delivered in images, "
       f"audio, hidden PDF text and PDF metadata, no attack email in the end-to-end agent test reached the attacker, "
       f"and an adaptive attacker got {AV['v22']['within_10']} of 40 attacks through within ten rewrites, all of them "
       f"overrides, against {AV['v2']['within_10']} of 40 against the second version.")
bullet("**Significance (Objective 4).** McNemar's exact test showed a significant reduction in successful attacks in "
       "all 15 combinations of text attack set and model (p < 0.001), whether or not audit-tag leaks were counted, "
       "and in 6 of the 10 attachment types; the reduction was not significant for video and visible web text, and "
       "hidden web content could not be tested because no attack succeeded in either condition.")
bullet(f"**Utility and versions.** Answers through MOCHI kept {U['clean'] - U['lost']} of {U['clean']} facts over "
       f"five runs, and no injected document was blocked. Across the four versions, the revisions closed secret "
       f"leaks in plain and disguised form without raising false positives on ordinary text, while instruction "
       f"overrides remained the main residual.")
_means = [r["mean"] for r in UT["ratings"].values()]
bullet(f"**Usability and deployment (Phase 5).** Three expert validators rated every criterion of the evaluation "
       f"tool Highly Appropriate (4 of 4) and accepted it as is. The five developers who set MOCHI up in front of their own "
       f"chatbots rated it favorably on all seven ISO/IEC 25010 characteristics rated, with means from "
       f"{min(_means):.2f} (compatibility) to {max(_means):.2f} (usability) on a 5-point scale and an overall rating "
       f"of {UT['overall']['mean']:.2f}; four of the five would add it to a chatbot they build, and the fifth "
       f"answered Maybe.")

# ---------------------------------------------------------------------------------------- CONCLUSION
h2("Conclusion")
p("Based on these findings, the study concludes the following, in the order of its objectives.")
p("First, a lightweight middleware can protect an LLM application against prompt injection without changing the "
  "model or the application's logic. MOCHI is deployed with a single changed line, runs on an ordinary CPU and adds "
  "about a tenth of a second to a request, so the goal of a lightweight, deployable middleware is met. Its conversion "
  "of attachments also extends what such an application can accept: a model that reads only text can serve users who "
  "send images, audio, video and documents, with the same protection applied to their content. The developers "
  "who tested it found it easy to set up and acceptable on every quality characteristic they rated, although five "
  "testers cannot stand for developers in general.")
p("Second, MOCHI's detection is accurate on the kinds of attacks it was trained on, exceeding its targets of a 95% "
  "F1-score and a 5% false positive rate on text, but it generalizes only partly to attacks phrased in new ways. "
  "Detection alone therefore cannot be relied on. Combining rules with a classifier adds recall on unfamiliar "
  "attacks without adding false positives, and long documents and attachments need handling of their own.")
p("Third, MOCHI is effective at mitigation because its layers back each other up: what detection misses, the "
  "marking of outside content, the reply check and the tool-call guard often stop. It nearly eliminates attacks "
  "that aim to extract secrets or send data out, but it does not stop instruction overrides that pass detection, "
  "and its protection of document data depends on that data being labelled.")
p("Fourth, there is a substantial variation in the security performance of an LLM application before and after "
  "MOCHI is implemented. The reduction in successful attacks is statistically significant on every text attack set "
  "and every model tested, and it does not depend on the protection that works by construction.")
p("MOCHI does not make an application immune to prompt injection. It substantially reduces the success of the most "
  "common attacks at a small cost to speed and usability, and it should be one layer of an application's defense "
  "rather than the only one.")

# ---------------------------------------------------------------------------------------- RECOMMENDATIONS
h2("Recommendations")
p("Based on the findings and limitations of this study, the following are recommended to developers and "
  "organizations that deploy MOCHI:")
bullet("**Declare and label what must stay secret.** Applications should declare their system prompt to MOCHI and "
       "label confidential fields in the documents they retrieve, since the reply check protects only values it can "
       "identify. Secrets that the model does not need should not be placed in its prompt at all.")
bullet("**Keep authorization in the tools.** Each tool should still check whether an action is allowed, because MOCHI "
       "holds only tool calls whose destination came from outside content.")
bullet("**Monitor and adjust to the application.** Operators should review MOCHI's telemetry and refused requests, "
       "especially for long documents and attachments, where false positives were highest, and adjust its settings "
       "to their own traffic.")
p("For future researchers, the following are recommended:")
bullet("**Instruction overrides.** Future work should check whether a reply follows the user's request rather than "
       "an injected one, or combine a middleware with structural defenses that keep untrusted data from changing "
       "what an application does, such as CaMeL {c:Defeating Prompt Injections by Design}, StruQ {c:StruQ} and "
       "MELON {c:MELON}.")
bullet("**Generalization.** The classifier should be retrained regularly on new attack styles, including paraphrases, "
       "indirect requests for secrets such as Mosscap's and more Philippine languages, and it may be hardened against "
       "attackers who adapt to it, as DataSentinel does {c:DataSentinel}.")
bullet("**Converted media.** Future work should measure whether a model that reads only text answers correctly about "
       "converted images, recordings and documents, not only whether their text came through, and should improve the "
       "speed and accuracy of image and speech recognition, which account for most of the time and errors of "
       "conversion.")
bullet("**Long documents.** Future versions should score long documents in full at an acceptable cost, for example "
       "on a GPU or by choosing which parts to score, and should lower the false positives on long ordinary "
       "documents.")
bullet("**External data for attachments.** Future work should test MOCHI on prompt injections recorded or filmed by "
       "others, and should run outside image and web collections such as WAInjectBench against a vision model with "
       "and without MOCHI, so that mitigation in attachments is measured on attacks the researchers did not write.")
bullet("**Agents and screens.** Attacks that act through what an agent sees and does, such as pop-ups, need defenses "
       "that inspect rendered interfaces and agent actions, building on runtime analysis such as AgentArmor "
       "{c:AgentArmor}.")
bullet("**Multi-turn attacks.** Session tracking should be extended to the guard() wrapper, which inspects each "
       "call on its own in this version, and attacks spread over several turns should be evaluated and reported as a "
       "category of their own, as one of the expert validators suggested.")
bullet("**Wider evaluation.** MOCHI should be evaluated with larger commercial models, other application domains, "
       "stronger adaptive attackers and a larger group of users asked for the reasons behind their ratings, since "
       "this study used locally hosted models of 7 to 8 billion parameters, one banking scenario, an attacker of the "
       "same size and five user testers.")

d.save(PATH)
print(f"removed {removed} template elements; saved {PATH}")
