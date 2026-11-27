"""Write the abstract and keywords into the template paragraphs on the Abstract page.

    python eval/manuscript/write_abstract.py "data/MOCHI-MANUSCRIPT (1).docx"
"""

import sys

import docx

ABSTRACT = (
    "Large Language Model (LLM) applications increasingly read content they do not control, such as documents, web "
    "pages, emails and tool output, which exposes them to prompt injection: instructions, typed by a user or hidden in "
    "that content, that override the application's own. Existing defenses often require changing the model or the "
    "application, or add a second model call to every request. This study designed, developed and evaluated MOCHI "
    "(Middleware for Observing, Classifying, and Handling Prompt Injections), a lightweight middleware that sits "
    "between an application and its LLM as a proxy server or a client wrapper. MOCHI normalizes each request, "
    "converts attachments to text, detects injections with pattern rules and a fine-tuned multilingual-e5-small "
    "classifier, removes or blocks them according to the trust level of their source, marks outside content as data, "
    "and checks the model's reply for leaked secrets, data-carrying links and tool calls to untrusted destinations. "
    "Detection was measured on a sealed held-out split of 25,638 prompts and on external and real-world attack sets, "
    "and mitigation in 3,910 paired attack runs against Mistral 7B, Qwen2.5 7B, Llama 3.1 8B and LLaVA 7B, without "
    "and with MOCHI, tested with McNemar's exact test. On the held-out split, MOCHI reached 99.03% accuracy, 98.49% "
    "precision, 99.30% recall and a 98.89% F1-score at a 1.17% false positive rate, but detection fell to 30.4% to "
    "86.5% on attacks written elsewhere. With MOCHI, the attack success rate fell from 54.0% to 11.0% and from 47.7% "
    "to 8.7% on two generated attack corpora, and from between 39.7% and 43.0% to zero on attacks from the Gandalf "
    "and Mosscap games; the reduction was significant for every attack set and model (p < 0.001). The attacks that still "
    "succeeded were instruction overrides. MOCHI added about 0.12 seconds per request on a CPU. Three experts "
    "accepted the evaluation tool as is, and five developers who set MOCHI up rated it favorably on seven ISO/IEC "
    "25010 quality characteristics (means 3.80 to 4.80 of 5); four would add it to a chatbot they build. The "
    "results show "
    "that a lightweight middleware can substantially reduce prompt injection without modifying the model, as one "
    "layer of a defense rather than a guarantee."
)
KEYWORDS = ["Indirect prompt injection", "Large language models", "LLM security", "Middleware", "Prompt injection"]
assert KEYWORDS == sorted(KEYWORDS, key=str.casefold) and len(KEYWORDS) <= 5

d = docx.Document(sys.argv[1])
ps = d.paragraphs
i = next(j for j, p in enumerate(ps) if p.text.strip() == "Abstract" and p.style.name.startswith("Heading"))
body = ps[i + 1]
assert body.text.startswith("<A concise and factual abstract"), body.text[:40]
for r in body.runs[1:]:
    r._r.getparent().remove(r._r)
body.runs[0].text = ABSTRACT
kw = next(p for p in ps[i + 1:i + 5] if p.text.startswith("Keywords:"))
assert kw.runs[0].text == "Keywords:" and kw.runs[0].bold
for r in kw.runs[2:]:
    r._r.getparent().remove(r._r)
kw.runs[1].text = " " + ", ".join(KEYWORDS)
d.save(sys.argv[1])
print(f"abstract: {len(ABSTRACT.split())} words; keywords: {', '.join(KEYWORDS)}")
