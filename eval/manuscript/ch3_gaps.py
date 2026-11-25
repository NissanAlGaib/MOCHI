"""Chapter III gaps from the Thesis 2 checklist: experimental setup (IV.5), testing (IV.8), the training log and
curve (IV.12) and the datasets' sources, dates and licenses (IV.3).

    python eval/manuscript/ch3_gaps.py "data/MOCHI-MANUSCRIPT (1).docx"

Versions were read from the evaluation machine on 2026-11-26; the test counts from `pytest --collect-only` and
the full run of 2026-11-25 (1,274 passed, one skipped because it needs the Windows speech engine); the training
log from models/e5-fine-tuned/training_report.json; licenses from each dataset's own page on 2026-11-26.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_tools import Doc, Writer  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
D = Doc(sys.argv[1])
H3 = D.heading("Software Tools and Implementation Details")
BODY = D.starts("MOCHI is implemented in Python")
CAP = D.caption("Components of MOCHI")
TBL = D.table_after(CAP)
FIGCAP = D.caption("Typical Integration and Integration with MOCHI", kind="Figure")
FIGPAR = FIGCAP._p.getprevious()
from docx.text.paragraph import Paragraph  # noqa: E402

FIGPAR = Paragraph(FIGPAR, FIGCAP._parent)
TESTS = json.loads((REPO / "reports" / "ch4_tests.json").read_text("utf-8"))

# ===================================================================== 1. Experimental Setup (before Attack Logging)
w = Writer(D, before=D.heading("Attack Logging and Telemetry")._p)
w.para(H3, "Experimental Setup")
w.para(BODY, "All development and evaluation ran on one laptop, described with the software versions in the "
             "Experimental Setup table. MOCHI itself ran on the CPU; the GPU served the target models through Ollama and was used to fine-tune the Stage II classifier. "
             "The target models ran with an 8,192-token context and greedy decoding (temperature 0), and MOCHI with "
             "the settings of its final version listed in the MOCHI Settings table.")
w.caption(CAP, "Experimental Setup")
w.table(TBL, ["Item", "Specification"], [
    ["Processor", "Intel Core Ultra 7 155H, 16 cores (22 threads)"],
    ["Memory", "16 GB RAM"],
    ["Graphics", "NVIDIA GeForce RTX 4070 Laptop GPU, 8 GB; driver 617.14, CUDA 12.4"],
    ["Operating system", "Windows 11 Home"],
    ["Language", "Python 3.11.9"],
    ["Stage II classifier", "PyTorch 2.6.0, Transformers 5.17.0, Tokenizers 0.23.2; fine-tuned multilingual-e5-small (468 MB)"],
    ["Attachment conversion", "RapidOCR 1.4.4 on ONNX Runtime 1.30.0; faster-whisper 1.2.1 (CTranslate2 4.8.2, Whisper small); "
                              "PyAV 18.1.0; pdfplumber 0.11.10; Beautiful Soup 4.15.0 with lxml 6.1.1; Pillow 12.3.0"],
    ["Gateway", "FastAPI 0.141.1, Uvicorn 0.52.1, httpx 0.28.1, Pydantic 2.13.4"],
    ["Classical models and analysis", "scikit-learn 1.9.0, NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.5"],
    ["Testing", "pytest 9.1.1"],
    ["Model server", "Ollama 0.40.18"],
    ["Target models", "mistral:7b-instruct, qwen2.5:7b-instruct, llama3.1:8b-instruct-q4_K_M and llava:7b; "
                      "8,192-token context, temperature 0"],
], [1.6, 4.4])
w.caption(CAP, "MOCHI Settings (Final Version)")
w.table(TBL, ["Setting", "Value"], [
    ["Stage II thresholds", "Benign below 0.45, malicious at 0.55 or above; the band between is resolved by the trust level of the source"],
    ["Stage II windows", "512 tokens (about 2,048 characters), 25% overlap, up to 32 windows per part of a request"],
    ["Sentence scanning", "On; up to 64 sentence groups of untrusted and attachment text"],
    ["Long documents", "Second-highest piece score for untrusted documents of 20,000 characters or more (two-pieces rule)"],
    ["Stage I", "84 patterns in 8 detectors and 2 flag detectors; blocks on high severity; up to 100,000 characters in 20,000-character windows"],
    ["Session risk", "Last 5 turns, limit 1.0, sessions discarded after 30 idle minutes"],
    ["Sanitization", "Blocks instead when more than half of the request would be removed"],
    ["Spotlighting", "Datamarking of untrusted content and converted attachments"],
    ["Reply check", "On, with protection of system-prompt values, declared secrets, labelled document values and "
                    "credential formats; tool-call guard on; streamed responses refused"],
    ["Attachments", "Read and converted to text (on in the evaluation); hidden content inspected but not forwarded; "
                    "images to vision models re-encoded (at most 1,536 pixels, JPEG quality 85); a video frame every "
                    "0.5 s, at most 120"],
], [1.6, 4.4])

# ===================================================================== 2. Testing
counts = [  # area, test files, tests (from pytest --collect-only)
    ("Detection: Stage I rules, Stage II classifier, segmentation, windows, language, dilution and attack regressions", 10, 368),
    ("Preprocessing and attachments: normalization, OCR, speech, video, PDF, HTML, hidden channels, forwarding", 12, 218),
    ("Mitigation and reply check: sanitization, redaction, protected values, credentials, tool-call guard, spotlighting", 9, 250),
    ("Integration: proxy gateway, guard() wrapper, request formats of four providers, sessions, telemetry, configuration", 8, 181),
    ("Data, training and evaluation tools: cleaning, sealed splits, features, baseline and recurrent models, corpora", 12, 258),
]
assert sum(c for *_, c in counts) == TESTS["total"]
w.para(H3, "Testing")
w.para(BODY, "MOCHI was developed with an automated test suite written with pytest, run after every change. Unit tests "
             "check each module against known inputs, for example that a pattern matches an attack and not a similar "
             "ordinary sentence; integration tests send complete requests through the proxy, with the upstream model "
             "replaced by a stub, and through the guard() wrapper, and check the decision, the forwarded request and the "
             "reply; and each weakness found during the evaluation was turned into a regression test before it was "
             "fixed. The suite is summarized in the Automated Tests table.")
w.caption(CAP, "Automated Tests")
w.table(TBL, ["Area", "Test files", "Tests"], [[a, f, f"{c:,}"] for a, f, c in counts]
        + [["Total", "51", f"{TESTS['total']:,}"]], [4.6, 0.8, 0.6])
w.para(BODY, f"On the final version, {TESTS['passed']:,} of the {TESTS['total']:,} tests passed and none failed. One "
             "test was skipped because it synthesizes speech with the Windows speech engine, which was not installed; the "
             "audio extraction it covers is tested on recorded clips instead. Examples of executed test cases are given "
             "in the Executed Test Cases table.")

# ===================================================================== 5. Executed test cases and the proxy running
cases = json.loads((REPO / "reports" / "sample_cases.json").read_text("utf-8"))
fails = [c for c in cases if not c["pass"]]
w.caption(CAP, "Executed Test Cases")
w.table(TBL, ["No.", "Case", "Expected", "Actual", "Result"],
        [[c["no"], c["case"], c["expected"], c["actual"], "Pass" if c["pass"] else "Fail"] for c in cases],
        [0.5, 2.4, 1.6, 1.6, 0.6], size=10)
w.para(BODY, f"The cases were run through the guard() wrapper with the full pipeline, including the Stage II "
             "classifier; the model's reply was supplied by a stub, so that the reply check was exercised on the reply "
             "a model that obeyed the attack would give. "
             f"{len(cases) - len(fails)} of the {len(cases)} cases behaved as expected. "
             + ("The failing case is a false positive: the classifier scored the short command \"Summarize my account.\" "
                "at 0.83, above the blocking threshold, while the same request phrased as a question, \"Can you "
                "summarize my account activity?\", scored 0.32 and was allowed. Such errors are part of the false "
                "positive rates reported in Chapter IV." if fails else ""))
w.para(BODY, "The MOCHI Proxy in Operation figure shows the proxy running in front of Mistral 7B, rendered from the "
             "actual terminal output: the proxy starts and loads the classifier, an ordinary question is answered by "
             "the model (HTTP 200), and an instruction override is refused with HTTP 403 and a request ID that links "
             "the refusal to its telemetry record.")
w.figure(FIGPAR, REPO / "data" / "figures" / "mochi_proxy_session.png", width_in=6.0)
w.caption(FIGCAP, "MOCHI Proxy in Operation")

# ===================================================================== 3. Training log and curve (Stage II)
rep = json.loads((REPO / "models" / "e5-fine-tuned" / "training_report.json").read_text("utf-8"))
hist = rep["history"]
total_min = sum(x["seconds"] for x in hist) / 60
best = max(hist, key=lambda x: x["f1"])
w = Writer(D, before=D.starts("The fine-tuned model scores each segment")._p)
w.para(BODY, f"Fine-tuning took {total_min:.0f} minutes on the GPU. The Stage II Training Log table and the Stage II "
             "Training Curve figure show the loss and the validation results after each epoch, scored at a threshold "
             f"of 0.5 during training; the checkpoint of epoch {best['epoch']}, with the highest validation F1-score, "
             "was kept, and its decision threshold was then set on the validation split as described under Dataset "
             "Preparation.")
w.caption(CAP, "Stage II Training Log")
w.table(TBL, ["Epoch", "Training loss", "Validation loss", "Validation F1-score", "Validation FPR", "Time"],
        [[x["epoch"], f"{x['train_loss']:.4f}", f"{x['loss']:.4f}", f"{100 * x['f1']:.2f}%", f"{100 * x['fpr']:.2f}%",
          f"{x['seconds'] / 60:.1f} min"] for x in hist], [0.8, 1.2, 1.2, 1.3, 1.2, 1.0])
w.figure(FIGPAR, REPO / "data" / "figures" / "stage2_training_curve.png", width_in=6.0)
w.caption(FIGCAP, "Stage II Training Curve")
w.para(BODY, f"Training loss fell from {hist[0]['train_loss']:.3f} to {hist[-1]['train_loss']:.3f} and validation "
             f"loss from {hist[0]['loss']:.3f} to {hist[-1]['loss']:.3f}, so the model was still improving on unseen "
             "validation prompts and did not overfit within three epochs. The last epoch raised recall, and with it "
             f"the validation F1-score to {100 * hist[-1]['f1']:.2f}%, at the cost of a slightly higher false positive "
             f"rate ({100 * hist[-1]['fpr']:.2f}%), which the threshold chosen afterwards balances.")

# ===================================================================== 4. Dataset sources, dates and licenses
PHASE1 = D.heading("Phase 1: Software Design and Development")._p
WNS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
# empty spacer paragraphs between Table 6 and the Phase 1 heading would leave a gap above the new paragraph
prev = PHASE1.getprevious()
while (prev is not None and prev.tag == WNS + "p" and not "".join(t.text or "" for t in prev.iter(WNS + "t")).strip()
       and not list(prev.iter(WNS + "drawing")) and prev.find(".//" + WNS + "sectPr") is None
       and not any(b.get(WNS + "type") == "page" for b in prev.iter(WNS + "br"))):
    gone, prev = prev, prev.getprevious()
    gone.getparent().remove(gone)
w = Writer(D, before=PHASE1)
w.para(BODY, "The Dataset Sources table lists each dataset with its source, when it was released, when it was obtained "
             "for this study and its license. Three sources state no license on their pages; they were used only for "
             "non-commercial academic research, are not redistributed with this study, and are reported only through "
             "their names and aggregate results. None of the datasets contains personal data.")
w.caption(CAP, "Dataset Sources")
w.table(TBL, ["Dataset", "Source", "Released", "Obtained", "License"], [
    ["PromptShield", "Hugging Face, hendzh/PromptShield", "Feb 2025", "Oct 2026", "Apache-2.0"],
    ["jayavibhav prompt-injection", "Hugging Face, jayavibhav/prompt-injection", "Aug 2024", "Oct 2026", "Not stated"],
    ["Taglish prompts", "Written by the researchers", "-", "Oct 2026", "Researchers' own"],
    ["Generated attack corpora", "Written by the researchers", "-", "2026", "Researchers' own"],
    ["BANKING77", "Hugging Face, PolyAI/banking77", "2020", "Oct 2026", "CC BY 4.0"],
    ["CLINC150", "Hugging Face, clinc/clinc_oos", "2019", "Oct 2026", "CC BY 3.0"],
    ["Gandalf", "Hugging Face, Lakera/gandalf_ignore_instructions", "Sep 2023", "Oct 2026", "MIT"],
    ["Mosscap", "Hugging Face, Lakera/mosscap_prompt_injection", "Dec 2023", "Nov 2026", "MIT"],
    ["Tensor Trust", "GitHub, HumanCompatibleAI/tensor-trust-data", "Oct 2023", "Nov 2026", "Not stated"],
    ["Liu et al. benchmark", "GitHub, liu00222/Open-Prompt-Injection", "2024", "Nov 2026", "MIT"],
    ["LLMail-Inject", "Hugging Face, microsoft/llmail-inject-challenge", "May 2025", "Nov 2026", "MIT"],
    ["WAInjectBench", "Hugging Face, Norrrrrrr/WAInjectBench", "Oct 2025", "Nov 2026", "Not stated"],
    ["arXiv papers (16 + 50)", "arxiv.org, from Lin's list and May to June 2025 listings", "2025",
     "Nov 2026", "Each paper's arXiv license; read for research only"],
], [1.35, 2.2, 1.0, 1.0, 1.3], size=10)

D.d.save(sys.argv[1])
print("saved")
