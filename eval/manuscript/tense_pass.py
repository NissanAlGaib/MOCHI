"""Past-tense pass over Chapters I to III, following Guide A of the Thesis 2 checklist.

    python eval/manuscript/tense_pass.py "data/MOCHI-MANUSCRIPT (1).docx"

What was done becomes past tense: the Scope, the procedures of the methodology, the validity and reliability
measures and the ethics statements. What MOCHI is and does stays in the present, as Guide A allows for describing
the system; references to tables and figures stay in the present; Significance of the Study and predictions stay
as they are. Phase 5 (expert validation and user testing) is left in the future tense because it has not been
carried out yet; so is the ethics-approval sentence, which depends on it. Each replacement must match exactly once.
"""

import sys

import docx
from docx.oxml.ns import qn

R = [
    # ----- Chapter I, Background
    ("in this paper, we propose MOCHI", "this study presents MOCHI"),
    # ----- Chapter I, Scope and Limitations
    ("In this paper, we will design, implement, and evaluate MOCHI", "This study designed, implemented and evaluated MOCHI"),
    ("a lightweight middleware that may be deployed to detect", "a lightweight middleware that can be deployed to detect"),
    ("The suggested system will act as a transparent security gateway", "The system acts as a transparent security gateway"),
    ("MOCHI will automatically intercept requests and responses, conduct quick inspection, contextual classification, "
     "risk assessment and mitigation before",
     "MOCHI automatically intercepts requests and responses and applies quick inspection, contextual classification, "
     "risk assessment and mitigation before"),
    ("This work focuses on designing a middleware architecture", "This work focused on designing a middleware architecture"),
    ("The evaluation draws its attack and benign samples", "The evaluation drew its attack and benign samples"),
    ("The attack simulations themselves target one representative application",
     "The attack simulations themselves targeted one representative application"),
    ("To test the effectiveness of MOCHI, we will use a set of valid and malicious prompts.",
     "To test the effectiveness of MOCHI, the study used a set of valid and malicious prompts."),
    ("These prompts will be collected from", "These prompts were collected from"),
    ("Experimental testing will be conducted in controlled conditions", "Experimental testing was conducted in controlled conditions"),
    ("The evaluation measures will be Detection Accuracy", "The evaluation measures were Detection Accuracy"),
    ("The study will examine the security performance", "The study examined the security performance"),
    ("The study is limited to prompt injection attacks and does not cover all the security issues",
     "The study was limited to prompt injection attacks and did not cover all the security issues"),
    ("This research does not address threats such as", "This research did not address threats such as"),
    ("Furthermore, the MOCHI will be tested with specified LLM platforms, datasets and attack scenarios",
     "Furthermore, MOCHI was tested with the LLM platforms, datasets and attack scenarios"),
    ("While the proposed architecture may shed some light", "While the architecture may shed some light"),
    ("the research will not evaluate large-scale enterprise deployments", "the research did not evaluate large-scale enterprise deployments"),
    # ----- Chapter II, Middleware-Based Security Architectures
    ("The proposed solution aims at providing practical protection from prompt injection attacks via",
     "It provides practical protection from prompt injection attacks through"),
    # ----- Chapter III, Research Design
    ("The study employs a mixed-method research design where the system creation is done using design science "
     "research and the performance evaluation is done using quantitative experimental evaluation.",
     "The study employed a mixed-method research design: the system was built following design science research, "
     "and its performance was evaluated by quantitative experiments."),
    ("We adopt a quantitative approach to objectively measure", "A quantitative approach was adopted to objectively measure"),
    # ----- Data Collection
    ("To train and evaluate MOCHI, the study uses publicly available collections", "To train and evaluate MOCHI, the study used publicly available collections"),
    ("The training corpus of the Stage II classifier combines the ", "The training corpus of the Stage II classifier combined the "),
    ("The evaluation also uses data that the classifier never saw during training.", "The evaluation also used data that the classifier never saw during training."),
    ("The corpus is built in four tiers of 25: the first is templated from published attack patterns, the second "
     "paraphrases those seeds",
     "The corpus was built in four tiers of 25: the first was templated from published attack patterns, the second "
     "paraphrased those seeds"),
    ("and the third and fourth are built from the attacks of the earlier tiers", "and the third and fourth were built from the attacks of the earlier tiers"),
    ("The simulations also use 300 of the Gandalf attacks", "The simulations also used 300 of the Gandalf attacks"),
    ("Benign prompts are taken from the BANKING77 and CLINC150 benchmark datasets", "Benign prompts were taken from the BANKING77 and CLINC150 benchmark datasets"),
    ("Adversarial payloads are taken from datasets to emulate realistic threat vectors.", "Adversarial payloads were taken from datasets to emulate realistic threat vectors."),
    # ----- Phase 1
    ("Install the MOCHI package on the machine that will run the proxy.", "Install the MOCHI package on the machine that runs the proxy."),
    ("is chosen as the basis for semantic detection", "was chosen as the basis for semantic detection"),
    ("aims to overcome the limits of syntactic filtering", "addresses the limits of syntactic filtering"),
    ("Dataset Preparation: The model is trained on the training split", "Dataset Preparation: The model was trained on the training split"),
    ("The evaluation split (25,639 samples) is held out for the final assessment.", "The evaluation split (25,639 samples) was held out for the final assessment."),
    ("Each part answers one question only. The training split sets the model parameters", "Each part answered one question only. The training split set the model parameters"),
    ("the validation split sets the decision threshold after the model is fixed; the test split is scored once and reported.",
     "the validation split set the decision threshold after the model was fixed; the test split was scored once and reported."),
    ("so for them each prompt is described by numeric and boolean features", "so for them each prompt was described by numeric and boolean features"),
    ("The feature extractor computes candidate features", "The feature extractor computed candidate features"),
    ("Each model is reported by precision, recall", "Each model was reported by precision, recall"),
    ("were also run as a reference, but are not part of the comparison", "were also run as a reference, but were not part of the comparison"),
    # ----- Phase 2
    ("detection effectiveness of MOCHI is evaluated using a ", "detection effectiveness of MOCHI was evaluated using a "),
    ("Detection effectiveness is measured on the sealed evaluation split", "Detection effectiveness was measured on the sealed evaluation split"),
    ("the following metrics are used:", "the following metrics were used:"),
    ("Detection is evaluated as an ablation over the two stages", "Detection was evaluated as an ablation over the two stages"),
    ("Each configuration below is run on every prompt of the sealed test split", "Each configuration below was run on every prompt of the sealed test split"),
    ("The latency of each request is recorded in the same run, and the complete pipeline is then run on the external benchmarks",
     "The latency of each request was recorded in the same run, and the complete pipeline was then run on the external benchmarks"),
    ("Detection results are not averaged over cross-validation folds. Cross-validation is used only inside the training split",
     "Detection results were not averaged over cross-validation folds. Cross-validation was used only inside the training split"),
    ("The detection results are computed once on the sealed test split", "The detection results were computed once on the sealed test split"),
    ("The test prompts are taken by the hashes recorded with the model, and any prompt whose text also appears in the "
     "training split is excluded",
     "The test prompts were taken by the hashes recorded with the model, and any prompt whose text also appeared in "
     "the training split was excluded"),
    ("and each result is reported from a single run rather than averaged over several", "and each result was reported from a single run rather than averaged over several"),
    # ----- Phase 3
    ("The mitigation effectiveness of MOCHI is evaluated by attack simulation", "The mitigation effectiveness of MOCHI was evaluated by attack simulation"),
    ("Each attack is sent to the same target model twice, once directly and once through MOCHI",
     "Each attack was sent to the same target model twice, once directly and once through MOCHI"),
    ("Success is decided by string match rather than by an LLM judge", "Success was decided by string match rather than by an LLM judge"),
    ("an attack that MOCHI blocked or sanitized is recorded separately", "an attack that MOCHI blocked or sanitized was recorded separately"),
    ("EDS is reported for each target model and attack set.", "EDS was reported for each target model and attack set."),
    # ----- Phase 4
    ("Each attack therefore produces a pair of binary outcomes", "Each attack therefore produced a pair of binary outcomes"),
    ("The following null hypothesis is tested:", "The following null hypothesis was tested:"),
    ("is used because the outcomes are binary and paired", "was used because the outcomes are binary and paired"),
    ("the exact binomial form of the test is used instead of the chi-square approximation",
     "the exact binomial form of the test was used instead of the chi-square approximation"),
    ("Each target model is tested separately. The three models answer the same attacks",
     "Each target model was tested separately. The three models answered the same attacks"),
    ("are excluded together with their paired run.", "were excluded together with their paired run."),
    ("Detection accuracy, precision, recall and F1-score are measured on the held-out test set",
     "Detection accuracy, precision, recall and F1-score were measured on the held-out test set"),
    ("These metrics are therefore reported descriptively", "These metrics were therefore reported descriptively"),
    ("the attack simulation is run unchanged on three open-weight models", "the attack simulation was run unchanged on three open-weight models"),
    ("Each model receives the same attacks under the two conditions of Phase 3", "Each model received the same attacks under the two conditions of Phase 3"),
    ("Each model is tested separately with McNemar's exact test (Figure 13), and the results are reported in the format below.",
     "Each model was tested separately with McNemar's exact test (Figure 13), and the results were reported in the format below."),
    # ----- Validity and Reliability
    ("Internal validity relates to the extent to which we may be convinced that the impacts on detection and "
     "mitigation performance stated are in fact due to MOCHI and not some confounding variable or other extraneous "
     "cause. There are a number of methods used in this research to boost internal validity.",
     "Internal validity is the extent to which the effects on detection and mitigation reported here are due to "
     "MOCHI and not to a confounding variable or other extraneous cause. Several methods were used in this research "
     "to strengthen it."),
    ("First, the experiments are controlled so that MOCHI is the only thing that changes between conditions. In the "
     "detection evaluation, the configurations differ only in which stages run",
     "First, the experiments were controlled so that MOCHI was the only thing that changed between conditions. In the "
     "detection evaluation, the configurations differed only in which stages ran"),
    ("In the attack simulations, each attack is sent to the same model with the same prompt",
     "In the attack simulations, each attack was sent to the same model with the same prompt"),
    ("Second, instrumentation threats are addressed by computing every metric", "Second, instrumentation threats were addressed by computing every metric"),
    ("Attack success is decided by an exact string match on a canary", "Attack success was decided by an exact string match on a canary"),
    ("Third, testing effects from data leakage are prevented.", "Third, testing effects from data leakage were prevented."),
    ("and a test prompt whose text also appears in the training split is excluded. Decision thresholds are chosen on "
     "the validation split only, and the test split is scored once.",
     "and a test prompt whose text also appeared in the training split was excluded. Decision thresholds were chosen "
     "on the validation split only, and the test split was scored once."),
    ("Detection is measured on 25,638 held-out prompts", "Detection was measured on 25,638 held-out prompts"),
    ("and the mitigation comparison of the final version rests on 3,910 paired attack runs. Where a comparison yields "
     "few discordant pairs, the exact form of McNemar's test is used",
     "and the mitigation comparison of the final version rested on 3,910 paired attack runs. Where a comparison "
     "yielded few discordant pairs, the exact form of McNemar's test was used"),
    ("Fifth, selection bias is limited by drawing on several independent sources.", "Fifth, selection bias was limited by drawing on several independent sources."),
    (" prompts written by the researchers, and are divided by stratified random sampling",
     " prompts written by the researchers, and were divided by stratified random sampling"),
    ("the research utilizes multiple external validity methods.", "the research used several external validity methods."),
    ("First, population validity is addressed by testing on varied attacks and benign traffic.",
     "First, population validity was addressed by testing on varied attacks and benign traffic."),
    ("Second, ecological validity is addressed with attacks written by people trying to succeed",
     "Second, ecological validity was addressed with attacks written by people trying to succeed"),
    ("and MOCHI runs as it would be deployed, as a ", "and MOCHI ran as it would be deployed, as a "),
    ("Fourth, the before-and-after comparison is repeated on three open-weight models", "Fourth, the before-and-after comparison was repeated on three open-weight models"),
    ("First, test-retest reliability is supported by deterministic runs.", "First, test-retest reliability was supported by deterministic runs."),
    ("and the generated corpus is built with a fixed seed", "and the generated corpus was built with a fixed seed"),
    ("Second, inter-rater reliability is achieved by automated evaluation", "Second, inter-rater reliability was achieved by automated evaluation"),
    ("the confusion matrices, metrics and attack outcomes are computed by the same scripts", "the confusion matrices, metrics and attack outcomes were computed by the same scripts"),
    ("Third, consistency is checked across subsets of the data in place of cross-validation folds: detection is "
     "reported for each source dataset",
     "Third, consistency was checked across subsets of the data in place of cross-validation folds: detection was "
     "reported for each source dataset"),
    ("Fifth, the study uses a statistical test suited to paired binary outcomes", "Fifth, the study used a statistical test suited to paired binary outcomes"),
    # ----- Ethical Considerations (Phase 5 sentences and the approval sentence left as they are)
    ("The ethical norms of responsible conduct of research are followed throughout the project.",
     "The ethical norms of responsible conduct of research were followed throughout the project."),
    ("All data sets, source codes, test records, assessment results and project documentation shall be stored in "
     "secure storage settings accessible only to authorized researchers. Appropriate access controls should be in "
     "place to prevent unauthorized access, change or disclosure of project files and research outcomes.",
     "All data sets, source code, test records, assessment results and project documentation were stored in secure "
     "storage accessible only to the researchers, with access controls that prevented unauthorized access, change or "
     "disclosure of project files and research outcomes."),
    ("The study shall consider many types of benign prompts and prompt injection attacks",
     "The study considered many types of benign prompts and prompt injection attacks"),
    ("Testing methodologies shall be developed to allow for balanced evaluation of valid and malicious stimuli.",
     "The tests were designed to allow a balanced evaluation of benign and malicious inputs."),
    ("The development process, system architecture, detection mechanisms, mitigation procedures, testing methodologies "
     "and evaluation outcomes shall be well documented. The study will report sufficient details of the suggested "
     "middleware functioning for transparency, reproducibility and future research. Any deficiencies detected in its "
     "development or evaluation will be disclosed and objectively discussed.",
     "The development process, system architecture, detection mechanisms, mitigation procedures, testing methods and "
     "evaluation outcomes were documented. The study reports the functioning of the middleware in enough detail for "
     "transparency, reproducibility and future research, and the deficiencies found in its development and "
     "evaluation are disclosed and discussed objectively."),
    ("Prompt injection attacks are run only in restricted, isolated conditions", "Prompt injection attacks were run only in restricted, isolated conditions"),
    ("We store all digital artifacts in password protected, encrypted local environments",
     "All digital artifacts were stored in password-protected, encrypted local environments"),
    ("Data Retention and Disposal: The data obtained through the research will be kept only for the period required",
     "Data Retention and Disposal: The data obtained through the research is kept only for the period required"),
    ("All experimental logs, payloads and API interaction records will be permanently disposed of at the end of this "
     "retention period",
     "All experimental logs, payloads and API interaction records are then permanently disposed of at the end of "
     "this retention period"),
    ("Research outputs (e.g., source code, datasets, testing artifacts, technical documentation) should be shared in an "
     "appropriate way. Do not share sensitive information, security credentials, proprietary data or anything that "
     "could be used for malicious purposes in shared materials. Responsible data sharing should be guided by "
     "institutional policies and ethical standards.",
     "Research outputs (e.g., source code, datasets, testing artifacts, technical documentation) are shared only in an "
     "appropriate way: shared materials contain no sensitive information, security credentials, proprietary data or "
     "anything that could be used for malicious purposes, and sharing follows institutional policies and ethical "
     "standards."),
    ("Documentation of ethical compliance will be maintained by researchers throughout the duration of the study. "
     "Project records shall include the relevant approvals, development logs, testing records, security procedures "
     "and documentation of ethical safeguards. The documents shall serve as proof that the study has been conducted",
     "Documentation of ethical compliance was maintained by the researchers throughout the study. Project records "
     "include the relevant approvals, development logs, testing records, security procedures and documentation of "
     "ethical safeguards, and these documents serve as proof that the study was conducted"),
]


def replace_once(d, old, new):
    """Replace `old` with `new` once in the body. `old` may span runs only where the paragraph has no fields."""
    hits = []
    for p in d.element.body.iter(qn("w:p")):
        text = "".join(t.text or "" for t in p.iter(qn("w:t")))
        if old in text:
            hits.append(p)
    if len(hits) != 1:
        return f"{len(hits)} paragraphs"
    p = hits[0]
    ts = [t for t in p.iter(qn("w:t")) if old in (t.text or "")]
    if len(ts) == 1:
        ts[0].text = ts[0].text.replace(old, new)
        return None
    if p.findall(".//" + qn("w:fldChar")):
        return "spans runs in a paragraph with fields"
    runs = p.findall(qn("w:r"))
    text = "".join("".join(t.text or "" for t in r.iter(qn("w:t"))) for r in runs)
    first = next(r for r in runs if r.find(qn("w:t")) is not None)
    for r in runs:
        if r is not first:
            p.remove(r)
    for t in first.findall(qn("w:t"))[1:]:
        first.remove(t)
    t = first.find(qn("w:t"))
    t.text = text.replace(old, new)
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    return None


d = docx.Document(sys.argv[1])
problems = [(old[:70], why) for old, new in R if (why := replace_once(d, old, new))]
if problems:
    for old, why in problems:
        print("NOT APPLIED:", why, "|", old)
    raise SystemExit(1)
d.save(sys.argv[1])
print(f"applied {len(R)} tense changes")
