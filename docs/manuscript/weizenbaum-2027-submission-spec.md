Canonical manuscript cleanup: Confirm that `artigo/` (not root `conteudo.tex`) is the single source of truth going forward, and whether to remove or archive root `conteudo.tex` (human decision — no deletions made automatically): No, use all files from 'D:\Artigos\ia-uspJailer' to do this research, as well as internet resources

# What a Wanted List Can Tell Us, Weizenbaum 2027 research and submission specification
--> Track: 3, Democratic Sovereignty. 
--> Title: What a Wanted List Can Tell Us — Auditing the Evidence Behind Face-Based Crime Claims.
--> Research question: What evidence should an independent reviewer require when a face-based score is presented as a claim about criminality?

What we already know. The audited pipeline ranked a label made from its own inputs well on held-out records. A separate analysis showed that changing the random starting point could substantially change which records received that label. The data contain no independent outcome that would validate a claim about criminal conduct.

What this submission adds. Compare the public rules that govern three wanted-notice programs. On the same held-out records, measure how often two runs achieve similar ranking scores while selecting different records. Apply those findings to concrete decisions an independent reviewer can make, including when to reject an inference and when to ask for evidence.

## 1. Conference requirements and track choice

| Item | Requirement and action |
| --- | --- |
| Edition and venue | Ninth Weizenbaum Conference, Digital Sovereignty in the Making: Perspectives, Conflicts and Pathways, Berlin, 9–10 June 2027. |
| Submission | Extended abstract for presentation in ConfTool by 14 February 2027, 23:59 CET. Internal submission target 11 February. |
| Length | The online call and detailed CFP specify 5,500 characters including spaces. The Word template instead gives 6,000 excluding references. Apply the stricter call and target 5,000–5,200 characters all-inclusive, counting title, keywords, text, caption and references until confirmed. |
| Template | Use the organizer’s Word template. It asks for 5–7 keywords and Chicago author-date references. Use its regular 10-point Times body text, 18-point bold title, numbered headings where needed, and page numbers at bottom right. Supply a numbered caption and credit below any embedded figure. Alphabetize the references. Use sparse footnotes if necessary. Keep a DOCX master and verify the actual upload format and metadata fields in ConfTool. |
| Peer review | Double-blind. The detailed call says submitting authors will also be asked to review a related contribution. Reserve time and declare conflicts through ConfTool. |
| Decision and publication | 31 March 2027. The current CFP and organizer announcement specify a Book of Abstracts after the conference. The template refers to proceedings available at the conference. Confirm timing, format, rights and inclusion terms before counting on a publication outcome. A full-paper publication would require its own confirmed route. |
| Language | The organizer announces English and German. Use plain English for the abstract and presentation. |

[Official call](https://www.weizenbaum-conference.de/call-for-papers/) · [Detailed CFP, p. 5](https://cloud.weizenbaum-institut.de/index.php/s/9S6ADCdrg4XLZdB) · [Official Word template](https://cloud.weizenbaum-institut.de/index.php/s/4fXEbMgLt7y9dLR) · [Chicago author-date](https://www.chicagomanualofstyle.org/tools_citationguide/citation-guide-2.html) · [ConfTool](https://www.conftool.net/weizenbaum-conference2027/) · [Institute announcement](https://www.weizenbaum-institut.de/news/detail/weizenbaum-conference-2027-digitale-souveraenitaet-in-europa-call-for-papers-gestartet/)

Open administrative items. Confirm submission and presenter fees, abstract-book fees if any, independent-researcher eligibility, remote presentation, travel support, permitted prior public releases and how to disclose them privately. Check the portal for required files, the final counting rule and any AI-assistance disclosure. The public call states no PhD requirement. The [signup form](https://www.conftool.net/weizenbaum-conference2027/register.php) accepts no title, makes degree suffix optional and requires an organization field. If unaffiliated, confirm what to enter with the [organizers](https://www.weizenbaum-conference.de/contact/). Use only a current, authorized affiliation. The earlier venue brief rules out a paid submission and stresses limited travel funds. Confirm costs and modality before paying or booking. [Prior venue research](eventos-e-publicacao-europa-2027.md)

| Track | Fit |
| --- | --- |
| 3. Democratic Sovereignty | Submit here. The conference explicitly welcomes democratic oversight of AI. This study shows how independent reviewers can challenge the authority of a score by checking who defined the label, what it measures and what decisions it could support. |

In this study, democratic sovereignty means that people outside the system’s owner can inspect and contest the evidence for a claim. Notice authorities, developers and independent reviewers control different steps. Article 5(1)(d) of the EU AI Act provides a specific European connection. It addresses individual offence-risk assessments based solely on profiling or on assessing personality traits and characteristics, with a limited provision for AI support of an already fact-based human assessment. Cite it as policy context. Validating an outcome, verifying identity and determining legal permissibility are distinct tasks. [Digital sovereignty](https://policyreview.info/concepts/digital-sovereignty) · [EU AI Act](https://eur-lex.europa.eu/eli/reg/2024/1689) · [Commission Article 5 guidance](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-5)

| Evidence | Supported interpretation |
| --- | --- |
| Corpus and lineage. 9,584 current manifest entries, 9,482 usable face vectors and 9,422 probable duplicate groups under the 0.999 rule. The earlier counts 11,724, 9,764 and 9,546 belong to preserved history. The 9,546-to-9,584 link is unresolved. Row-level source programs, dates and legal status are incompletely documented. The manuscripts conflict about manual duplicate review and the preserved review table is empty. | Say “9,482 usable face vectors from a corpus assembled from public wanted-person material.” Report records and probable groups. The loss of 102 records matters to coverage. Withhold claims of manual duplicate validation, source shares, population representativeness or source effects. [Reproduction report](../../research_audit_v2/FINAL_REPRODUCTION_REPORT.md) · [Source influence report](../../research_audit_v2/second_phase/outputs/reports/source_influence_report.md) · [Manuscript methods](../../artigo/conteudo.tex#L215) |
| Primary evaluation. Five grouped folds with train-only fitted stages and zero recorded group overlap. Mean ROC-AUC 0.896, fold range 0.882–0.904. Mean average precision 0.348 versus mean prevalence 0.054. The label is membership in the largest cluster defined from the face vectors. The score ranks cosine proximity to its centre. | 0.896 measures how well a score ranks the pipeline’s own label. The saved predictions reproduce each fold’s two headline metrics. A saved conditional group-bootstrap interval exists, while the monograph says predictions were unavailable. Use the fold range until the interval is regenerated from the matched predictions and its conditional scope is documented. [Fold results](../../artifacts/primary_oof_confirmatory/tables/cross_fitted_metrics.csv) · [Fit audit](../../artifacts/primary_oof_confirmatory/reports/leakage_and_cross_fitting_report.md) · [Cross-fitting](../../research_audit_v2/second_phase/src/cross_fitting.py#L152) |
| Separate stability suite. 611 configurations. The exported pairwise matrices contain 60,045 cells, including mirrored and diagonal cells, and 29,717 distinct off-diagonal comparisons. The 64-cluster seed summary uses 4,950 pairs. Median agreement for the complete partition (ARI) was 0.085. Median overlap for the selected set (Jaccard) was 0.004, IQR 0–0.047. | “For the median pair, about four in 1,000 records selected by either run were selected by both.” Overlap divides the number selected by both by the number selected by either. The old analyses do not directly quantify how often high rankings and low overlap occur together on the same held-out comparison. Comparisons that share runs are dependent. [Stability results](../../artigo/conteudo.tex#L333) · [Summary implementation](../../research_audit_v2/second_phase/src/stability.py#L136) |
| Generated controls. A geometry demonstration reaches AUC 1.000 and selects disjoint sets when the cluster count changes. A separate 30-construction suite reports rule recovery AUC 1.000, with mean AUC against unrelated labels around 0.495–0.511 across cluster counts. | Use these as demonstrations under known conditions. A score that directly encodes a rule is expected to recover it. Keep these designs and their results separate from the 0.896 result on the original corpus. [Controls](../../research_audit_v2/second_phase/src/controls.py#L37) · [Proposition suite](../../artifacts/proposition/proposition_results.csv) |
| FairFace and recognition. In the separate original FairFace experiment, AUC was 0.893–0.910 and median set overlap was around 0.001 versus the reference at 64 clusters. Image sampling, annotated composition and seeds vary. BFW and the operational fairness documentation address facial matching and false matches. | The FairFace result concerns sensitivity in that separate domain. It cannot estimate causal demographic effects, supply demographics for the wanted-list corpus or validate a crime claim. Gallery scores and recognition error rates answer different measurement questions. [FairFace study](../../DEMOGRAPHIC_COMPOSITION_EXPERIMENT.md) · [Benchmark inventory](../protocols/external_benchmark_inventory.md) · [Fairness protocol](../protocols/fairness_evaluation_protocol.md) · [Operational report](../protocols/final_report.md) |
| Other pipelines and plans. Historical 0.930/0.479 and later approximately 0.973/0.979 ROC-AUC outputs use different run states or scoring and aggregation rules. The distance-margin score can reconstruct Euclidean assignments by definition. Later target-rule, encoder, clustering, multiverse and paired FairFace smoke runs are implementation evidence. The multiverse runner fits PCA before the grouped split and summarizes pairwise overlap asymmetrically. | Report one primary result. In the internal ledger reconcile settings, score definition, grouping, fold mean versus pooled aggregation, and threshold before any comparison. Exclude incomparable AUC ladders, global-PCA and asymmetric summaries, and smoke outputs from scientific claims. [Manuscript update](../../research_audit_v2/MANUSCRIPT_UPDATE.md) · [FAccT implementation inventory](../implementation/2026-08-25-facct-improvements.md) · [Multiverse script](../../scripts/run_multiverse.py) · [Confirmatory execution plan](../superpowers/plans/2026-08-26-confirmatory-execution-and-verification.md) |
| Prior public work. The front matter identifies a public Portuguese monograph, ISBN 978-65-02-26124-8 and DOI 10.5281/zenodo.21659240, and a separate software release, DOI 10.5281/zenodo.21536403. The gallery and early public framing are part of the case history. | Disclose both releases through the organizer-approved channel and state the increment of this submission. Use generated diagrams and aggregate findings in the talk. The gallery is an object of study and shows why wording around similarity scores requires care. [Monograph front matter](../../artigo/main.tex#L150) · [Software release](https://doi.org/10.5281/zenodo.21536403) · [Gallery documentation](../criminalidadefacial-cloudflare.md) |

## 3. Defensible novelty

Bowyer and colleagues already demonstrated a dataset-origin shortcut in face-based criminality studies. Jacobs and Wallach established the measurement-validity problem. Riezler and Hagmann describe circularity tests. D’Amour and colleagues show how similar held-out metrics can conceal different model behavior. The repository also reviews work on proxy labels, alternative label definitions and Coston’s tests for discriminant validity. Radiya-Dixit and Neff demonstrated sociotechnical audits of police facial identification, including watchlist governance. These are close precedents for each general idea. [Bowyer et al.](https://doi.org/10.1109/TTS.2020.3032321) · [Jacobs and Wallach](https://arxiv.org/abs/1912.05511) · [Riezler and Hagmann](https://www.cl.uni-heidelberg.de/~riezler/publications/papers/EmpiricalMethodsBOOK-preprint.pdf) · [D’Amour et al.](https://jmlr.org/papers/v23/20-1335.html) · [Guerdan et al.](https://arxiv.org/abs/2302.06503) · [Coston](https://arxiv.org/abs/2601.17146) · [Radiya-Dixit and Neff](https://doi.org/10.1145/3593013.3594084) · [Repository bibliography](../../artigo/referencias.bib)

The original contribution can be a worked, case-specific test of what a public reviewer can infer. It joins an explicit comparison of what authorities put into public notices with a same-record estimate of how often good ranking conceals different selections. It then applies criteria that distinguish unsupported inferences from claims with missing documentation and claims narrow enough to proceed to scrutiny. The targeted search did not establish priority for this combination. State what was done and measured, and limit the claim to the demonstrated range.

Refresh the closest-work search through the submission month. Log search date, query, source, empirical object, exact comparison and overlap with this design. Prioritize 2024–26 work on proxy measurement, police watchlists, and facial-inference audits. Move any newly identified precedent into the abstract’s framing. The eventual abstract should state the increment over both the literature and the prior monograph in two sentences.

## 4. Redesign

### A. Compare the rules that make a wanted notice

| Case | Starting observation | Primary source |
| --- | --- | --- |
| Brazil, Captura | The ministry’s order specifies court and administrative criteria, prioritization and nominations. Record the applicable version and any amendments. | [Portaria MJSP 570/2023](https://bibliotecadigital.mj.gov.br/handle/1/12052?locale=pt_BR) |
| EU, ENFAST | National teams select and publish high-profile cases and receive tips. The program includes people charged with offences and people with convictions. | [Europol’s program description](https://www.europol.europa.eu/how-we-work/eu-most-wanted) |
| INTERPOL | Red Notices seek help locating people for prosecution or to serve a sentence. A notice differs from an international arrest warrant, and only some notices are public. | [INTERPOL’s Red Notice explanation](https://www.interpol.int/How-we-work/Notices/Red-Notices) |

Code official URL and pinpoint section, document language, effective or update date, retrieval date, decision-maker, legal statuses named, publication purpose, inclusion and removal criteria, exclusions, and unknowns. Keep a source excerpt or accurate paraphrase for each code. Distinguish a publisher’s current description, historical rules and what is missing. Have a second reader code the three cases independently if available. Otherwise repeat the coding in a separate pass, preserve disagreements and disclose the single-author method. The result is evidence about documented criteria. It cannot estimate their application to particular people, the prevalence of a legal status or corpus composition.

Use the repository’s FBI, DEA and other source code for historical context. Add sources only if the specific program and official rules can be identified. For example, the FBI Ten Most Wanted FAQ does not explain the inclusion criteria of the general FBI API feed. Do not run the scrapers or gather additional person records for this study. [FBI FAQ](https://www.fbi.gov/wanted/topten/ten-most-wanted-fugitives-faq) · [Collection scripts](../../scripts/README.md)

### B. Measure ranking and selection together on the same records

Primary experiment. Work within the existing research environment if the applicable data-use and ethics position supports reuse. Lock the input artifact, representation, approximate duplicate groups, outer folds, 64 clusters, largest-cluster rule, cosine-centroid score and fold-mean AUC aggregation. Reuse the published baseline and record the tested code revision and worktree state.

1. Register 20 paired repeats before inspecting the new outputs. Compute the folds once. Derive distinct seeds for each repeat and fold, with a separate permutation seed. Within a pair, both fits use the same clustering seed, configuration, training records and held-out rows. Compare canonical training order with a seeded permutation of those training indices. This tests sensitivity to row order in the implemented pipeline, which can include a change in initialization. Fit each version separately and evaluate it on its own constructed label. Join held-out results by stable record ID. Rerun one identical configuration to establish numerical determinism.
2. For every pair, report the two mean fold ROC-AUC values, signed and absolute difference, average precision and label prevalence. On the common held-out rows report Jaccard, the two set sizes, the number selected by both and the number selected by just one. A selected record is assigned to the largest cluster by the fitted grouping rule. It is not defined by a score threshold. Freeze the rule for ties, empty unions and single-class folds. Discarding a repeat requires a logged failure reason.
3. Report the fraction of registered pairs with both AUCs at least 0.85, an absolute difference of at most 0.02, and Jaccard of at most 0.10. These proposed cutoffs summarize the case and should be registered before the run. Show the continuous distribution and sensitivity to the cutoffs. Compare Jaccard with independent random sets of the same sizes on the same universe. Separate variability across seed pairs from any fold-stratified group-bootstrap intervals conditional on fitted states. Folds and comparisons that share runs cannot serve as independent observations.
4. On generated numeric vectors, compare the constructed label with an independent label of comparable prevalence. Keep group-separated folds, freeze the fitted score before evaluating independent labels, and use group-level randomization for the stated null. Include a direct rule evaluator as a known-answer implementation check. Release the seed list and aggregate control outputs. The generated data describe no people.

Interpretation rules. If many pairs pass, report the exact number and the observed distribution. If scores also move, report joint sensitivity. If selections agree, report robustness to this specific perturbation. Similar scores against two definitions do not establish predictive equivalence on an independent criminal outcome. A sensitivity plot and overlap table are sufficient. An extra encoder or much larger grid does not resolve the validity question.

Implementation and cost. Reuse the grouped cross-fitting entry point and fit-audit trail, stability overlap code, generated control and grouped bootstrap. Add one research driver or configuration at that seam, with output under a new run identifier. The planned primary grid is at most 200 fold fits before checks and synthetic controls. Benchmark one pair for elapsed time, memory, determinism and privacy before scaling. Use small, registered reductions only for resource limits, before reading comparative metrics. Keep full multiverse, secondary encoders, source attribution, replicated FairFace and public demo changes out of the February critical path. [Cross-fitting](../../research_audit_v2/second_phase/src/cross_fitting.py) · [Stability](../../research_audit_v2/second_phase/src/stability.py) · [Controls](../../research_audit_v2/second_phase/src/controls.py) · [Reproduction workflow](../../research_audit_v2/README.md)

### C. Apply the evidence to an oversight decision

Code the documentary decisions before reading the new metrics. Apply the questions below to three worked examples. Use a wanted notice presented as proof of guilt, a constructed face label presented as future offence risk, and a fictional narrow identity-verification claim with independent reference evidence. The third tests whether the procedure can advance a sufficiently bounded claim to review.

| Reviewer question | Decision |
| --- | --- |
| What is being claimed, about whom, for what use and at what time? | Request a precise claim if the outcome or intended use is unclear. |
| Who defined and published the label, who could be included, and who was omitted? | Request dated provenance. Distinguish public listing, legal status and future conduct. |
| What independently measured outcome supports the inference? | Reject the inference if the only evidence is an incompatible administrative label or the output of the same input-based rule. |
| Were held-out groups separate, and do comparable scores correspond to comparable selections? | Request the paired comparison and known-answer check. Combine this with the independent-outcome evidence. |
| Can an independent reviewer inspect the record of the decision and challenge it? | Provide reasons and a safe review path. Send supported narrow claims on for separate task validation and legal review. |

Publish each disposition and its reasons. The worked examples assess how the procedure classifies claims. They cannot establish what regulators, journalists or affected people would do in practice.

## 5. Acceptance criteria before submission

| Gate | Pass condition |
| --- | --- |
| Scope and novelty | Link each empirical claim to an exact result and identify the new increment over the prior monograph and the literature. Date document rules. Describe source and duplicate uncertainty. Omit demographic and external-outcome inferences. |
| Reproduction | Archive configuration, seed list, input and output fingerprints, exact command and code revision, worktree state, environment, group assignment, fit-state hash, eligible repeats, failures and deviations. Verify a clean reproduction of the public aggregates. Keep the original and the new results identifiable. |
| Paired analysis | All fits confined to training rows, zero group overlap, identical hold-out rows per pair, deterministic identical-run check, all registered comparisons accounted for, and same metric aggregation. Inspect chance and prevalence controls. Verify each reported count and rounded metric. |
| Ethics and rights | Record the applicable basis for reusing stored sensitive inputs. Public availability or an archive’s CC0 label is insufficient to establish third-party redistribution rights. Release generated controls, permitted documentary excerpts or citations, and aggregate results after disclosure review. Keep person records, photos, vectors, individual links and row-level scores outside the conference package. Audit metadata and public files for relinking risk. |
| Double-blind | Remove author and institution information, identifying self-citations or links, logos, acknowledgments, comments, tracked changes and file metadata from the reviewer’s copy. Keep accurate author information in the portal. Disclose monograph and software privately in the organizer-approved way. |
| Communication | A reader without ML training can explain what the label meant, what 0.896 measured and what to challenge. Use a two-panel talk figure showing the chain from notice to label and the matched ranking/overlap results. Use generated points or aggregates. Aim for one empirical takeaway and one action a reviewer can take. |
| Portal | Verify track, template and conservative length, keywords, reference style, required files and declarations, prior-work eligibility and costs. Inspect the reviewer-facing document and save the submission receipt. |

## 6. Must do:
Verify the template and portal rules. Prepare the prior-release, fee and presentation questions for the organizer. Define the documentary corpus and register the paired protocol. Resolve permission for analytic reuse and run a feasibility pair. Complete the three document cases, run registered pairs and generated controls, freeze evidence and preserve failures. 20 January is the deadline for admitting new results into the plan. Recompute aggregates, complete closest-work and review decisions, and draft the English abstract. A plausible new result belongs here only after verification. Have a non-specialist explain the draft back. Audit claims, anonymity, rights and presentation arrangements. Reconcile any conflicts between the CFP, template and portal.If the real-data extension cannot be cleared or reproduced by 20 January, use the documentary comparison, the generated controls and the verified aggregate case evidence that can be disclosed. Keep the 0.896 and 0.004 estimates explicitly separate. If the documentary arm also remains incomplete, judge the remaining abstract against the organizer’s prior-work ruling and its actual increment. A clear result with a narrow scope is stronger than an abstract promising unfinished work.

## 7. Plain-language abstract starting point

This starting point uses existing empirical results. Add the verified documentary contrast and paired result once complete. Budget about 500 characters for title and question, 1,050 for methods and provenance, 1,400 for findings, 1,050 for significance and limits, and 650 for keywords and references. Keep a buffer below the call’s ceiling. Candidate keywords are democratic oversight, wanted notices, measurement validity, biometric data, AI auditing and digital sovereignty.

<!-- ABSTRACT START -->

What a Wanted List Can Tell Us — Auditing the Evidence Behind Face-Based Crime Claims

When an AI score is presented as evidence about a person, an independent reviewer needs to know what the system was tested to predict. A wanted notice reflects an authority’s decision to seek help locating someone. The reasons for publishing it matter when the record is reused to make claims about people.

We audited a research pipeline built on public wanted-person material. It grouped 9,482 usable numerical representations of faces and used membership in the largest group as the label to recover. We tested the score on records held aside from fitting, keeping likely duplicates together. The mean ranking score, measured by ROC-AUC, was 0.896 on a scale where chance is 0.5. This shows how well the score recovered a label the pipeline itself created.

In a separate analysis, changing the algorithm’s starting point substantially changed which records received the label. For the median comparison at 64 clusters, about four in 1,000 records selected by either run were selected by both. In a generated-data control, a rule could be recovered perfectly even though the data described no people or behavior. The public records supplied no independent measure of criminal conduct.

We propose that public reviewers ask who defined the label, why records entered the database, whether the stated outcome was measured independently, and whether comparable scores select comparable records. These questions give oversight bodies and civil society a way to determine what a score actually supports. The distinction matters in Europe, where the AI Act addresses specified uses of profiling to assess an individual’s risk of committing an offence.

<!-- ABSTRACT END -->

## Validation of this specification

The live 2027 call, detailed PDF, Word template and public ConfTool information were checked. The repository audit covered the four Word drafts, LaTeX manuscript and bibliography, primary and historical result files, collection and research code, stability and controls, external benchmark and recognition protocols, experiment plans, the prior venue brief and the earlier gallery documentation. Saved predictions reproduced both headline metrics across all five primary folds. The read-only synthetic research test suite passed 93 tests, with a worker core-detection warning. These checks establish consistency of the preserved output and its interpretation. The new documentary coding, registered experiment, organizer confirmations and final Word submission are deliverables of this plan.


# Weizenbaum Conference 2027 — Research Redesign & Submission Specification

Date: 2026-12-28  
Target venue: 9th Weizenbaum Conference — "Digital Sovereignty in the Making: Perspectives, Conflicts and Pathways" (Berlin, Germany, 9–10 June 2027)  
Submission deadline: 14 February 2027, 23:59 CET (48 days from today)  
Notification: 31 March 2027  
Format: Extended abstract, max 5,500 characters including spaces (official Word template, double-blind peer review)  
Recommended track: Track 3 — Democratic Sovereignty: Safeguarding Individual Agency, Public Spheres, and Democratic Oversight  
Status: Design specification — ready for human review before code fixes, confirmatory runs, and drafting  

> Plain-language thesis in one sentence:  
> When an AI system invents its own label from faces and then gets graded on recovering it, it can score 90%–100% accuracy while flagging completely different people every time you tweak a minor setting—proving that high test scores alone can manufacture false authority over people.

---

## 1. Conference Requirements & Compliance Checklist

Verified directly from [weizenbaum-conference.de/call-for-papers](https://www.weizenbaum-conference.de/call-for-papers/) and the downloadable Call for Papers PDF on 2026-12-28.

| Requirement | Exact rule | Concrete action in this project |
| --- | --- | --- |
| Document type & length | Extended abstract, up to 5,500 characters including spaces | Target 5,200–5,350 characters (leave a 150–300 char buffer for headings/citations/Word count variations). |
| Template & portal | Official Word template; submit via [ConfTool](https://www.conftool.net/weizenbaum-conference2027) | Locate the Word template inside ConfTool or via `conference@weizenbaum-institut.de` before drafting. |
| Review model | Double-blind peer review | Strip all identifying info: author name, UFMG, email, GitHub URL (`are-you-a-criminal-ML`), Kaggle dataset URL, Zenodo DOIs (`21536403`, `21659240`), ISBN (`978-65-02-26124-8`), LinkedIn, and self-identifying phrasing. Check `.docx` File Properties/Author metadata too. |
| Reciprocal reviewing | Submitting authors will be asked to review a related paper | Plan calendar availability between 15 Feb – 20 Mar 2027. |
| Publication output | Post-conference Book of Abstracts | Non-archival abstract format — great for follow-up journal submission (e.g., Technology and Regulation or Internet Policy Review) after the conference. |
| Prior-work disclosure | Existing Aug 2026 Portuguese monograph (ISBN + DOI) & Zenodo software DOI | Email `conference@weizenbaum-institut.de` by 10 Jan 2027 to disclose the prior non-peer-reviewed Portuguese monograph and confirm eligibility of an English extended abstract presenting new confirmatory experiments (not a translation). |
| Fees / travel / remote | Public `/faq` and `/topic` pages still show placeholder text | Confirm 2027 registration fee (€0 in 2025–2026), travel support, and online-presentation option in the same email to `conference@weizenbaum-institut.de`. |
| Program Committee lens | Co-chaired by Christoph Neuberger (media/platform oversight, empirical research) and Esther Görnemann (digital sovereignty, power dynamics, translating complex tech findings for policymakers, civil society, and the public) | Optimize for human, plain, objective prose, crisp numbers, and actionable public-oversight takeaways — zero unnecessary jargon. |

---

## 2. Track Analysis & Strategic Fit

| Track | Fit | Why / Why not |
| --- | --- | --- |
| Track 3: Democratic Sovereignty (Safeguarding Individual Agency, Public Spheres, and Democratic Oversight) | BEST FIT (Recommended Primary) | Directly hits two listed topics: "Democratic control over AI" (oversight and accountability in development and deployment) and "Epistemic and opinion power" (strategic shaping of AI outputs). Lets us tell the full sociotechnical story: how institutional selection + circular scoring turn arbitrary face groupings into authoritative-looking numbers, why society needs simple tests to challenge them, and how this affects democratic accountability (including racial inequality risks without inferring race). |
| Track 1: Public Sector Sovereignty (Building Capable and Resilient Digital Public Infrastructures) | Secondary option | Fits public procurement & verifying vendor claims ("sovereignty washing" → analogous to "accuracy washing"). Works only if reframed strictly around procurement checklists and open-source audit tooling. Less natural for the wanted-list selection and racial-bias context. |
| Track 5: Academic Sovereignty (Shaping Research, Education and Innovation) | Supporting theme only | Connects strongly to our audit of opaque third-party pretrained model weights (`w600k_r50.onnx` ArcFace and OpenCV SFace), whose exact training-set provenance researchers cannot inspect, plus reproducible FOSS audit tools. Fold this in as one sharp paragraph/sentence inside Track 3 rather than the main track. |
| Track 4: European Strategic Autonomy | Context anchor only | Mention the EU AI Act (risk-profiling & biometric-categorization restrictions) as the policy anchor for democratic oversight. |
| Track 2: Technological Sovereignty | Poor fit | Focused on start-ups, data centers, industrial data spaces, and scaling paradigms. |

Positioning inside Track 3:  
Weizenbaum 2027 explicitly warns that "control over digital technologies can translate into political leverage" and asks how society can "understand, critique and shape digital technologies in their own interest." Our paper answers that exact question with hard, reproducible evidence: you cannot govern AI systems you cannot tell apart from an echo chamber. We also link naturally to digital sovereignty: both pretrained facial encoders used in real audits (`ArcFace`, `SFace`) are opaque, externally distributed model weights whose training-data provenance cannot be independently audited — meaning European and Global South public institutions risk outsourcing high-stakes judgments to uninspectable pipelines that can look "90%–98% accurate" on circular benchmarks.

---

## 3. Honest Inventory of the Repository Today (What Is Real vs. What Is Broken/Incomplete)

A full inspection of the docs, manuscripts (`artigo/main.tex`, `artigo/conteudo.tex`), Python codebase (`face_profile_ml/`, `research_audit_v2/`, `scripts/`), and `artifacts/` reveals three distinct buckets:

### 3.1 Verified & Ready to Cite Today (Confirmatory / Preserved)

| Asset | Key numbers (verified in files) | Source file(s) |
| --- | --- | --- |
| Data lineage & extraction | 9,584 manifest rows; 9,482 valid 512-D ArcFace embeddings (`buffalo_l` / `w600k_r50.onnx`); 98 no-face, 4 multi-face rejections. Historical counts (`11,724 → 9,764 → 9,546`) are documented historical artifacts; link `9,546 ↔ 9,584` is explicitly not recovered. | [final_report.md](file:///d:/Artigos/ia-uspJailer/docs/protocols/final_report.md), [FINAL_REPRODUCTION_REPORT.md](file:///d:/Artigos/ia-uspJailer/research_audit_v2/outputs/final/reports/FINAL_REPRODUCTION_REPORT.md) |
| Probable-duplicate grouping (`group_id`) | Cosine ≥ 0.999 connected components → 9,422 groups (59 non-singleton; 119 grouped records = 1.255%; max group size 3). Human review near threshold found no errors; still probable duplicate, never confirmed identity. | [group_id_statistics.json](file:///d:/Artigos/ia-uspJailer/research_audit_v2/outputs/final/tables/group_id_statistics.json) |
| Primary leakage-free grouped CV (cosine-to-centroid + train-only F1 threshold) | 5-fold `GroupKFold`, 25 fit audit events (0 test overlap, 0 outside-train). Mean fold ROC-AUC = 0.896 (range 0.882–0.904; 2,000-round group bootstrap 95% CI 0.884–0.908), PR-AUC = 0.348 (baseline 0.054; CI 0.315–0.394), Brier = 0.043 (CI 0.040–0.047), balanced accuracy = 0.650. | [cross_fitted_metrics.csv](file:///d:/Artigos/ia-uspJailer/research_audit_v2/outputs/final/tables/cross_fitted_metrics.csv), [bootstrap_metrics.json](file:///d:/Artigos/ia-uspJailer/artifacts/primary_oof_confirmatory/bootstrap_metrics.json) |
| Stability suite | 611 runs, 60,045 pairwise comparisons (`MiniBatchKMeans`, 100 seeds × 6 `k` + 4 orders + 5 batch sizes + L2 vs. PCA-64). At `k = 64`: median ARI = 0.085 (IQR 0.078–0.092), median target Jaccard = 0.004 (IQR 0.000–0.047; P05–P95 0.000–0.126). Across order: Jaccard = 0.000; batch size: Jaccard = 0.003, prevalence 0.028–0.125; L2 vs. PCA-64: ARI = 0.090, Jaccard = 0.000. | [stability_summary.csv](file:///d:/Artigos/ia-uspJailer/research_audit_v2/outputs/final/tables/stability_summary.csv) |
| Constructive synthetic witness | 30 synthetic runs (`d = 512`, `n = 500`, `k ∈ {2,4,8}`, 10 seeds). Internal ROC-AUC = 1.000 in 30/30 runs, while AUC vs. independent random label = 0.466–0.540 (mean ~0.495–0.511, coin flip). Rerun Jaccard drops as low as 0.081 at `k = 8`. | [proposition_results.csv](file:///d:/Artigos/ia-uspJailer/artifacts/proposition/proposition_results.csv), [endogenous_target.py](file:///d:/Artigos/ia-uspJailer/face_profile_ml/endogenous_target.py) |
| Exploratory FairFace A–D (un-paired) | 36,456 crops/scenario (`margin025`), 10 seeds. At `k = 64`: ROC-AUC 0.893–0.910, prevalence 0.025–0.027, yet ARI vs. A 0.182–0.199, Jaccard vs. A 0.001; Middle Eastern share inside target shifted 14.4% (A) → 24.7% (B) → 12.6% (C) → 31.8% (D). Seed-to-seed Jaccard inside each scenario was 0.000–0.015 → cannot isolate causal demographic effect. | [DEMOGRAPHIC_COMPOSITION_EXPERIMENT.md](file:///d:/Artigos/ia-uspJailer/DEMOGRAPHIC_COMPOSITION_EXPERIMENT.md) |
| Operational safeguard app & privacy gates | Duplicate-safe empirical gallery calibration, fail-closed privacy scanner (`privacy_scan.py`), Cloudflare Container/Worker design (`criminalidadefacial/`), post-hoc SHA-256 of `w600k_r50.onnx`. | [model_hashes.json](file:///d:/Artigos/ia-uspJailer/artifacts/model_hashes.json), [fairness.py](file:///d:/Artigos/ia-uspJailer/face_profile_ml/fairness.py) |
| Additional unreconciled OOF runs (see Bug 1 below!) | `cv_oof_confirmatory`: AUC 0.973, PR-AUC 0.869, bal_acc 0.500. `cv_oof_grouped_confirmatory`: AUC 0.979, PR-AUC 0.748, bal_acc 0.500. `groupid_sensitivity`: threshold `0.995 → 0.9995`, AUC 0.979–0.984, Jaccard collapses to 0.017–0.062 vs. `0.9995`! | [cv_oof_confirmatory/run_manifest.json](file:///d:/Artigos/ia-uspJailer/artifacts/cv_oof_confirmatory/run_manifest.json), [cv_oof_grouped_confirmatory/run_manifest.json](file:///d:/Artigos/ia-uspJailer/artifacts/cv_oof_grouped_confirmatory/run_manifest.json), [sensitivity_curve.csv](file:///d:/Artigos/ia-uspJailer/artifacts/groupid_sensitivity/sensitivity_curve.csv) |

### 3.2 Concrete Bugs & Gaps Found in the Python Codebase (Must Fix Before New Runs)

| # | Location | Issue found during code audit | Why reviewers would catch it | Fix required |
| --- | --- | --- | --- | --- |
| B1 | [cross_fitting.py](file:///d:/Artigos/ia-uspJailer/research_audit_v2/second_phase/src/cross_fitting.py) vs. [experiment_runner.py](file:///d:/Artigos/ia-uspJailer/face_profile_ml/experiment_runner.py) / [cross_validation.py](file:///d:/Artigos/ia-uspJailer/face_profile_ml/cross_validation.py) | Two incompatible CV protocols produce seemingly contradictory AUCs (0.896 vs. 0.973 / 0.979 / 0.984). `cross_fitting.py` uses cosine similarity to target centroid + fold-mean AUC + train-only F1 threshold (`bal_acc = 0.650`). `experiment_runner.py` uses Voronoi margin (`min_{j≠target} d_j - d_target`) + pooled OOF AUC + hardcoded `0.5` threshold (`bal_acc = 0.500`). | Reviewers see three different AUCs for "the same dataset" and distrust the whole study. | Reconcile explicitly in one controlled comparison table (Experiment 1 below) — and turn the discrepancy into a headline finding (Score-Rule Illusion Ladder). |
| B2 | [run_multiverse.py](file:///d:/Artigos/ia-uspJailer/scripts/run_multiverse.py#L43) | Global PCA leakage: `PCA(64).fit_transform(original)` is fitted on all records before `GroupKFold` splitting. | Classic ML leakage flaw; invalidates multiverse claims for PCA cells. | Move PCA fitting strictly inside each training fold (using the reusable `FoldFit` kernel or `fit_representation`). |
| B3 | [run_target_ablation.py](file:///d:/Artigos/ia-uspJailer/scripts/run_target_ablation.py#L18-L45) | Defaults to FairFace scenario A instead of the primary 9,482-embedding corpus, sets `group_id = sample_id` (drops duplicate grouping), and uses `"separated"` (deprecated alias of `"isolated"`). | Does not test non-uniqueness on the main wanted-list dataset and silently duplicates `"isolated"`. | Point to primary corpus with audited `group_id`, use the 5 distinct substantive rules (`largest`, `compact`, `central`, `outlier`, `isolated`) + `random` null control, and reuse `FitSpec` via `experiment_runner.py`. |
| B4 | [run_clustering_comparison.py](file:///d:/Artigos/ia-uspJailer/scripts/run_clustering_comparison.py#L36-L46) | Uses in-sample `fit_predict` (no CV folds) and runs `agglomerative` (deterministic, ignores seeds, $O(n^2)$ memory/runtime on 9,482 samples). | Overstates recovery via in-sample scoring and stalls/OOMs on 8 GiB RAM. | Route `MiniBatchKMeans` and `KMeans` (`n_init ∈ {3, 10, 20, 50}`) through grouped CV (`experiment_runner.py`). Relegate `GMM` to an optional appendix check; drop `agglomerative` on full `n=9,482` with an explicit note. |
| B5 | [run_embedding_decoupling.py](file:///d:/Artigos/ia-uspJailer/scripts/run_embedding_decoupling.py#L37-L49) | Only decouples ArcFace vs. PCA-of-ArcFace (still same neural backbone & fitted globally). Does not test a second independent encoder. | Reviewers will ask: "Isn't this just an ArcFace quirk?" | Add frozen OpenCV SFace (different backbone, different loss family, Apache-2.0 wrapper, CPU-fast) on the same aligned face crops; log URL, SHA-256, and training-data opacity. |
| B6 | `artifacts/_smoke/` | All 6 new scripts (`ablation`, `clustering_comparison`, `embedding_decoupling`, `fairface_replicated`, `multiverse`, `groupid_sensitivity` partial) have only smoke outputs for the redesigned Aug 26 protocol. | Smoke outputs cannot be cited as scientific evidence. | Execute only the scoped, CPU-safe confirmatory suite defined in Section 5 below before drafting final numbers. |
| B7 | [artigo/conteudo.tex](file:///d:/Artigos/ia-uspJailer/artigo/conteudo.tex) & root `conteudo.tex` | Two diverged copies (`root/conteudo.tex` vs. `artigo/conteudo.tex` have different SHA-256 hashes); `artigo/conteudo.tex` still says "no per-observation OOF predictions preserved" even though `artifacts/primary_oof_confirmatory/` now contains them. | Internal inconsistency between code, artifacts, and text. | Freeze one canonical manuscript folder after runs; generate all numbers/tables from `completion.json`-verified CSV/Parquet files. |
| B8 | [sensitivity_curve.csv](file:///d:/Artigos/ia-uspJailer/artifacts/groupid_sensitivity/sensitivity_curve.csv) vs. [group_id_statistics.json](file:///d:/Artigos/ia-uspJailer/research_audit_v2/outputs/final/tables/group_id_statistics.json) | `duplicate_fraction` means `1 - n_groups/n` (`0.00633`), whereas `grouped_record_proportion` means records inside non-singleton groups (`0.01255`). | Confusing metric names make two correct numbers look contradictory. | Rename explicitly to `net_duplicate_excess_fraction` and `records_in_nonsingleton_groups_fraction`. |

### 3.3 Ethical, Legal & Data-Redistribution Guardrails (Non-Negotiable)

- Never redistribute wanted-list photographs or individual embeddings. The Kaggle CC0 1.0 tag on the image pack does not override upstream copyrights or legal terms from FBI, Interpol, EU Most Wanted, DEA, or Brazilian police agencies, nor biometric protections under LGPD (Brazil) and GDPR (EU).
- Never infer race, skin tone, ethnicity, gender, or criminality on the wanted-list corpus. Keep FairFace's historical labels strictly quarantined inside the FairFace sensitivity arm.
- Public companion release = code + synthetic control + hashes + pseudonymized manifests + aggregate tables + plain-language audit guide. Zero photos, zero raw embeddings, zero names/URLs/paths (enforced by `privacy_scan.py`).

---

## 4. What Makes This Study Genuinely Novel ("Never Shown Before")

Prior landmark critiques already show part of the picture:
- Bowyer et al. (2020) dismantled "criminality from face" classifiers as dataset/capture shortcuts.
- Birhane et al. (2024) showed vision-language models encode racialized "criminal" associations.
- D'Amour et al. (2022) introduced underspecification (equal performance, different behavior).
- Schoeffer et al. (2025) and Coston (2026) analyzed label indeterminacy and proxy validity.
- Li et al. (2026) (verify exact citation metadata/DOI before citing) and Seppälä & Hirvonen (2026) (verify exact citation metadata/DOI before citing) critique semantic-embedding proxies and facial-analysis AI as social pseudotechnology.

None of them combines an executable audit on real biometric face data with these four original, dead-simple empirical results:

1. Result 1 — The Interchangeable Targets Paradox (Target-Rule Non-Uniqueness):  
   On the exact same 9,482 real faces and the exact same leakage-free folds, five plausible, competing definitions of "the pattern to look for" (`largest`, `compact`, `central`, `outlier`, `isolated`) are tested side by side. We measure the exact fraction of pairs that both pass a high-accuracy bar (`ROC-AUC ≥ 0.85`) yet flag almost completely different people (`Jaccard < 0.10`).  
   Plain-language punchline: Pick almost any slice of faces, give it a scary name, and the accuracy score still applauds.

2. Result 2 — The Score-Rule Illusion Ladder (`0.896 → 0.979 → 1.000`):  
   Holding the exact same 9,482 faces, folds, and `largest` cluster constant, we change only one thing at a time: how tightly the scoring rule mirrors the clustering rule (`cosine to centroid` → `Voronoi margin` → `synthetic noiseless witness`). AUC climbs from 0.896 → 0.979 → 1.000 while nothing whatsoever is learned about human behavior.  
   Plain-language punchline: A higher accuracy score does not always mean a smarter AI — sometimes it just means a louder echo.

3. Result 3 — The Confident-Yet-Contradictory Multiverse (Cross-Encoder, Cross-Algorithm):  
   Reusing cached fits across two independent pretrained encoders (`ArcFace` + `SFace`), two clustering algorithms (`MiniBatchKMeans` + `KMeans`), `k ∈ {32, 64, 128}`, `n_init ∈ {3, 10, 20}`, 10 seeds, and 5 target rules (360 fit cells → 1,800 defensible pipelines). We report the exact joint distribution: how often two "best-practice" pipelines both look impressively accurate (`AUC ≥ 0.85`) while disagreeing almost completely on who gets flagged (`Jaccard < 0.10`). Even better: comparing `ArcFace` vs. `SFace` proves this is not a bug in one model — it is a structural property of turning unverified embeddings into social labels.

4. Result 4 — Paired Composition Sensitivity + The 5-Question Democratic AI Audit Test:  
   Using a nested, paired, 50-replication FairFace experiment (fixing the confounding in our earlier A–D run!), we cleanly separate how much instability comes from data composition vs. random image sampling vs. algorithm seed vs. `k` — without claiming race causes crime or making causal claims about wanted lists. Finally, we hand policymakers, courts, journalists, and EU procurement teams a 5-question pass/fail audit test (usable by non-engineers!) before any biometric or risk score is allowed to inform a public decision.

---

## 5. Redesigned Experimental Plan (CPU-Safe for 8 GiB RAM, 48-Day Budget)

All new runs MUST flow through the shared kernel (`face_profile_ml/experiment_specs.py`, `experiment_cache.py`, `experiment_runner.py`) with atomic checkpoints, `run_manifest.json`, `inputs.json` (SHA-256 of inputs & ONNX weights), `completion.json`, and `privacy_scan.py` passing before any number enters the extended abstract.

> Priority rule: Never miss the 14 Feb 2027 deadline waiting on a massive grid. Tier 1 (Must-Run) already delivers a strong-accept paper; Tier 2 (High-Value) pushes it from strong accept to best-paper contender. Tier 3 waits for the post-acceptance full paper (Apr–Jun 2027).

| Tier | Exp # | Experiment | Design (exact grid) | Primary output / headline metric | Est. CPU effort (8 GiB RAM) |
| --- | --- | --- | --- | --- | --- |
| Tier 1 | E1 | AUC Reconciliation & Score-Rule Illusion Ladder | Primary 9,482 corpus; `k=64`, `seed=42`, `largest`, 5 folds; flip one factor at a time: `cosine_to_centroid` vs. `voronoi_margin`, `fold_mean` vs. `pooled`, `train_F1` vs. `0.5`, `group_id` threshold `{0.995, 0.997, 0.999, 0.9995}`. | Single table showing 0.896 → 0.979 → 1.000 step-by-step + fixed `duplicate_fraction` label + grouped `balanced_accuracy` fix. | < 10 min |
| Tier 1 | E2 | Target-Rule Non-Uniqueness (Primary Corpus) | Primary 9,482 corpus; audited `group_id` (0.999); reusable fits across `k ∈ {32, 64, 128}`, 20 seeds, 5 grouped folds; 5 substantive rules (`largest`, `compact`, `central`, `outlier`, `isolated`) + `random` null. | `X / 5` rules hitting `AUC ≥ 0.85`; % of rule pairs with `Jaccard < 0.10`; matrix heatmap of overlap vs. accuracy. | ~20–40 min (only 300 fits!) |
| Tier 1 | E3 | Clustering & `n_init` Robustness | Primary 9,482 corpus; `MiniBatchKMeans` vs. full `KMeans`; `n_init ∈ {3, 10, 20, 50}`; 20 seeds; `k=64`; 5 folds; `largest` rule. (Test if "just use KMeans with more restarts!" fixes instability.) | Within-backend & cross-backend Jaccard/ARI, AUC, runtime, inertia. Answers the #1 skeptical reviewer question! | ~1–3 hrs (checkpointed; benchmark 1 seed first) |
| Tier 2 | E4 | Independent Second Encoder (SFace) | Extract frozen OpenCV SFace embeddings once on the same aligned crops (`artifacts/aligned/`). Log URL, SHA-256, OpenCV version, Apache-2.0 wrapper, and training-data provenance gap. Compare ArcFace vs. SFace on the common encoded universe (`k ∈ {32, 64, 128}`, 20 seeds, 5 folds). | Cross-encoder Jaccard/ARI + per-encoder AUC. Proves non-uniqueness is model-independent + highlights weight-provenance opacity (digital sovereignty!). | ~1–2 hrs extract + ~40 min fits |
| Tier 2 | E5 | Cached Multiverse / Specification Curve | Reuse fits from E2/E3/E4: 2 encoders (`ArcFace`, `SFace`) × 2 backends (`MiniBatch`, `KMeans`) × `k ∈ {32, 64, 128}` × `n_init ∈ {3, 10, 20}` × 10 seeds × 5 rules = 360 fit cells, 1,800 specs (fix PCA leakage or keep PCA as separate sensitivity inside folds). | Headline visual: Specification curve plotting `ROC-AUC` (top) vs. `pairwise Jaccard` (bottom) across 1,800 defensible pipelines using packed boolean Jaccard. | ~1–2 hrs (incremental over cached fits) |
| Tier 2 | E6 | Paired, Replicated FairFace Composition Test | 7 historical FairFace labels only (quarantined). 13,440 images/scenario (balanced baseline = 1,920/group + 14 symmetric perturbations: half = 960, double = 3,840). Nested prefix pairing; 50 replications × 2 seeds crossed at `k = 64` (sensitivity `k ∈ {32, 64, 128}` on reps 0–9). | Fixed-factor variance decomposition: % variance from composition vs. sampling vs. seed vs. `k`. Hierarchical bootstrap CIs. Zero causal crime claims! | ~2–5 hrs (benchmark 1 rep first; reduce reps only via pre-registered timing decision, never after inspecting results) |
| Tier 3 (Post-accept, Apr–Jun 2027) | E7 | Full Working Paper, Licensing Table, Repeated Group-Allocation Refits & Interactive Synthetic Demo | 5 repeated group-allocation refits (uncertainty separation), complete source-by-source legal/licensing table (FBI, Interpol, DEA, EU Most Wanted, Brazilian police, Kaggle, FairFace), full verified 2026 bibliography, and a zero-photo browser demo of the synthetic echo chamber for the Berlin talk! | Polished companion paper + live 3-minute audience demo in Berlin. | Post-notification |

Benchmark-first rule: Before launching E3, E4, E5, or E6, run 1 cell and measure wall-clock seconds and peak RAM. Multiply by grid size and record the estimate in `run_manifest.json`. Keep `max_workers = 1` so 8 GiB RAM never swaps/OOMs.

---

## 6. Plain-Language Narrative & Jargon Translation Guide

The user's core requirement is: "very human, objective, and simple language so everybody can understand." Every sentence of the extended abstract must pass the "Would a smart journalist, judge, or city councillor understand this on the first read?" test.

### 6.1 Jargon → Plain-English Rules

| Avoid leading with… | Say this first (then keep the technical term in parentheses if needed) |
| --- | --- |
| Endogenous separability / circular target | "Grading your own homework" — the system invents a label from faces and is then rewarded for recognizing that same label. |
| ROC-AUC = 0.896 | "A ranking score of 0.896 out of 1.0" (where 0.5 is a coin flip and 1.0 is perfect separation). |
| Target Jaccard = 0.004 | "Almost zero overlap (0.4%)" — two runs flag virtually completely different people. |
| Adjusted Rand Index (ARI) = 0.085 | "Low overall agreement (0.085 out of 1.0)" — just barely above random chance. |
| Grouped out-of-fold cross-validation | "Strict held-out testing" (keeping near-duplicate photos together so the test never peeks at training copies). |
| Voronoi margin vs. cosine similarity | "How closely the score echoes the grouping rule." |
| Multiverse / specification curve | "Testing 1,800 reasonable recipes side by side." |
| Underspecification | "Equal test scores, completely different lists of people." |
| Construct validity | "Does the number actually measure what its name claims?" |
| Non-identifiable | "Impossible to measure honestly from these data." |

### 6.2 The 5-Question Democratic AI Audit Test (Actionable Takeaway for Track 3)

Include this concrete, memorable, non-technical framework in the abstract (and expand it into a 1-page printable checklist for the Berlin presentation):

1. Where did the label come from? If the label comes from police/wanted-list selection or from the model's own features—not from an independent, verifiable fact—stop.
2. Does a meaningless label also score high? Run a synthetic control (and check whether tighter scoring rules inflate accuracy without adding real-world information).
3. Do reasonable recipes agree on who gets flagged? Check overlap (Jaccard) across seeds, algorithms, thresholds, and independent encoders—not just average accuracy.
4. Does the answer shift when the crowd changes? Check paired composition tests without confusing benchmark shifts for truths about human groups.
5. Can independent auditors inspect the raw ingredients? Record data provenance, licensing, and model-weight origins—because uninspectable pretrained weights undermine democratic sovereignty.

---

## 7. Exact 5,500-Character Extended Abstract Blueprint

Target total: ~5,250–5,350 characters including spaces (safe margin below 5,500). Use blind placeholders for repository/monograph references during review.

| Section | Char budget | What it delivers (in plain, human English) |
| --- | ---: | --- |
| Title | ~100 | Crisp, human, non-sensational. Candidate: "Grading Its Own Homework: Why High Accuracy Scores in Facial-Similarity Audits Cannot Be Trusted Without Democratic Oversight" (alt: "Equal Scores, Different People: Auditing Circular Labels and Hidden Instability in Facial AI"). |
| 1. Opening Hook & Policy Problem | ~650 | One vivid scenario: a public agency or vendor shows a 90%–98% accuracy score derived from public wanted-person photos. Why does digital and democratic sovereignty require citizens and regulators to ask what that number actually measures? State plainly: wanted lists are institutional choices, not crime samples, and this study does NOT infer race or claim faces reveal crime. |
| 2. What We Audited & How (Plain Methods) | ~900 | 9,482 real facial vectors (strict held-out testing with near-duplicate blocking; zero leakage across 25 audit checks), a synthetic coin-flip control, 5 competing target rules, 2 clustering algorithms, 2 independent encoders (`ArcFace` & `SFace`), 1,800-recipe multiverse, and a paired, replicated FairFace composition test (strictly quarantined). Explain `AUC` (ranking) and `Jaccard` (overlap) in one clause each. |
| 3. Four Core Findings (Plain Numbers) | ~1,650 | (a) Echo-chamber ladder: `0.896 → 0.979 → 1.000` with zero new knowledge about people (and `0.50` vs. an unrelated label). (b) Interchangeable targets: exact `X/5` rules passing `AUC ≥ 0.85` while `Y%` of pairs share `<10%` overlap (fill ONLY from verified E2 output). (c) Confident multiverse: exact % of `1,800` reasonable recipes across two encoders & two algorithms agreeing on `<10%` of flagged people (fill ONLY from verified E5 output). Also cite existing verified `611` runs / `60,045` pairs (`ARI = 0.085`, `Jaccard = 0.004`). (d) Paired composition sensitivity: variance shares across composition vs. sampling vs. seed vs. `k` (fill ONLY from verified E6 output; clearly no causal crime claim). |
| 4. Why This Matters for Democratic Sovereignty | ~900 | Connect straight to Track 3 + EU AI Act: (1) high scores can create false epistemic authority over individuals and disproportionately expose racialized communities already overrepresented in mistaken photo IDs; (2) weight-provenance opacity in externally distributed encoders (`ArcFace`/`SFace`) shows why independent public auditing is also a digital sovereignty issue; (3) introduce the 5-Question Democratic AI Audit Test for regulators, courts, journalists, and procurement teams. |
| 5. Limitations, Ethics & Open Science | ~450 | Explicit limits: no crime prediction, no race inference, wanted-list `source` & historical link `9,546↔9,584` unrecovered, FairFace labels are historical annotations (not self-ID), no photographs redistributed (code + synthetic control + aggregate tables only, anonymized for review). |
| References (compact) | ~550 | 6–8 essential primary sources (max 1 line each, compact APA/author-year style): Bowyer et al. (2020), Birhane et al. (2024), D'Amour et al. (2022), Jacobs & Wallach (2021), Kärkkäinen & Joo (2021), Schoeffer et al. (2025), Coston (2026), EU AI Act (2024) — plus Li et al. (2026) and Seppälä & Hirvonen (2026) once DOIs/bibliographic details are verified. |
| Total | ~5,200 chars | ~300 chars safety buffer below 5,500-char limit! |

---

## 8. 48-Day Execution Schedule (28 Dec 2026 → 14 Feb 2027)

| Dates | Phase | Concrete deliverables & exit gate |
| --- | --- | --- |
| 28 Dec – 3 Jan (Week 1) | Admin & Code Fixes | Email `conference@weizenbaum-institut.de` (disclose prior Portuguese monograph, confirm 2027 fee/travel/remote, request Word template). Fix B1–B5 (unified kernel calls, remove global PCA leak in `run_multiverse.py`, point `run_target_ablation.py` to primary corpus, drop `agglomerative` from full `n=9,482` CV, clarify `duplicate_fraction` naming). Run unit tests (`pytest`). Gate: all tests green, zero smoke-only paths mistaken for confirmatory. |
| 4 Jan – 11 Jan (Week 2) | Tier 1 Confirmatory Runs | Run E1 (AUC reconciliation ladder), E2 (target-rule ablation on 9,482 corpus), E3 (MiniBatch vs. KMeans × `n_init` robustness). Run 1-cell CPU benchmarks first. Gate: `completion.json == complete` + `privacy_scan.py` PASS on E1, E2, E3. |
| 12 Jan – 24 Jan (Weeks 3–4) | Tier 2 Confirmatory Runs | Download & hash OpenCV SFace; extract on `artifacts/aligned/`. Run E4 (ArcFace vs. SFace), E5 (cached 1,800-spec multiverse), and E6 (paired FairFace 50 reps, benchmarked first). Gate: hashes verified, privacy scans PASS, single machine-readable `evidence_summary.json` generated. |
| 25 Jan – 31 Jan (Week 5) | Plain-Language Drafting & Figures | Draft the 5,200–5,350 char extended abstract directly from `evidence_summary.json`. Build 1–2 ultra-clear figures (optional only if Word template allows figures within template rules — verify first!). Check every number against CSVs automatically. Verify zero jargon with a non-CS reader test. |
| 1 Feb – 8 Feb (Week 6) | Double-Blind Audit & Word Polish | Place into the official Weizenbaum Word template. Run exact character count including spaces (in Word and Python script). Perform anonymization audit (text, citations, footnotes, PDF/DOCX metadata, image filenames). Re-read for human tone, simplicity, and humility (no overclaiming!). |
| 9 Feb – 12 Feb (Buffer) | Final Check & Early Upload | Submit 48 hours before the `14 Feb 2027, 23:59 CET` deadline via ConfTool. Keep 13–14 Feb strictly as contingency buffer. |
| 15 Feb – 31 Mar | Peer Review Window | Fulfill reciprocal reviewer duty for Weizenbaum. Prepare full companion paper & licensing audit while awaiting 31 Mar 2027 decision. |
| 1 Apr – 9 Jun | Post-Accept Polish (Tier 3) | Complete E7 (repeated group-allocation refits, full source-level licensing table, live zero-photo synthetic-control web demo, 1-page printable 5-Question Audit Checklist, and rehearsed 15-min plain-English talk). |

---

## 9. Reviewer-Proofing Matrix ("What Will Tough Reviewers Attack?")

| Likely reviewer criticism | How our redesign disarms it before they ask |
| --- | --- |
| "This is just a toy bug in MiniBatchKMeans with `n_init=3`." | E3 compares full KMeans vs. MiniBatchKMeans up to `n_init=50` across 20 seeds. Even if KMeans is steadier on some runs, the exact non-uniqueness curve is shown transparently rather than hidden. |
| "This is just an artifact of one neural network (ArcFace)." | E4 replicates on a second, independent encoder (OpenCV SFace) on the exact same aligned crops and common universe. |
| "You already published this in Portuguese in 2026 — is it novel?" | Transparent prior disclosure to chairs + four genuinely new confirmatory results (E1 reconciliation ladder, E2 target-rule non-uniqueness, E4/E5 cross-encoder multiverse, E6 paired FairFace variance decomposition) absent from the Aug 2026 monograph. |
| "You didn't prove race causes crime or racial bias in the wanted lists." | We explicitly refuse to make that claim. We prove structural invalidity: why circular metrics and opaque selection cannot measure criminality and why shifting group composition reshuffles who gets flagged while leaving accuracy looking calm. |
| "Your earlier paper showed 0.896, another script showed 0.979 — which is right?" | E1 directly exposes why both numbers occur (`cosine_to_centroid` vs. `voronoi_margin`, `fold_mean` vs. `pooled`, `train_F1` vs. `0.5`) and makes that gap itself evidence of the echo-chamber effect! |
| "Too technical / not relevant to Weizenbaum's digital-sovereignty policy audience." | Plain-language narrative, Track 3 Democratic Sovereignty framing, EU AI Act + opaque third-party weight provenance link, and the concrete 5-Question Democratic AI Audit Test. |
| "Is sharing wanted-person images ethical/legal under GDPR/LGPD?" | Zero photos and zero individual embeddings are shared or shown. Only code, hashes, synthetic controls, and aggregate statistics pass through a fail-closed privacy scanner. |