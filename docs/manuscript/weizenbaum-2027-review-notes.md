# Weizenbaum 2027 internal review record

## Scope and evidence decisions

The deliverable is an English extended abstract for Track 3, Democratic Sovereignty. The public call governs the length, so the build counts all visible manuscript text, including the title, keywords, references and paragraph breaks, against 5,500 characters. The venue's Word template governs typography and page geometry. Author and affiliation fields are omitted in the reviewer copy.

The specification contains two experimental plans. Use the plan in its first half because it specifies a bounded submission, an explicit evidence gate and a fallback. The later encoder, multiverse and composition grids answer separate robustness questions. A second encoder would leave the absence of an independent outcome unresolved. Earlier smoke outputs and incompatible ranking estimates are ineligible for the submission.

The comparative cases are purposive. The documentary evidence supports claims about how these three programs describe their rules, without identifying which program supplied individual records in the numerical corpus. The recorded 0.999 near-duplicate grouping is an approximation. Potential residual duplication, incomplete source lineage and single-corpus scope constrain external validity.

The preserved real-data evaluations address two different questions. A grouped holdout estimates recovery of a fold-specific label defined from the face vectors. The separate seed analysis compares selected sets and cannot establish the frequency of simultaneous high AUC and low overlap on held-out records. Fresh fitting on the stored biometric representations requires a documented basis for reuse. The generated-data experiment is an illustration under controlled conditions, with no estimate of how frequently the mechanism occurs in the audited corpus. The control and seed comparisons are descriptive and supply no independent sample of people for inference.

## Worked dispositions

These hypothetical cases fix the review decisions independently of the generated results. They exercise the proposed review procedure and do not measure its practical effectiveness.

| Claim under review | Disposition | Reason and evidence to request |
| --- | --- | --- |
| A published wanted notice proves the person committed the stated offense. | Reject the inference. | A notice communicates an authority's request and may concern prosecution or execution of a sentence. Ask for the dated issuing decision and an independently verifiable judicial record appropriate to the precise claim. |
| High held-out recovery of a face cluster demonstrates future offending risk. | Reject the inference. | Cluster membership is defined from the same face features used in the score. Holdouts help test reproducibility of that relationship. Validation of the proposed outcome would require independent ascertainment, a defined time horizon and population, and separate legal and ethical review. |
| A fictional one-to-one verifier matches an enrolled participant during an authorized identity check against independently confirmed identities. | Advance to task-specific validation and legal review. | Confirm the enrollment and reference procedure, operating threshold, false-match and false-nonmatch rates in the intended population, and safeguards. Record the review decision and provide a way to contest it. |

## Closest work and originality

The targeted source check covered face-based criminality claims, proxy validity, model stability, police watchlist governance and digital sovereignty. The contribution is a worked combination of published notice rules, empirical checks and claim-specific dispositions. The search supports no priority claim.

| Source | What it establishes and how this study differs |
| --- | --- |
| [Bowyer et al. 2020](https://doi.org/10.1109/TTS.2020.3032321) | Diagnoses experimental design and dataset-origin shortcuts in face-based criminality claims. This case examines the additional issue of labels that a pipeline defines from its own face representation. |
| [Jacobs and Wallach 2021](https://doi.org/10.1145/3442188.3445901) and [Guerdan et al. 2023](https://arxiv.org/abs/2302.06503) | Develop measurement and proxy-validity frameworks. This study applies those concerns to the separate decisions of public-list publishers and the designers of a numerical label. |
| [D’Amour et al. 2022](https://jmlr.org/papers/v23/20-1335.html) | Shows that similar test scores can conceal materially different model behavior. The generated control here compares selections on identical held-out records where each rule defines its own label. |
| [Radiya-Dixit and Neff 2023](https://doi.org/10.1145/3593013.3594084) | Audits police facial identification, including watchlist governance. The current audit addresses evidentiary claims about guilt or future conduct. |
| [Coston 2026](https://doi.org/10.1145/3805689.3812310) | Tests whether a predictor favors its intended outcome over an impermissible proxy when relevant outcomes are available. The absence of the intended outcome here motivates a narrower known-answer demonstration. |
| [Seppälä and Hirvonen 2026](https://doi.org/10.1007/s13194-026-00732-1) | Examines facial analysis AI as social pseudotechnology and discusses evidence for claimed operating principles. The current case connects that validity concern to an independent review decision and compares published notice rules. |

Authority and contestability motivate the Track 3 connection. [Pohle and Thiel 2020](https://doi.org/10.14763/2020.4.1532) treats sovereignty as a contested claim about control. [Article 5(1)(d) of Regulation (EU) 2024/1689](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) concerns specified individual criminal-offense risk assessments based solely on profiling or personality traits and characteristics. It also provides for AI support of an already fact-based human assessment under its stated conditions. The abstract uses the provision as policy context.

## Reproduction and release checks

The [protocol](weizenbaum-2027-generated-protocol.md) fixes the local experiment and its eligibility criteria. Run `python -m research_audit_v2.second_phase.weizenbaum_generated <new-output-directory>` with the repository's research environment. The runner limits numerical computation to one thread and scans the public aggregate tree. The feasibility pair used 1.36 seconds and about 195 MiB peak working set. A second process reproduced the scientific JSON byte for byte. The [aggregate evidence](../../artifacts/weizenbaum_2027_generated/evidence.json) and neighbouring run manifest retain the comparison, control and archive-replay results.

| Manuscript claim | Verification in the aggregate evidence |
| --- | --- |
| 9,482 usable vectors, five folds, mean AUC 0.896, range 0.882–0.904 | `archive_replay.grouped_test` gives 9,482 records, 9,422 probable groups, five folds, mean 0.8961697 and range 0.8816914–0.9041699. |
| About four in 1,000 selected records in the median archived pair | `archive_replay.separate_seed_stability` gives 4,950 pairs from 100 runs, with median Jaccard 0.0038735. |
| Both mean AUCs above 0.98 in all 20 generated pairs, shared share at most 4.2% | All 20 registered pairs were eligible. The lower of the two AUC minima is 0.9832659, and the maximum Jaccard is 0.0412371. These are descriptive results for one generated fixture. |
| A fixed score averages 0.500 against 499 random label sets | `group_randomization_and_known_answer` gives a mean of 0.4996940 over the 499 group-level randomizations. |

Build the review document with `python scripts/build_weizenbaum_abstract.py` using a Python environment with `python-docx`. The builder uses the supplied template's A4 layout and typography, adds a page-number field, clears identity-bearing template properties and checks the saved text and package. The template SHA-256 is `4f83c05fdba91d08ebc8e29a3e3836ee61b39801a29ddb6d45502adde1bec4c7`. The abstract has 5,392 characters by the conservative count, equivalent to 5,354 in Word's character count including spaces. Both pages were rendered in Microsoft Word and inspected. All 37 focused tests passed. The broader run returned 171 passes and one local HTTP connection abort. The affected HTTP test passed on a standalone rerun.

Specialised agents independently checked venue rules and official notice documents, ran and reproduced the experiment, and reviewed the draft for scope and clarity. Local computation used the repository's installed clustering implementation. A separate local language-model runtime was unavailable. Public evidence and exact manuscript figures remain potentially discoverable from third-party searches, so any organizer-specific anonymity standard still needs confirmation through the submission process.
