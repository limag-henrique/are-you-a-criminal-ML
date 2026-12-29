# Evidence Ledger: Weizenbaum Conference 2027 Submission

Date: 2026-12-28
Track: Track 3 — Democratic Sovereignty: Safeguarding Individual Agency, Public Spheres, and Democratic Oversight
Venue: 9th Weizenbaum Conference, Berlin, 9–10 June 2027 (extended abstract deadline: 14 February 2027, 23:59 CET)

---

## 1. Documentary Comparison of Three Wanted-Notice Programs

*Method note: Single-author documentary coding completed against current public official descriptions retrieved on 2026-12-28. These codes document stated institutional criteria, legal statuses, and publication rules—not how frequently authorities apply each rule, nor the composition of any scraped or aggregated image corpus.*

| Dimension | Brazil — Lista dos Procurados / Captura (SUSP) | EU — EU Most Wanted (ENFAST / Europol) | INTERPOL — Red Notices |
| --- | --- | --- | --- |
| Primary source | Portaria MJSP nº 570, de 21 de dezembro de 2023 (Ministério da Justiça e Segurança Pública); `https://bibliotecadigital.mj.gov.br/handle/1/12052?locale=pt_BR` | Europol program description (`https://www.europol.europa.eu/how-we-work/eu-most-wanted`) & ENFAST portal (`https://www.eumostwanted.eu/`) | INTERPOL Red Notice page (`https://www.interpol.int/How-we-work/Notices/Red-Notices`) |
| Retrieval date | 2026-12-28 | 2026-12-28 | 2026-12-28 |
| Language | Portuguese | English | English |
| Decision-maker | Federal Ministry of Justice and Public Security (MJSP) sets framework; state and Federal District public security secretariats nominate candidates (ordinarily up to 8 per federative unit) | National FAST units of EU Member States select, upload, update, and remove their own profiles; Europol hosts infrastructure | Requesting member country (or international tribunal) requests notice; INTERPOL screens compliance; member countries decide domestic arrest effect |
| Legal statuses named | Individuals with outstanding judicial arrest warrants whose capture is deemed strategic | People **suspected/charged** or **convicted** of serious crimes or terrorism, typically backed by an active European Arrest Warrant (EAW) or equivalent | Fugitives wanted **for prosecution** or **to serve a sentence**, based on a valid national arrest warrant or court order |
| Legal effect clarified | Administrative prioritization list for national publicity and tip collection—not a judicial verdict of guilt | Public appeal for tips routed to the responsible national FAST team—not a determination of guilt | **Explicitly not an international arrest warrant**; INTERPOL cannot compel member countries to arrest |
| Stated inclusion criteria | Technical risk matrix: crime gravity/nature, ties to organized crime, multiple pending arrest warrants, interstate or cross-border activity | Serious crimes or terrorism, organized-crime leadership, cross-border mobility; concise high-impact national selection | Serious ordinary-law crimes; must comply with Article 3 neutrality (prohibits political, military, religious, or racial interventions) |
| Public visibility / omissions | Published subset only (capped per state); excludes non-nominated warrants | Curated, rotating high-profile subset only; omits non-selected national warrants | **Most Red Notices are non-public** (restricted to law enforcement); public extracts appear only if the requesting country asks for public help or cites a public-safety threat |
| Removal / updates | Periodic updates (capture, death, judicial revocation of warrant) | Managed and removed by national FAST teams upon arrest, warrant change, or priority rotation | Managed/withdrawn according to underlying warrant and data-processing rules (exact public-list rotation cadence not fully specified on overview page) |
| Key unknowns for any external corpus | Historical amendments, actual nomination discretion, exact match between published list and any third-party archive | Member-state selection thresholds and historical takedown dates | Share of notices made public vs. restricted; country-level submission rates; historical edits |

**Takeaway for reviewers:** Every public wanted-notice program is a **selective, policy-driven, multi-status administrative product**, combining different legal statuses (charged vs. convicted), discretionary prioritization quotas, and non-public omissions. Treating public wanted-person photos as a ground-truth sample of "criminality" or "future risk" commits a foundational measurement error before any model is trained.

---

## 2. Worked Oversight-Decision Examples (3 Cases)

Applying the five-question review protocol to concrete claims:

| Case | Claim presented | Q1: Precise claim/use? | Q2: Label provenance & omissions? | Q3: Independent outcome? | Q4: Split integrity & ranking-vs-selection check? | Q5: Contestable record? | Disposition & reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **1. Public wanted notice as proof of guilt or dangerousness** | "Presence in a public wanted-notice dataset labels this person as a confirmed criminal." | Fails / ambiguous (conflates administrative listing with legal adjudication) | Fails (programs mix charged and convicted statuses, omit non-public notices, apply discretionary quotas) | Fails (no adjudication outcome; relies on administrative publication itself) | N/A | Requires appeal/correction channel | **Reject inference.** Administrative notice status is not a conviction or general criminality label. |
| **2. Face-cluster score as offence-risk prediction** | "Our face-embedding model achieves ROC-AUC 0.896 (or 0.979–0.991) predicting high-risk profiles." | Fails if marketed as future offence risk | Fails (label is largest unsupervised cluster defined from the same face vectors) | Fails (no independent conduct outcome; frozen canonical scores match random group labels at mean AUC 0.498) | Fails (paired order swap hits AUC 0.991 while Jaccard = 0.009; Voronoi margin hits raw AUC 1.000 by definition) | Fails without documented data rights, model-weight provenance, and decision logs | **Reject inference.** High internal ranking reflects self-defined geometry, not real-world criminal risk. Note policy relevance under EU AI Act Art. 5(1)(d). |
| **3. Bounded identity-verification claim (hypothetical)** | "Does this submitted passport photo match the single enrolled reference image for this specific account, under human review?" | Passes (narrow, specific, time-bounded verification task) | Passes if enrolment identity document & consent basis are logged | Passes if evaluated against verified independent ground-truth identity pairs, error rates reported by subgroup | Requires duplicate-safe splits, locked score definitions, false-match/false-non-match tradeoffs | Requires human override, audit log, and redress route | **Advance to separate task validation and legal review.** Narrow claim is testable; still requires operational accuracy, fairness, and proportionality checks (not automatic approval). |

---

## 3. Closest-Work Literature & Regulatory Check (Verified 2026-12-28)

| Citation (Chicago author-date) | Verified details | Relation / distinction vs. this study |
| --- | --- | --- |
| Bowyer et al. (2020) | *IEEE Trans. Technol. Soc.* 1 (4): 175–183. DOI: `10.1109/TTS.2020.3032321` | Established dataset-origin shortcuts in criminality-from-face studies; does not compare wanted-notice governance rules or pair ranking with selection overlap. |
| Coston (2026) | arXiv:2601.17146 ("Falsifying Discriminant Validity of Predictive Algorithms") | Formalizes statistical falsification of discriminant validity on proxy outcomes; our study provides an executable, non-specialist audit combining documentary rules and selection instability. |
| D’Amour et al. (2022) | *JMLR* 23 (226): 1–61 | Defines underspecification (equal validation metrics, divergent behavior); we apply same-record ranking-vs-selection auditing to endogenous biometric-proxy pipelines. |
| European Union (2024) | Regulation (EU) 2024/1689 (EU AI Act), Art. 5(1)(d); prohibition applicable from 2 February 2025 | Prohibits AI risk assessments predicting offences based solely on profiling or personality traits, with a narrow exception supporting fact-based human assessments. Policy context, not a substitute for empirical validation. |
| Guerdan et al. (2023) | *FAccT ’23*, DOI: `10.1145/3593013.3594036` | Causal framework for proxy labels in human-algorithm decision-making; motivates distinguishing administrative listing from conduct outcomes. |
| Jacobs and Wallach (2021) | *FAccT ’21*, 375–385. DOI: `10.1145/3442188.3445901` | Imports construct validity and reliability from social science to algorithmic fairness. |
| Li et al. (2026) | *ACL 2026*, Vol. 1: 22892–22910. DOI: `10.18653/v1/2026.acl-long.1048` | Shows semantic embeddings should not be presumed valid social proxies without explicit construct validation. |
| Pohle and Thiel (2020) | *Internet Policy Review* 9 (4): 1–19. DOI: `10.14763/2020.4.1532` | Grounds the concept of digital sovereignty used to frame democratic oversight. |
| Radiya-Dixit and Neff (2023) | *FAccT ’23*, 1334–1346. DOI: `10.1145/3593013.3594084` | Sociotechnical audit of police facial recognition and watchlist governance. |
| Seppälä and Hirvonen (2026) | *Eur. J. Philos. Sci.* 16 (2). DOI: `10.1007/s13194-026-00732-1` | Frames unreliable facial-analysis AI as "social pseudotechnology." |

---

## 4. Exact Verified Quantitative Evidence Summary

*All numbers below are generated from reproducible scripts without exposing individual records, photos, or embeddings.*

- **Archival corpus & lineage** (`research_audit_v2/outputs/final/tables/data_lineage.csv`, `group_id_statistics.json`):
  - `9,584` current manifest entries; `9,482` usable 512-D L2-normalized face vectors (`102` dropped: 98 no-face, 4 multi-face); `9,422` probable-duplicate groups at cosine ≥ `0.999` (`59` non-singleton groups, `119` grouped records = `1.255%`, max size `3`). Earlier preserved counts (`11,724 → 9,764 → 9,546`) are historical; the `9,546 ↔ 9,584` link is unresolved.
- **Primary grouped CV (archival, cosine-to-centroid score)** (`artifacts/primary_oof_confirmatory/`):
  - 5-fold `GroupKFold`, `k = 64`, 25 train-only fit audit events, `0` group overlap.
  - Mean fold ROC-AUC = **`0.896`** (range `0.882–0.904`; conditional within-fold group-bootstrap 95% CI `[0.884, 0.908]`).
  - Mean fold PR-AUC = **`0.348`** vs. mean prevalence **`0.054`** (CI `[0.315, 0.394]`).
  - Mean fold Brier = **`0.043`** (CI `[0.040, 0.047]`); mean balanced accuracy = **`0.650`**.
- **Score-rule tautology check (archival, Voronoi margin)** (`artifacts/cv_oof_grouped_confirmatory/`):
  - Raw Euclidean Voronoi margin reproduces `y_true == 1` with **100.000%** exactness (`score_raw > 0 ⟺ y_true == 1`), giving per-fold raw ROC-AUC = **`1.000`**.
  - Pooled calibrated ROC-AUC drops to **`0.979`** (and **`0.973`** ungrouped) only because fold-specific logistic calibrators rescale probabilities differently (`prob_max = 0.177`; `0` rows ≥ `0.5`, balanced accuracy = `0.500`).
- **Separate stability suite (archival)** (`research_audit_v2/outputs/final/tables/stability_pairwise.csv`):
  - `611` runs; `60,045` matrix rows (`611` diagonal + `29,717` distinct unordered off-diagonal pairs).
  - At `k = 64` (`4,950` distinct seed pairs): median ARI = **`0.085`** (IQR `0.078–0.092`); median target Jaccard = **`0.004`** (IQR `0.000–0.047`; **`37.2%`** exactly zero; **`76.5%`** ≤ `0.05`; **`92.4%`** ≤ `0.10`).
- **New pre-registered paired experiment on generated vectors (zero human/biometric data)** (`artifacts/weizenbaum_2027_generated_audit/`):
  - `6,000` generated 64-D vectors (`3,000` independent groups × 2 noisy copies, `sd = 0.01`, seed `192701`); locked `confirmatory_locked.yaml` config (`MiniBatchKMeans`, `k=64`, `batch_size=1024`, `max_iter=8`, `n_init=1`).
  - Identical-run determinism passed (exact hashes, scores, labels). Two separate full runs matched **byte for byte** (`SHA-256: e596a01fc0ac5f9802bdefaa6ef8da90d892548b34eb6fce1a98aadfdb8c35bf`).
  - **`20/20` (100%)** registered pairs passed `AUC ≥ 0.85`, `|ΔAUC| ≤ 0.02`, and `Jaccard ≤ 0.10` (also `20/20` across all 27 cells of the cutoff sensitivity grid: AUC floors `0.80–0.90`, `|ΔAUC|` ceilings `0.01–0.03`, Jaccard ceilings `0.05–0.20`).
  - Canonical median ROC-AUC = **`0.991`** (`0.986–0.994`); permuted median = **`0.991`** (`0.983–0.994`); `|ΔAUC|` median = **`0.003`** (max **`0.006`**).
  - Held-out selection Jaccard median = **`0.009`** (IQR `0.000–0.014`, max **`0.041`**) vs. exact hypergeometric chance-overlap median **`0.010`**.
  - Frozen repeat-0 canonical scores vs. `499` prevalence-matched group-level random labels: mean ROC-AUC = **`0.498`** (SD `0.036`, 95% interval `0.430–0.577`).
  - Separate `10,000`-record analytic witness: swapped cluster rules each score **`1.000`** ROC-AUC while sharing **`0 / 10,000`** records (`Jaccard = 0.000`).
  - Privacy scan: **`0` findings (`passed`)**.
