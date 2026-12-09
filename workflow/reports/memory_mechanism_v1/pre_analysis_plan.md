# Offline mechanism audit: STOP decision and conditions for reopening

## Status and authorization boundary

**Decision: STOP mechanism selection. Do not select or start a new model experiment from this audit. Current new model calls: 0.**

This file records the decision after an offline, post hoc diagnostic audit. Despite the filename, it is **not** a preregistration, a frozen experiment waiting to run, or an authorization to call a writer, reader, or encoder. It does not invent a primary outcome, a treatment assignment, a sample-size target, or a model-call budget for an unselected experiment.

The retained evidence does not identify a sufficiently stable and well-defined manipulable mediator. This is a statement about the available evidence, not proof that a reader mechanism or an information-loss effect does not exist. The permissible endpoint is an accounting of observable target-rank changes, measurement limitations, and unresolved explanations.

## Observed findings that determine the decision

### Target-hit accounting

Original IO contains 840 paired users. Moving from facts to summaries produces 308 both-hit cases, 8 gained hits, 24 lost hits, and 500 both-miss cases. The contributions to the full-cohort NDCG difference are:

| Outcome group | Full-cohort NDCG contribution |
|---|---:|
| Both hit | +0.00015644 |
| Gained hit | +0.00285859 |
| Lost hit | -0.01217780 |

These add to approximately -0.00916277. This shows that losses of target inclusion dominate the mean difference. Inclusion is part of the metric and an outcome of the reader, so this decomposition is not an explanation of why the reader changed its ranking.

The loss risk sets differ substantially: CF-hit users lose 15 of 314 LF hits, or 0.04777 with a 95% interval [0.02556, 0.07280]; CF-miss users lose 9 of 18 LF hits, or 0.5 [0.27778, 0.72222]. The small second denominator matters. Counts of 15 versus 9 alone cannot support an explanation based on concentrated harm to CF-hit users.

Top10 membership changes for 467 IO users and remains unchanged for 373. NDCG is unchanged for 750 users. These are different partitions: movement of distractors can change a list without changing the target metric. IO hit-transition unchanged is 808, combining both-hit and both-miss, not 750.

CV contains 372 users: 157 both-hit, 9 gained, 8 lost, and 198 both-miss. This does not confirm the original IO direction as a universal hit-loss pattern.

### Retained encoder proxies

The corrected IO cache yields dense target hits of 234 for facts and 232 for summaries. Among IO lost-hit users, mean dense target rank is 18.2917 for facts and 18.0833 for summaries; the mean change in target margin against the dense top10 boundary is approximately -0.00111. Among gained-hit users, the corresponding mean ranks are 30.375 and 29.5. These outcome-conditioned summaries neither show a simple uniform dense-rank collapse nor identify the reader mechanism.

For the 467 users whose top10 membership changes, the mean semantic-change contrast between swapped-in and swapped-out candidates is +0.000873, with a 95% interval [-0.001575, +0.003206]. Across all 840 IO users, the target margin10 change is +0.001511 [-0.000075, +0.003110]. Neither interval establishes the suggested systematic semantic degradation. Neither result excludes semantic effects inside the reader: the encoder is a separate model, and proxy validity has not been established.

The retained cache contains 30,883 verified entries with no hash errors. A total of 16,683 unique required texts are absent, principally CV and added hard5 candidates. No CV F/M vector cache is available. Similarity quantities for those cases remain `NA`; no embeddings were regenerated and no legacy scores were silently substituted. Cache integrity establishes identity consistency, not semantic validity or complete coverage.

### Candidate-level association model

The user-fixed-effect association model is a post hoc diagnostic on the complete-brand subset: 738 users, 410 donor components, and 36,900 candidate rows. Candidate rows are not independent experimental units. The reported simultaneous-family intervals are:

| Predictor label | Coefficient | 98.333% CI |
|---|---:|---|
| logCFrank | +0.001914 | [-0.000946, +0.004718] |
| Centered simM-F | -0.02434 | [-0.143514, +0.094850] |
| Brand | -0.000351 | [-0.003618, +0.002995] |

Model R-squared is 0.00007947. The semantic coefficient has opposite point-estimate signs in the two IO target domains. These domains are not an IO-versus-CV semantic replication: CV has no retained vectors. The fit and intervals do not provide a stable linear signal on which to select a text or CF intervention. They also do not prove that every nonlinear or unmeasured mechanism is absent. Complete-case exclusion of 102 IO users limits interpretation.

The existing candidate-order primary interaction remains unresolved. AI-assisted content labels cover only 95 outcome-selected cases; they are not a population-level error measure or validated human factuality labels. No chain of these results identifies a causal mediator.

## Why the mechanism-selection gate is not passed

A mechanism experiment would need a defined contrast between explanations and an intervention whose predicted effects differ between them. The current audit yields several useful observable facts, but none supplies that combination:

- Target inclusion and swaps are outcomes, not independently manipulable upstream mediators.
- CF override is an output description; its distribution does not identify reliance on CF.
- Encoder similarities are proxies. Their relative comparisons are unresolved, and cross-pair coverage is missing.
- Entity and length attributes co-vary with content and format; no reliable isolated relationship selects an intervention.
- Reader model, source richness, and adapter are design or implementation factors. They can delimit scope but are not thereby identified as the cause of the summary effect.

The audit therefore ends with **no selected mediator and no recommended new summary-mechanism experiment**. It must not continue searching transformations, thresholds, strata, or models until a favorable association appears.

## Evidence required to reopen the decision

Reopening would require a separate documented decision, and any new model call requires explicit user authorization. At least the following would need to be addressed:

1. **A concrete alternative explanation.** Specify two explanations whose predictions differ under a clearly defined intervention. Predictions must concern an observable contrast beyond merely restating that target hits change.
2. **An adequate measurement.** Establish that the proposed mediator or proxy is measured with usable coverage and consistent definitions. Recovering an already existing cache is different from generating new vectors; the latter would require authorization. A high encoder similarity alone is insufficient evidence about reader internals.
3. **A manipulable treatment with a verified change.** State exactly what changes and what remains matched. Define the manipulation check before examining the new result. A failed or incomplete manipulation cannot falsify the proposed mechanism.
4. **Precision appropriate to the question.** Use a prespecified meaningful effect on the actual metric scale and explain what the sample can resolve. Do not reuse 0.01 indiscriminately for NDCG, HR, cosine margins, and rank. Insufficient precision must remain unresolved.
5. **A new analysis specification with historical disclosure.** State what prior outcomes are already known, what data are reused, the comparison family, dependence structure, missingness rules, and stopping rule. Do not retroactively relabel the present audit as confirmatory.

A statistically significant diagnostic is neither necessary nor sufficient by itself. A justified intervention might follow from a well-supported measurement failure or a sharply contrasting prediction, but the current records do not yet provide such a reason to choose one mechanism over another.

## Corrections to future experiment templates

### Template A: CF fields and candidate order

Removing explicit CF fields while also changing candidate order estimates a joint presentation intervention. It cannot distinguish the contribution of the fields from the order. If a future question genuinely requires separation, hold one fixed while changing the other or define a fields-by-order factorial. Historical arms are reusable only after matching reader model and version, input text, aliases, candidate pool, decoding, and fallback policy.

An L0_hash extension could, conditionally, address a separate presentation question about the presence of source evidence. It would involve 1,212 reader outputs across IO and CV if exact existing L0 baselines are comparable. This is **not selected, scheduled, authorized, or recommended as the present summary-mechanism experiment**. No calls are reserved for it.

### Template B: S/G or equal-length representation contrasts

Different writer instructions can jointly change entity coverage, content selection, abstraction, wording, and format. Equal length does not hold information constant. An extractive or fact-preserving alternative can be a useful strategy comparison, but cannot automatically be called a pure test of abstraction or information loss.

Any future claim would have to follow the implemented contrast. A purported faithful rewrite that fails to preserve the relevant fact is an incomplete manipulation, not evidence against information-loss explanations. This audit does not select such a rewrite or specify a new writer prompt.

### Template C: outcome-stratified content review

The original IO cohort has only 38 NDCG-improving users. Sampling 40 distinct improving users is impossible. A future review could use the existing 95-case frame or a feasible fixed sample with declared weights, but it must distinguish outcome-stratified case descriptions from population error rates. Keep AI labels `0`, `1`, `U`, `DISAGREE`, and unaudited `NA` distinct. Agreement between AI reviewers does not establish factual accuracy.

No human or AI review is initiated by this file. Such review would not by itself identify how an observed error changes the ranking.

## Allowed closure and reporting

The current deliverable may report where observable target hits and ranking margins change, which proxy measurements are available, and which contrasts remain unresolved. It may retain the encoder-adapter result as an implementation audit and the order result as a presentation sensitivity finding. It must not assert a unified disadvantage mechanism, declare semantic loss impossible, or use selected lost cases to establish causal mediation.

The stopping decision remains in force for this audit unless the user authorizes a separately justified follow-up after the evidence requirements above are addressed. The current model-call count remains **zero**.
