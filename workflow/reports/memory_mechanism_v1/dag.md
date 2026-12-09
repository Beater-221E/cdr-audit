# Observable ranking-path audit and causal boundaries

This is a post hoc diagnostic specification. It describes what retained records can reveal; it does not identify a unique mechanism or create new confirmatory evidence. No new model calls are required or authorized by this specification.

## Conceptual graph

Solid arrows below express plausible causal or deterministic dependencies, not effects established by this study. The source-history and candidate nodes share an unmeasured background: latent preferences, exposure, domain, and item availability. The graph separates the reader route from the encoder–CF route.

```mermaid
flowchart TD
    U[Unobserved preferences, exposure, domain, item availability] --> SH[Source history: count, length, brand/category composition]
    U --> TH[Target-domain history]
    U --> E[Held-out target event and target label]
    U --> CT[Candidate texts and item properties]
    SH --> F[Selected facts F: <=6 records; F_chars; F_tokens; capped fields; no reviews]
    F --> W[Writer model and prompt]
    W --> M[Implemented summary M: chars/words; entity coverage; fallback]
    F --> M
    F --> QA[AI-assisted audit: 95 selected cases; errors and omissions; measurement uncertainty]
    M --> QA
    TH --> CF[Target-domain CF scores and ranks]
    E --> CP[Positive-injected candidate pool]
    CT --> CP
    CF --> CP
    F --> REP[Input representation: none / facts / own summary / donor]
    M --> REP
    DT[Donor mapping and donor time availability] --> REP
    REP --> PIN[Reader input: evidence position; prompt_tokens]
    CP --> PIN
    CF --> PIN
    PS[Presentation: order and explicit CF fields] --> PIN
    RM[Reader model; tokenizer; decoding; response format] --> OUT[Observed output: inclusion, top10 rank, swaps, CF override, validity]
    PIN --> OUT
    OUT --> RES[Evaluated ranking after frozen fallback policy]
    CF --> RES
    RES --> HIT[Target hit and target rank]
    E --> HIT
    HIT --> MET[NDCG@10 and HR@10]
    MET --> SEL[Outcome-stratified case selection]
    SEL --> QA
    REP --> ENC[Fixed encoder adapter and retained embeddings]
    CT --> ENC
    ENC --> SIM[Candidate similarity: encoder proxy, not reader internals]
    SIM --> DENSE[Dense ranks]
    DENSE --> FUS[RRF fusion under fixed weights]
    CF --> FUS
    FUS --> FMET[Fusion target ranks and metrics]
    E --> FMET
```

The arrow from the target event to the candidate pool records the experimental positive injection, not information supplied to the reader. Natural CF top50 coverage is a separate diagnostic: it cannot be interpreted as an observed loss stage inside the injected-candidate reader experiment.

Similarity is deliberately not drawn as a measured mediator inside the reader. Both a reader and an encoder can respond to the same text without the encoder revealing the reader's attention, semantic representation, or reasoning. An absolute high similarity between M and the target cannot exclude semantic loss: competitors can have still higher similarity, and generic topic similarity can coexist with loss of discriminative attributes.

## Measurement contract

- The combined process table contains 1,212 users: 840 IO and 372 CV. Historical original-reader, hash-order, hard5, and donor-facts conditions are linked only when the exact retained cohort and condition are available. The count of rows in a combined table is not the sample size of every contrast.
- `source_chars` measures selected source facts supplied to the experiment. Full source-history character count is not observed. The number of actually truncated metadata fields is also unknown; `fields_at_cap` is a measurable indicator, not proof of truncation.
- `F_tokens` and available summary token counts come from retained Qwen3 encoder token manifests. They are not reader-tokenizer counts. `prompt_tokens` comes from actual reader usage records and refers to the full prompt.
- `truncated_tokens` in an encoder manifest describes that encoder's processing. It does not establish that upstream title/category/brand strings were untruncated, or that the reader prompt was untruncated.
- AI audit labels join to the existing 95 cases only. Preserve labels `0`, `1`, `U`, and `DISAGREE`; unaudited or unavailable cases are `NA`, not zero. Agreement is not accuracy. Fallback is not a factual-error label.
- Target rank in a top10-only reader output is `NA` when the target is absent. Do not encode it as 51 or infer its rank among the remaining candidates. A validity flag and a fallback flag distinguish raw-output absence from the evaluated CF fallback.
- Original IO hit transitions for LM versus LF are lost 24, gained 8, and unchanged 808. This last category combines both-hit and both-miss. Original IO NDCG changes are improved 38, worsened 52, and unchanged 750. These partitions answer different questions and must not be interchanged.
- Corrected Qwen3 candidate-similarity caches cover the original IO candidate pool. CV and added hard5 candidates have missing similarity where no retained cache exists. Use `NA` and explicit coverage flags; do not silently generate embeddings, substitute legacy adapter scores, or replace missing similarity with zero.

## What is an outcome, moderator, proxy, or mediator candidate?

CF scores/ranks, candidate properties, and selected raw facts precede the reader representation intervention and can define descriptive effect heterogeneity. CF-hit is a baseline outcome and a valid descriptive stratum for the reader contrast, but it is not an assigned treatment and is not proof of anchoring.

LF-hit, LM-hit, target ranks, swaps, override, and the lost/gained/improved labels are outcomes or functions of outcomes. They are useful for accounting and case selection. Conditioning on them can select on common effects of task difficulty, content, and model behavior; it cannot by itself identify causal mediation. Not every post-treatment variable is necessarily a collider, but the relevant selection assumptions must be made explicit.

Summary length, entity coverage, and AI error labels are post-representation attributes or noisy measurements. Differences conditional on these attributes do not isolate the effect of information loss, abstraction, or factual error. A writer fallback changes the implemented treatment and requires its own sensitivity flag.

The arrow from metrics to case selection explains the existing outcome-stratified AI audit, not access to the held-out label by the writer or reader. Results from selected cases cannot be treated as population error rates without accounting for the selection design.

`output_target_hit` is a component of HR and of truncated ranking metrics, rather than an independently manipulable explanatory mediator. Regressing NDCG or HR on target hit mainly restates the metric definition. `prompt_tokens` also changes with representation and tokenizer; it is not automatically a confounder to adjust away.

For fixed RRF, a target–competitor score difference can be decomposed algebraically into the retained CF and text contributions. This identifies where the implemented score rule crosses a ranking boundary. It does not identify why text embeddings changed and cannot establish a reader mechanism.

## Risk sets and outcome decomposition

Always report the denominator that creates an opportunity to lose or gain a hit. Among original IO LF-hit users, the known loss counts are 15/314 for the CF-hit stratum and 9/18 for the CF-miss stratum. Reporting only 15 versus 9 would obscure approximately 4.8% versus 50% conditional loss rates; the second denominator is small. The overall LF-hit risk set is 332, and the LF-miss gain risk set is 508. Report paired intervals or appropriate uncertainty and avoid interpreting these outcome-conditioned rates as causal effects of being a CF-hit user.

Keep three separate outputs: full-cohort mean-effect contributions; loss rates among baseline hits; gain rates among baseline misses. Rank changes among both-hit users also affect NDCG. Unchanged NDCG is not evidence that the full list was unchanged.

## Fixed diagnostic candidates and estimation

Before joining diagnostic predictors to contrast outcomes, record the final predictor definitions, missingness masks, and family of reported comparisons. Existing outcomes are already known, so such a freeze documents disciplined post hoc analysis rather than a fresh confirmation.

1. Representation by CF relative advantage: for each target–competitor pair use a fixed CF rank difference or a prespecified normalized score difference.
2. Representation by raw-facts semantic advantage: use retained corrected-encoder F similarity to target minus similarity to the competitor. Run only on covered rows and report coverage; do not create missing embeddings.
3. Optional representation by concrete-field advantage: use a fixed exact brand/model matching rule applied to F and candidate metadata. Missing fields remain distinct from an observed non-match.

The paired response can be a change in whether the target outranks a competitor, provided the ranks are observed. Top10-only outputs do not reveal the order of two absent items; those pairwise comparisons are unobserved, not ties. Do not manufacture a full permutation from a top10 response.

Aggregate or model pairwise records with user dependence intact and retain donor-component clustering and target-domain strata. Forty-nine comparisons per user are not independent observations. Avoid outcome-selected cutpoints and large searches across fields. Report effect sizes, effective component counts, coverage, and simultaneous intervals for the fixed family. Keep IO and CV estimates visible and distinguish absence of evidence from an interval narrow enough to exclude a prespecified meaningful effect.

## Decision-tree corrections

| Tempting decision | Why it fails | Defensible replacement |
|---|---|---|
| High M–target similarity means the reader mechanism is not semantic | Absolute encoder similarity misses candidate-relative discrimination and is not a reader measurement | Report candidate-relative margins and say whether this proxy deteriorates; leave reader semantics unresolved |
| Lost cases mostly have CF hits, so CF anchoring caused the harm | Opportunities to lose are extremely unequal; outcome-selected groups do not identify mechanisms | Report full-cohort effects and baseline-hit risk sets separately |
| Many omissions or errors imply they caused ranking loss | Error measurement is imperfect; relevant effects can differ by item and competing candidates | Treat errors as descriptive evidence and require a controlled intervention for causal attribution |
| No error association rules out information loss | Small selected samples, measurement error, and relevance-dependent effects can hide an association | State what the diagnostic can and cannot distinguish |
| Fields removed and order changed repairs the effect, so fields caused it | Two presentation attributes changed together | Estimate a joint intervention, or isolate fields and order in a factorial design |
| S/G summaries differ only in abstraction | Content, length, coverage, and format can all change under different writer instructions | Define the implemented strategies and manipulation checks; do not label a multi-attribute contrast a pure mechanism |
| A faithful rewrite fails, so loss of information is disproved | The rewrite may not restore the relevant information, or can introduce other changes | Verify the intended intervention and retain multiple explanations when manipulation is incomplete |

## Future intervention boundaries and stopping rules

Fields and order can be separated with a fields-by-order factorial or one-factor-at-a-time contrasts that genuinely hold the other factor fixed. Historical arms can be reused only after checking exact model, prompt, alias, candidate, decoding, and fallback comparability. No new calls are part of this audit.

An equal-budget extractive input is an alternative implemented representation, not a pure abstraction intervention. Same-fact format controls are narrower, but they identify only that particular formatting change. Original IO has only 38 NDCG-improving users, so a plan requiring 40 distinct improving cases is infeasible. Any human or AI review plan must respect the retained sampling frame.

Stop quantitative analysis for a link when target identity, aliases, candidate membership, version, or fallback policy cannot be reconciled. Do not impute missing model records from aggregate metrics. Complete one fixed diagnostic family and accept mixed, unresolved, or unmeasurable results as valid endpoints. Distinguish thresholds for NDCG, HR, and rank rather than transferring 0.01 across units. Choose a future experiment only when competing explanations make different predictions under a well-defined intervention, not because a subgroup gives a favorable result. This document does not select a winning mechanism.
