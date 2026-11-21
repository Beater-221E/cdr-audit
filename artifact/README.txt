LOCAL ANONYMOUS OUTCOME-ANALYSIS ARTIFACT

Scope
  840 original IO users, 420 matched donor components, 19 original/revision
  conditions. Per-user metric aggregation, the three revision E/H/P contrasts,
  their prespecified sensitivities, and selected explanatory contrasts are
  reconstructed offline. A separate candidate-order module reconstructs paired
  IO (840) and CV (372) outcomes, five conditions, four policies, seven contrasts
  per metric/cohort, and CV-minus-IO interactions. Historical writer/reader
  followups remain aggregate-only except for CF-order baselines needed by this
  new module. This is a locally prepared package, not a claim of public release.

Run (Python 3.10+ and NumPy already installed)
  python reproduce.py --verify --output reproduced_results.json
  python reproduce_order.py --verify --output reproduced_order_results.json
  No GPU, network, model weights, API, service, or inference is used.

Data and identities
  data/per_user.csv contains retained per-user NDCG@10/HR@10, validity and
  own-summary-fallback flags, target domains, and artifact-local random IDs.
  User pairing and donor-component membership are preserved. Original IDs and
  their private mapping are excluded. Row order is preserved for deterministic
  component ordering. This is pseudonymization, not a formal privacy guarantee.

Statistics
  The script independently aggregates component-count bootstrap resamples using
  the frozen sampling specification. It compares means, effects, and interval
  endpoints with retained results at tolerance 1e-12. It does not independently
  validate the NumPy random-number generator. Confidence levels are explicit:
  E/H/P and their sensitivities 98.333%; selected explanatory contrasts 95%.
  Historical original-J confidence intervals are not silently redefined.
  Uncertain effects do not prove equality or no information.

What is NOT reproduced
  This package starts from retained per-user metrics. It does not regenerate
  candidates, CF, summaries, reader outputs, embeddings, or rankings, nor infer
  execution provenance from matching aggregate numbers. The study's separate
  ranking-to-metric and physical-call audits are summarized, not replaced.
  Original global server-log reconciliation remains partial. Numerical checks
  cannot establish all legacy embedding-cache precision/backend/batch settings.
  The revision therefore estimates an adapter replacement, not a proven pure
  ending-token causal effect. Donor time mismatch affects 161 recipients.
  AI labels have no human gold standard; reviewer model/version was not retained.

Full-inference reconstruction requirements
  A complete reconstruction additionally needs licensed Amazon23 interactions
  and metadata, event/eligibility rules and original prepared inputs, the exact
  CF checkpoint and fold-in state, source/donor construction, all prompt/payload
  templates and parser rules, pinned model/tokenizer files, and execution
  identity/log records. Those inputs and model weights are not included here.
  Missing historical execution records cannot be recovered by new inference.
  The analysis package alone is not a complete inference/code/data release.

Files
  MANIFEST.json binds bundled files by SHA256. data/expected_results.json carries
  verification targets; statistical_specification.json defines the resampling.
  audit_scope.json separates formal calls, replays, embedding passes and metric
  scalars. AI agreement tables preserve uncertain labels as a third category.

Candidate-order module
  data/order_per_user.csv preserves frozen row order, paired outcomes, original
  donor-component membership (IO), singleton user units (CV), target domains,
  validity and own-summary-fallback flags. IDs are artifact-local random labels
  in a separate namespace from the earlier module; no private mapping is bundled.
  Source histories, model outputs, item IDs, original user/episode/component IDs,
  prompts and private paths are not included. Do not sort the retained rows.

  reproduce_order.py recomputes every retained mean, including target-domain and
  CF-hit/miss strata; all seven contrasts for both metrics and four policies;
  and CV-minus-IO interactions. Common-valid uses all four reader conditions.
  Policy names and exact RNG/stratification rules are defined in
  data/order_statistical_specification.json. It checks all numerical targets
  against the frozen reports at tolerance 1e-12. The order module uses cohort
  SeedSequence child streams, unlike the separate earlier revision module.

  CV HR resampling is additionally computed from integer hit-contrast sums.
  The default CV interaction CI is [-30/372, 0], not a strictly negative
  interval. The frozen floating upper endpoint (-4.34e-19) is retained in the
  numerical targets for transparent comparison; strict exclusion flags are
  derived with explicit boundary tolerance. data/order_numerical_erratum.json
  documents this correction. The frozen study code and report were not changed.

  These results concern one fixed hash permutation per user, with explicit CF
  scores/ranks retained. They do not average over arbitrary permutations, include
  a no-source hash-order condition, identify an internal mechanism, or establish
  a universal cross-domain summary deficit. CV is an existing explanatory cohort.
  The package verifies outcome aggregation only, not model inference, retained
  ranking-to-metric correctness, payload invariance, or physical execution logs.
