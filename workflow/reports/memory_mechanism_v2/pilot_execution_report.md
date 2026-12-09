# Measurement pilot v2: first-stage execution audit

Generated: 2026-11-15T23:39:36.433625+00:00

**Status: STOP_FORMAT_FAILED**

This report covers the authorized first stage only. It does not declare the full pilot, main perturbation study, or mechanism investigation complete. No model calls are made by the analysis script.

## Execution and independent parsing

| Stage | Scheduled | Record files present | Independently valid | Invalid | Gate |
|---|---:|---:|---:|---:|---|
| Technical | 16 | 16 | 16 | 0 | PASS |
| Formal format/repetition | 360 | 360 | 359 | 1 | FAIL |

A record file is evidence of an attempted/completed runner transaction, not by itself proof of a model generation. Physical server reconciliation must be checked separately. Validity is recomputed from raw output, metadata, HTTP status, transport status, and finish reason. The accepted output is exactly one JSON object with only `ranking`, exactly the requested number of distinct supplied aliases, and `finish_reason == stop`.

Runner validity disagreements: **0**. Runner ranking disagreements: **0**.

Invalid reason counts: `{"ranking_wrong_length": 1}`.

## Prespecified format and repetition checks

| Check | Observed successes | Evaluated pairs | Scheduled pairs | Required successes | Status |
|---|---:|---:|---:|---:|---|
| top20_valid | 119 | 120 | 120 | 118 | PASS |
| same10_exact_order | 120 | 120 | 120 | 114 | PASS |
| top10a_top20_prefix_exact_order | 49 | 120 | 120 | 114 | FAIL |

The denominator is 120 user-by-evidence pairs. Invalid outputs fail the relevant check; missing requests remain missing. All format gates are NOT_EVALUATED until all 360 formal records are present, the technical gate passes, and integrity checks pass. These are operational measurement gates, not statistical equivalence tests.

## Formal top20 descriptive results

Paired-valid F20/M20 users: **59/60**. Technical cases are excluded. The following means use only the paired-valid subset; no new confidence intervals or mechanism tests are computed.

| Evidence | HR@10 | HR@20 | NDCG@10 |
|---|---:|---:|---:|
| F | 0.508475 | 0.779661 | 0.282815 |
| M | 0.491525 | 0.796610 | 0.264663 |
| M − F | -0.016949 | 0.016949 | -0.018152 |

| Evidence | Rank 1–5 | 6–10 | 11–15 | 16–20 | >20, censored | Invalid | Missing |
|---|---:|---:|---:|---:|---:|---:|---:|
| F | 17 | 13 | 9 | 7 | 14 | 0 | 0 |
| M | 15 | 14 | 9 | 9 | 12 | 1 | 0 |

The measurement gate has not passed. These new-task descriptions must not be used as validated measurements of the former top10 task.

## Interpretation and remaining limits

- An omitted target in a valid output has rank NA and a censoring bound of requested_k + 1; it is never assigned rank 11 or 21. Invalid output has no observed rank or recommendation metric.
- HR@20 is undefined for top10 requests. Rank comparisons based only on included targets are selected summaries.
- Top20 is a new response task. Even a passing prefix check cannot reconstruct the unobserved old rank.
- The frozen 60-user format subset contains only two previously identified lost cases (design context supplied with the frozen first-stage analysis specification). This stage cannot identify why the 24 original losses occurred.
- No human semantic labels or causal mechanism claims are created by this script. Execution repetition is not semantic paraphrase variance.
- Passing this first stage does not authorize the remaining pilot or main experiment. A failing gate stops progression and does not trigger automatic retries, prompt changes, or sample replacement.

## Provenance

Frozen requests SHA256: `42dcc38b48b7c961a03862ed132dfe1bd47d776ae52ba80805525cc852b1e95d`.
Evaluation labels SHA256: `fb9e4af46e7142a39f7bcdfadecd5078638e6e080692350a2a786d9e71cbdb35`.
Analyzer SHA256: `5e52e88e769dc4dbf85279aef404023f55930f93765232fe9e47cc6f49e9b1d6`.
