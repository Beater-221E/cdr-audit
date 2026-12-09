# Independent preparation review

Reviewed `scripts/prepare_study.py` and its inputs from the frozen cohort without changing the running script. No invalidating protocol error was found in the static review.

- **User isolation.** The input cohort assigns validation/test at user level and excludes every selected evaluation identity from collaborative training across both domains. All previously inspected pilot users are assigned to validation. The LLM sample additionally enforces a unique user across its four domain × short/long-history strata.
- **Label-independent sampling.** LLM sample selection uses only the fixed split, target domain, observed target-history length, and user identity. It does not inspect target relevance or recommendation scores. The same target and candidate ordering are retained for both history settings.
- **Source weighting.** The score is the target-history embedding sum plus α times the source-history embedding sum. Multiplication by history length correctly cancels the state function's averaging denominator. Thus α=0 and α=1 are mathematically rank-equivalent to target-only and concatenated-history scoring, respectively; the omitted positive normalization denominator cannot change ranking. Missing-catalog history items are treated consistently with the existing tools.
- **Catalog timing and full-catalog evaluation.** Models and popularity use the frozen events strictly before 2014-02-01 UTC. Full-catalog candidates are training-catalog items in the target domain, excluding items already observed in the user's target-domain prefix. Candidate membership does not depend on future positives. The retained target belongs to this catalog. Item-index tie handling matches lexicographically ordered model item IDs.
- **Weight selection.** The grid is fixed at {0, 0.1, 0.25, 0.5, 1, 2}. Selection maximizes validation sampled-candidate NDCG@10; ties favor smaller source weight. Test targets are not used to choose the weight.

Interpretation limits: selected-weight full-catalog quality evaluates transfer of a weight selected on sampled NDCG, not independent optimization of the full-catalog metric. Validation and test may contain two targets for the same user within a split; uncertainty must cluster by user. The original full-period 5-core selection and undated static metadata limitations remain. Source-weight selection does not test an adaptive per-user router. The 64-target LLM sample is deliberately balanced and must not be reported as prevalence-weighted quality over the whole population.

This review covers protocol logic; empirical invariant checks and clustered metric recomputation are performed by `scripts/analyze_offline.py` after the result artifacts are complete.

## LLM follow-up review

The additional review of `scripts/run_study.py` found that the accepted two-call controller sends exactly the same final ranking messages as `summary_cf20_scored`. Consequently identical successful ranking quality is controlled by construction; the comparison estimates orchestration token overhead, not an autonomous Agent quality benefit. Query accounting sums actual tokens from both calls, including the supplied candidate payload and repeated summary. Memory construction reads only the request's strictly earlier history. Target IDs are used for evaluation and visibility diagnostics, not to mark candidates in prompts. The random shortlist is drawn without target-aware inclusion.

One metric-policy issue was flagged before launch: the shared parser can return a filtered partial list, and the original follow-up implementation scored that list even after assigning `partial_or_invalid_ranking`. This can award positive relevance metrics to outputs that fail the requested top-10 format. The parent implementation owner was advised to set the scored ranking to empty on a failed length check, retain parsed output separately if desired, and report strict validity. The original pilot parsing policy should remain explicitly separate if policies differ.

Resolved reporting policy: the running generation code and raw outputs are preserved; the main follow-up report assigns zero NDCG and Recall to every row whose status is not `ok`, and uses the original partial-list values only for sensitivity analysis. The verifier checks raw metrics against actual parsed outputs and separately counts rows affected by this strict reporting rule.

The LLM cross-domain condition uses unweighted source histories (α=1). It does not automatically use the validation-selected offline α. The paper must keep these interventions distinct.
