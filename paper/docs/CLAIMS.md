# Claims and evidence

在固定 CF 分数、候选顺序和正样本注入的 50 候选池内，本文分别评估 user specificity、input sensitivity 和 recommendation performance。本人摘要相对他人摘要的优势尚未确立；改写会改变少数用户的目标命中，但不能证明推荐收益或语义等价。历史 IO 的摘要劣势未在 CV 得到确认。

## Held-out study

Both rerankers evaluate the same 196 users and source texts. The pre-specified
endpoints are A (own-minus-other-user HR) and S (mean pairwise rewrite-hit
disagreement minus identical-prompt disagreement). Their 97.5% intervals account
for two endpoints within each reranker, not all rerankers and historical studies.

| Comparison | Frozen result | Interpretation |
| --- | --- | --- |
| A, Qwen | −.02551 [−.06122, +.00510] | Own-summary advantage not established; not proof of equivalence |
| A, Mistral | .00000 [−.04592, +.04082] | An advantage up to about 4.08pp remains compatible with the interval |
| S, Qwen | +.03061 [+.01020, +.05442] | Descriptive sensitivity; nine users have mixed rewrite-hit outcomes |
| S, Mistral | +.03741 [+.01361, +.06463] | Descriptive sensitivity; eleven users have mixed rewrite-hit outcomes |
| M1−F NDCG, Qwen | −.01417 [−.02863, −.00068] | Descriptive 95% interval, no length control; shared-valid interval crosses zero |
| M1−F NDCG, Mistral | −.01793 [−.04728, +.00963] | Descriptive 95% interval; a general deficit is not established |
| F−CF NDCG, Mistral | −.01859 invalid-as-zero; −.01363 [−.03092, +.00124] shared-valid | Point estimate and interval must use the same failure policy |

Author-confirmed Q1: all 196 users in each reranker have zero repeat-hit changes.
The repeat-invalid examples (Qwen u000079, Mistral u000098) each have M1 hit zero.
The repeat term in S is therefore zero; frozen S estimates and intervals are
unchanged. Zero observed repeat disagreement does not establish universal
determinism or meaning preservation in rewrites.

Post-hoc approximate MDEs at 80% power are 4.6/6.0pp. A one-point HR difference
is not an established equivalence margin; smaller advantages cannot all be
excluded. The rerankers do not constitute independent-user replications.

## Historical evidence and boundaries

Historical IO summary-minus-records NDCG is −.00916 [−.01589, −.00290], a
95% descriptive interval without length control. CV is +.00194
[−.00831, +.01209] (97.5% interval); it does not reproduce the IO deficit and
allows a gain above .01. These separate studies are not pooled evidence.
The historical CF candidate recall@50 of 33/840 is not the held-out cohort's
retrieval recall. Headline results concern ranking within sampled pools.

The held-out study lacks no-source and other-user-records arms, verified
information retention, and length-matched records–summary comparisons.
No general harm or unified mechanism is established. The supplement retains
contrary historical findings and stopped controls.

## Audit and reproducibility

The held-out execution ledger reports 3,956 calls and 6,272 recomputed HR/NDCG
scalars. The 3,136 reranker rows consist of 2,744 core rows and 392 Qwen-only
layout rows; 196 unique CF rows are separate and require no reranker calls.
These totals are not extra samples and do not close the original global-log gap.

`artifact/fresh196/` supports offline reconstruction from pseudonymous paired
outcomes. It excludes source histories, personalized prompts, full responses,
and physical logs. `artifact/` contains the older historical analysis package.
