# Expanded direct-ranker experiment

Test results use 526 held-out users; confidence intervals resample users 2000 times. The source weight was selected exclusively on validation sampled NDCG@10. These are exploratory, unadjusted intervals.

| Method | α | Sampled NDCG@10 | Sampled Recall@10 | Full NDCG@10 | Full Recall@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cf_target | 0.0 | 0.2583 | 0.4731 | 0.0043 | 0.0114 |
| cf_all_source | 1.0 | 0.2592 | 0.4812 | 0.0019 | 0.0049 |
| cf_selected | 0.1 | 0.2615 | 0.4747 | 0.0038 | 0.0098 |
| content_target | 0.0 | 0.2214 | 0.4144 | 0.0049 | 0.0098 |
| content_all_source | 1.0 | 0.2080 | 0.4029 | 0.0033 | 0.0082 |
| content_selected | 0.0 | 0.2214 | 0.4144 | 0.0049 | 0.0098 |
| popularity | 0.0 | 0.1343 | 0.2692 | 0.0044 | 0.0114 |

Paired test differences (left minus right):

| Contrast | Metric | Difference | User-bootstrap 95% CI |
| --- | --- | ---: | --- |
| cf_all_source − cf_target | ndcg_at_10 | 0.0009 | [-0.0135, 0.0153] |
| cf_all_source − cf_target | full_ndcg_at_10 | -0.0023 | [-0.0055, 0.0005] |
| cf_selected − cf_target | ndcg_at_10 | 0.0032 | [-0.0025, 0.0094] |
| cf_selected − cf_target | full_ndcg_at_10 | -0.0005 | [-0.0016, 0.0000] |
| cf_selected − cf_all_source | ndcg_at_10 | 0.0023 | [-0.0102, 0.0148] |
| cf_selected − cf_all_source | full_ndcg_at_10 | 0.0018 | [-0.0009, 0.0048] |
| content_all_source − content_target | ndcg_at_10 | -0.0133 | [-0.0239, -0.0025] |
| content_all_source − content_target | full_ndcg_at_10 | -0.0016 | [-0.0052, 0.0017] |
| content_selected − content_target | ndcg_at_10 | 0.0000 | [0.0000, 0.0000] |
| content_selected − content_target | full_ndcg_at_10 | 0.0000 | [0.0000, 0.0000] |
| content_selected − content_all_source | ndcg_at_10 | 0.0133 | [0.0025, 0.0239] |
| content_selected − content_all_source | full_ndcg_at_10 | 0.0016 | [-0.0017, 0.0052] |
| cf_target − popularity | ndcg_at_10 | 0.1240 | [0.0996, 0.1505] |
| cf_target − popularity | full_ndcg_at_10 | -0.0002 | [-0.0049, 0.0046] |
| content_target − popularity | ndcg_at_10 | 0.0870 | [0.0529, 0.1225] |
| content_target − popularity | full_ndcg_at_10 | 0.0005 | [-0.0050, 0.0063] |
| content_target − cf_target | ndcg_at_10 | -0.0370 | [-0.0728, -0.0009] |
| content_target − cf_target | full_ndcg_at_10 | 0.0007 | [-0.0049, 0.0069] |
| content_selected − cf_selected | ndcg_at_10 | -0.0402 | [-0.0769, -0.0041] |
| content_selected − cf_selected | full_ndcg_at_10 | 0.0012 | [-0.0043, 0.0072] |

All saved ranks and temporal/user/catalog invariants passed independent checks. Domain, history-length, and natural sparse-prefix results are in the accompanying CSV/JSON files. Full-catalog results concern warm training-catalog items; undated metadata and full-period 5-core selection remain limitations. Offline rankers incur zero LLM tokens, but this does not mean zero computation cost.
