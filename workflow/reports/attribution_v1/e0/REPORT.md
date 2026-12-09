# E0 candidate selection and backend audit

Executed on frozen, already-inspected development data. No LLM/GPU calls; existing source artifacts unchanged.

Reproduce from repository root with a new destination:

    $PROJECT_HOME/.conda/envs/bias/bin/python scripts/analyze_attribution_candidates.py --output reports/attribution_v1/e0_reproduction

Item-kNN uses fixed binary cosine k=100 and rating/5 query weights. No hyperparameter search.

All 9,384 saved SVD/content/popularity sampled/full ranks were reproduced exactly.

| Cohort | Setting | Pool | Selector | N | Coverage@10 | Coverage@20 | Coverage@50 | Direct NDCG@10 | Direct Recall@10 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| llm64 | target_only | sampled50 | cf | 64 | 0.4844 | 0.5938 | 1.0000 | 0.3088 | 0.4844 |
| llm64 | target_only | sampled50 | content | 64 | 0.3750 | 0.5938 | 1.0000 | 0.1850 | 0.3750 |
| llm64 | target_only | sampled50 | item_knn100 | 64 | 0.2344 | 0.2969 | 1.0000 | 0.1310 | 0.2344 |
| llm64 | target_only | sampled50 | popularity | 64 | 0.3750 | 0.5625 | 1.0000 | 0.2222 | 0.3750 |
| llm64 | target_only | sampled50 | random | 64 | 0.1562 | 0.3438 | 1.0000 | 0.0523 | 0.1562 |
| llm64 | target_only | full_catalog | cf | 64 | 0.0469 | 0.0625 | 0.1094 | 0.0191 | 0.0469 |
| llm64 | target_only | full_catalog | content | 64 | 0.0000 | 0.0000 | 0.0156 | 0.0000 | 0.0000 |
| llm64 | target_only | full_catalog | item_knn100 | 64 | 0.0156 | 0.0156 | 0.0156 | 0.0078 | 0.0156 |
| llm64 | target_only | full_catalog | popularity | 64 | 0.0156 | 0.0469 | 0.0938 | 0.0052 | 0.0156 |
| llm64 | target_only | full_catalog | random | 64 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| llm64 | cross_domain | sampled50 | cf | 64 | 0.4844 | 0.6406 | 1.0000 | 0.2981 | 0.4844 |
| llm64 | cross_domain | sampled50 | content | 64 | 0.3281 | 0.5781 | 1.0000 | 0.1682 | 0.3281 |
| llm64 | cross_domain | sampled50 | item_knn100 | 64 | 0.2344 | 0.2969 | 1.0000 | 0.1347 | 0.2344 |
| llm64 | cross_domain | sampled50 | popularity | 64 | 0.3750 | 0.5625 | 1.0000 | 0.2222 | 0.3750 |
| llm64 | cross_domain | sampled50 | random | 64 | 0.1562 | 0.3438 | 1.0000 | 0.0523 | 0.1562 |
| llm64 | cross_domain | full_catalog | cf | 64 | 0.0000 | 0.0156 | 0.0781 | 0.0000 | 0.0000 |
| llm64 | cross_domain | full_catalog | content | 64 | 0.0000 | 0.0000 | 0.0156 | 0.0000 | 0.0000 |
| llm64 | cross_domain | full_catalog | item_knn100 | 64 | 0.0156 | 0.0156 | 0.0312 | 0.0078 | 0.0156 |
| llm64 | cross_domain | full_catalog | popularity | 64 | 0.0156 | 0.0469 | 0.0938 | 0.0052 | 0.0156 |
| llm64 | cross_domain | full_catalog | random | 64 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| test | target_only | sampled50 | cf | 613 | 0.4731 | 0.6117 | 1.0000 | 0.2583 | 0.4731 |
| test | target_only | sampled50 | content | 613 | 0.4144 | 0.6427 | 1.0000 | 0.2214 | 0.4144 |
| test | target_only | sampled50 | item_knn100 | 613 | 0.3426 | 0.4274 | 1.0000 | 0.2202 | 0.3426 |
| test | target_only | sampled50 | popularity | 613 | 0.2692 | 0.4910 | 1.0000 | 0.1343 | 0.2692 |
| test | target_only | sampled50 | random | 613 | 0.1533 | 0.3361 | 1.0000 | 0.0650 | 0.1533 |
| test | target_only | full_catalog | cf | 613 | 0.0114 | 0.0212 | 0.0343 | 0.0043 | 0.0114 |
| test | target_only | full_catalog | content | 613 | 0.0098 | 0.0147 | 0.0408 | 0.0049 | 0.0098 |
| test | target_only | full_catalog | item_knn100 | 613 | 0.0098 | 0.0147 | 0.0277 | 0.0049 | 0.0098 |
| test | target_only | full_catalog | popularity | 613 | 0.0114 | 0.0179 | 0.0310 | 0.0044 | 0.0114 |
| test | target_only | full_catalog | random | 613 | 0.0000 | 0.0000 | 0.0016 | 0.0000 | 0.0000 |
| test | cross_domain | sampled50 | cf | 613 | 0.4812 | 0.6248 | 1.0000 | 0.2592 | 0.4812 |
| test | cross_domain | sampled50 | content | 613 | 0.4029 | 0.6395 | 1.0000 | 0.2080 | 0.4029 |
| test | cross_domain | sampled50 | item_knn100 | 613 | 0.3687 | 0.4519 | 1.0000 | 0.2310 | 0.3687 |
| test | cross_domain | sampled50 | popularity | 613 | 0.2692 | 0.4910 | 1.0000 | 0.1343 | 0.2692 |
| test | cross_domain | sampled50 | random | 613 | 0.1533 | 0.3361 | 1.0000 | 0.0650 | 0.1533 |
| test | cross_domain | full_catalog | cf | 613 | 0.0049 | 0.0163 | 0.0294 | 0.0019 | 0.0049 |
| test | cross_domain | full_catalog | content | 613 | 0.0082 | 0.0114 | 0.0326 | 0.0033 | 0.0082 |
| test | cross_domain | full_catalog | item_knn100 | 613 | 0.0082 | 0.0163 | 0.0310 | 0.0044 | 0.0082 |
| test | cross_domain | full_catalog | popularity | 613 | 0.0114 | 0.0179 | 0.0310 | 0.0044 | 0.0114 |
| test | cross_domain | full_catalog | random | 613 | 0.0000 | 0.0000 | 0.0016 | 0.0000 | 0.0000 |

## Interpretation and scope

Coverage@K is the oracle single-positive Recall@10 and NDCG@10 ceiling after selection. Misses score zero. Direct metrics use selector order and are identical for all K>=10. This isolates candidate availability/backend order, not LLM utilization.

Both settings share the same sampled candidate pool and target; cross_domain adds all pre-query source history with alpha=1. Random selection is label-independent, nested in K and shared across history settings.

Summary JSON/CSV provides natural history-length/domain groups and exploratory user-bootstrap 95% intervals. Validation/test denote the old split, not a new confirmation set. Conditional quality describes different covered request subsets and does not isolate a causal effect.

per_request.csv and rankings.jsonl retain metrics and selected IDs. All rankers consume zero LLM tokens.

Limitations:

- All 782 outcomes were previously inspected; original test split is development evidence.
- Sampled50 injects the target alongside 49 uniform negatives; full catalog does not inject or repair.
- Full catalog is warm pre-cutoff training items in the target domain, excluding prior consumed items.
- Next observed review includes low ratings; unobserved items are not verified dislikes.
- Full-period 5-core preprocessing and undated metadata remain limitations.
- Coverage-conditioned quality is descriptive, not a causal selector effect.
- For K>=10, direct backend top-10 metrics stay constant; coverage and oracle ceiling can change.
- Fixed cosine item-kNN100 is untuned and is not presumed stronger.
- Zero LLM tokens does not imply zero CPU or training cost.
- One fixed random-policy seed; user intervals do not measure random-policy Monte Carlo variation.
