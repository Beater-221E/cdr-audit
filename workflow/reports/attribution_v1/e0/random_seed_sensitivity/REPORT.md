# Random-selector seed sensitivity

Follow-up to the fixed primary seed 1105; that result remains unchanged. Seeds 0–19 were fixed as a sequence, not selected by performance. The policy is nested and target-label independent.

Reproduce with a fresh output directory:

    $PROJECT_HOME/.conda/envs/bias/bin/python scripts/analyze_attribution_random_seeds.py --output reports/attribution_v1/e0_reproduction/random_seed_sensitivity

| Cohort | Metric | Mean across 20 seeds | Across-seed SD | Minimum | Maximum |
| --- | --- | ---: | ---: | ---: | ---: |
| test | coverage10 | 0.1929 | 0.0142 | 0.1648 | 0.2121 |
| test | coverage20 | 0.3935 | 0.0173 | 0.3605 | 0.4290 |
| test | coverage50 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| test | ndcg10 | 0.0870 | 0.0072 | 0.0742 | 0.1021 |
| llm64 | coverage10 | 0.1984 | 0.0510 | 0.1250 | 0.2969 |
| llm64 | coverage20 | 0.4148 | 0.0528 | 0.3438 | 0.5781 |
| llm64 | coverage50 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| llm64 | ndcg10 | 0.0847 | 0.0226 | 0.0467 | 0.1302 |

The original test-split random Coverage@20 is 0.3361 under seed 1105. Across the additional 20 policy seeds, its mean is 0.3935, close to the exact uniform expectation 20/50=0.4. For fair interpretation, do not present the single low draw as the expected random baseline. These standard deviations describe policy-seed variation, not confidence intervals over users. No LLM/GPU calls.
