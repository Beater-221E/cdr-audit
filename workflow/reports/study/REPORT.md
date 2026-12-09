# Controlled follow-up study

**Complete real-data run.** Observed 1152/1152 planned LLM rows. The LLM cohort contains 64 user-disjoint targets, balanced over two domains and short (1–4) versus longer (5+) target-domain histories. The broader held-out offline cohort contains 613 targets from 526 users; these populations are kept separate.

Each target has the same 50-item sampled candidate pool and held-out next review in both history settings. All LLM methods use one fixed Qwen2.5-3B-Instruct model and a 2400-token query cap; construction and one update are reported separately. There are no synthetic recommendation outcomes. The study plan was fixed before follow-up generation but is exploratory, not preregistered.

All failed requests (status other than ok) remain in the main denominator with zero NDCG and Recall. This policy was fixed before follow-up LLM outputs. Parsed-prefix metrics are retained only as sensitivity columns; original raw shard files are unchanged.

## Measured quality and query costs

| setting | method | n | ndcg_at_10 | recall_at_10 | input_tokens | output_tokens | total_tokens | valid_ranking |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross_domain | agent_summary_cf20 | 64 | 0.2086 | 0.3594 | 1092.0781 | 46.3438 | 1138.4219 | 0.9375 |
| cross_domain | cf_direct | 64 | 0.2981 | 0.4844 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| cross_domain | content_direct | 64 | 0.1682 | 0.3281 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| cross_domain | none_cf20_scored | 64 | 0.2572 | 0.4219 | 934.3906 | 37.8750 | 972.2656 | 0.9531 |
| cross_domain | none_content20_scored | 64 | 0.1297 | 0.2812 | 930.5156 | 40.1562 | 970.6719 | 0.9844 |
| cross_domain | summary_cf20_plain | 64 | 0.1519 | 0.3750 | 760.7344 | 39.8438 | 800.5781 | 0.9375 |
| cross_domain | summary_cf20_scored | 64 | 0.2086 | 0.3594 | 980.7344 | 39.3438 | 1020.0781 | 0.9375 |
| cross_domain | summary_cf20_shuffled | 64 | 0.1605 | 0.2969 | 980.7344 | 41.5312 | 1022.2656 | 0.9688 |
| cross_domain | summary_full50 | 64 | 0.0856 | 0.1875 | 1702.2031 | 41.4844 | 1743.6875 | 0.9688 |
| cross_domain | summary_random20_plain | 64 | 0.0887 | 0.1875 | 762.2344 | 38.2188 | 800.4531 | 0.8438 |
| cross_domain | target_summary_cf20_scored | 64 | 0.2165 | 0.3438 | 976.9844 | 42.0156 | 1019.0000 | 0.9531 |
| target_only | agent_summary_cf20 | 64 | 0.2055 | 0.2969 | 1084.2969 | 47.4062 | 1131.7031 | 0.9062 |
| target_only | cf_direct | 64 | 0.3088 | 0.4844 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| target_only | content_direct | 64 | 0.1850 | 0.3750 | 0.0000 | 0.0000 | 0.0000 | 1.0000 |
| target_only | none_cf20_scored | 64 | 0.2564 | 0.4062 | 934.1094 | 39.0625 | 973.1719 | 0.9844 |
| target_only | none_content20_scored | 64 | 0.1405 | 0.2969 | 930.0156 | 40.0469 | 970.0625 | 0.9688 |
| target_only | summary_cf20_plain | 64 | 0.1293 | 0.3281 | 756.7031 | 38.5625 | 795.2656 | 0.8594 |
| target_only | summary_cf20_scored | 64 | 0.2055 | 0.2969 | 976.7031 | 40.4062 | 1017.1094 | 0.9062 |
| target_only | summary_cf20_shuffled | 64 | 0.1819 | 0.4062 | 976.7031 | 41.5312 | 1018.2344 | 0.9062 |
| target_only | summary_full50 | 64 | 0.1295 | 0.2344 | 1698.4531 | 43.0625 | 1741.5156 | 0.9844 |
| target_only | summary_random20_plain | 64 | 0.1017 | 0.2344 | 758.4844 | 39.7500 | 798.2344 | 0.8594 |
| target_only | target_summary_cf20_scored | 64 | 0.2055 | 0.2969 | 976.7031 | 40.4062 | 1017.1094 | 0.9062 |

Parsed-prefix sensitivity:

| setting | method | parsed_ndcg_at_10 | parsed_recall_at_10 |
| --- | --- | --- | --- |
| cross_domain | agent_summary_cf20 | 0.2184 | 0.3750 |
| cross_domain | cf_direct | 0.2981 | 0.4844 |
| cross_domain | content_direct | 0.1682 | 0.3281 |
| cross_domain | none_cf20_scored | 0.2572 | 0.4219 |
| cross_domain | none_content20_scored | 0.1375 | 0.2969 |
| cross_domain | summary_cf20_plain | 0.1572 | 0.3906 |
| cross_domain | summary_cf20_scored | 0.2184 | 0.3750 |
| cross_domain | summary_cf20_shuffled | 0.1605 | 0.2969 |
| cross_domain | summary_full50 | 0.0908 | 0.2031 |
| cross_domain | summary_random20_plain | 0.0965 | 0.2031 |
| cross_domain | target_summary_cf20_scored | 0.2165 | 0.3438 |
| target_only | agent_summary_cf20 | 0.2133 | 0.3125 |
| target_only | cf_direct | 0.3088 | 0.4844 |
| target_only | content_direct | 0.1850 | 0.3750 |
| target_only | none_cf20_scored | 0.2564 | 0.4062 |
| target_only | none_content20_scored | 0.1405 | 0.2969 |
| target_only | summary_cf20_plain | 0.1360 | 0.3438 |
| target_only | summary_cf20_scored | 0.2133 | 0.3125 |
| target_only | summary_cf20_shuffled | 0.2152 | 0.4531 |
| target_only | summary_full50 | 0.1295 | 0.2344 |
| target_only | summary_random20_plain | 0.1137 | 0.2656 |
| target_only | target_summary_cf20_scored | 0.2133 | 0.3125 |

Successful two-call tool invocation uses a byte-identical final ranking prompt and deterministic cached generation to the one-call scored-summary condition. Equal successful rankings are guaranteed by design. This contrast measures invocation cost and failure, not a quality discovery.

## Controlled contrasts

Differences are method A minus B; positive NDCG means A improves quality, while negative token differences mean A saves tokens. CIs are percentile user-clustered bootstraps (2,000 resamples), without multiplicity adjustment. These estimates do not establish equivalence. Candidate reduction plus CF selection changes both shortlist size and which items are included; the random20 contrast helps separate selection from size.

| setting | contrast | metric | delta | ci_low | ci_high | n |
| --- | --- | --- | --- | --- | --- | --- |
| target_only | Candidate reduction + CF selection | ndcg_at_10 | -0.0003 | -0.0692 | 0.0662 | 64 |
| target_only | Candidate reduction + CF selection | total_tokens | -946.2500 | -966.7883 | -925.8102 | 64 |
| target_only | CF versus random shortlist | ndcg_at_10 | 0.0275 | -0.0411 | 0.0916 | 64 |
| target_only | CF versus random shortlist | total_tokens | -2.9688 | -12.3145 | 6.3777 | 64 |
| target_only | Expose CF scores | ndcg_at_10 | 0.0762 | -0.0044 | 0.1645 | 64 |
| target_only | Expose CF scores | total_tokens | 221.8438 | 219.3590 | 224.2344 | 64 |
| target_only | Add summary | ndcg_at_10 | -0.0510 | -0.1366 | 0.0345 | 64 |
| target_only | Add summary | total_tokens | 43.9375 | 39.8582 | 48.3133 | 64 |
| target_only | Shuffle presentation | ndcg_at_10 | -0.0236 | -0.1042 | 0.0482 | 64 |
| target_only | Shuffle presentation | total_tokens | 1.1250 | -0.7812 | 3.1094 | 64 |
| target_only | Two-call protocol | ndcg_at_10 | 0.0000 | 0.0000 | 0.0000 | 64 |
| target_only | Two-call protocol | total_tokens | 114.5938 | 111.2336 | 118.4844 | 64 |
| target_only | Use target-only summary | ndcg_at_10 | 0.0000 | 0.0000 | 0.0000 | 64 |
| target_only | Use target-only summary | total_tokens | 0.0000 | 0.0000 | 0.0000 | 64 |
| target_only | Rerank versus direct CF | ndcg_at_10 | -0.1033 | -0.1955 | -0.0147 | 64 |
| target_only | Rerank versus direct CF | total_tokens | 1017.1094 | 1001.1090 | 1034.0668 | 64 |
| target_only | CF versus content direct | ndcg_at_10 | 0.1238 | 0.0043 | 0.2396 | 64 |
| target_only | CF versus content direct | total_tokens | 0.0000 | 0.0000 | 0.0000 | 64 |
| cross_domain | Candidate reduction + CF selection | ndcg_at_10 | 0.0663 | 0.0009 | 0.1328 | 64 |
| cross_domain | Candidate reduction + CF selection | total_tokens | -943.1094 | -962.1473 | -924.2488 | 64 |
| cross_domain | CF versus random shortlist | ndcg_at_10 | 0.0633 | -0.0146 | 0.1364 | 64 |
| cross_domain | CF versus random shortlist | total_tokens | 0.1250 | -8.7039 | 9.5496 | 64 |
| cross_domain | Expose CF scores | ndcg_at_10 | 0.0566 | -0.0254 | 0.1396 | 64 |
| cross_domain | Expose CF scores | total_tokens | 219.5000 | 217.2809 | 221.6250 | 64 |
| cross_domain | Add summary | ndcg_at_10 | -0.0486 | -0.1314 | 0.0330 | 64 |
| cross_domain | Add summary | total_tokens | 47.8125 | 43.1250 | 52.3910 | 64 |
| cross_domain | Shuffle presentation | ndcg_at_10 | -0.0481 | -0.1285 | 0.0354 | 64 |
| cross_domain | Shuffle presentation | total_tokens | 2.1875 | -0.1410 | 4.5938 | 64 |
| cross_domain | Two-call protocol | ndcg_at_10 | 0.0000 | 0.0000 | 0.0000 | 64 |
| cross_domain | Two-call protocol | total_tokens | 118.3438 | 114.6094 | 122.1094 | 64 |
| cross_domain | Use target-only summary | ndcg_at_10 | 0.0079 | -0.0668 | 0.0792 | 64 |
| cross_domain | Use target-only summary | total_tokens | -1.0781 | -7.1410 | 5.2969 | 64 |
| cross_domain | Rerank versus direct CF | ndcg_at_10 | -0.0895 | -0.1774 | -0.0062 | 64 |
| cross_domain | Rerank versus direct CF | total_tokens | 1020.0781 | 1003.4988 | 1037.7988 | 64 |
| cross_domain | CF versus content direct | ndcg_at_10 | 0.1299 | 0.0137 | 0.2445 | 64 |
| cross_domain | CF versus content direct | total_tokens | 0.0000 | 0.0000 | 0.0000 | 64 |

## Short observed histories

| setting | method | n | ndcg_at_10 | recall_at_10 | total_tokens |
| --- | --- | --- | --- | --- | --- |
| cross_domain | agent_summary_cf20 | 32 | 0.2128 | 0.3750 | 1137.1875 |
| cross_domain | cf_direct | 32 | 0.2850 | 0.5000 | 0.0000 |
| cross_domain | content_direct | 32 | 0.0977 | 0.2188 | 0.0000 |
| cross_domain | none_cf20_scored | 32 | 0.2870 | 0.4688 | 968.8750 |
| cross_domain | none_content20_scored | 32 | 0.1250 | 0.2500 | 971.3438 |
| cross_domain | summary_cf20_plain | 32 | 0.1418 | 0.3438 | 798.7500 |
| cross_domain | summary_cf20_scored | 32 | 0.2128 | 0.3750 | 1017.9688 |
| cross_domain | summary_cf20_shuffled | 32 | 0.1655 | 0.2812 | 1019.9062 |
| cross_domain | summary_full50 | 32 | 0.0474 | 0.0938 | 1738.5938 |
| cross_domain | summary_random20_plain | 32 | 0.0501 | 0.1250 | 797.4375 |
| cross_domain | target_summary_cf20_scored | 32 | 0.2344 | 0.3750 | 1009.6562 |
| target_only | agent_summary_cf20 | 32 | 0.1771 | 0.2812 | 1113.2812 |
| target_only | cf_direct | 32 | 0.2450 | 0.4375 | 0.0000 |
| target_only | content_direct | 32 | 0.1326 | 0.2812 | 0.0000 |
| target_only | none_cf20_scored | 32 | 0.2450 | 0.4062 | 966.2188 |
| target_only | none_content20_scored | 32 | 0.1537 | 0.3125 | 969.9062 |
| target_only | summary_cf20_plain | 32 | 0.1622 | 0.3750 | 784.6250 |
| target_only | summary_cf20_scored | 32 | 0.1771 | 0.2812 | 1004.9062 |
| target_only | summary_cf20_shuffled | 32 | 0.1450 | 0.3438 | 1005.0000 |
| target_only | summary_full50 | 32 | 0.1132 | 0.2188 | 1729.1562 |
| target_only | summary_random20_plain | 32 | 0.1373 | 0.2812 | 789.4062 |
| target_only | target_summary_cf20_scored | 32 | 0.1771 | 0.2812 | 1004.9062 |

This is a natural sparse-prefix stratum within users selected by whole-period 5-core preprocessing, not an unbiased new-user cold-start population. Detailed paired stratum intervals are in paired_effects.csv.

## Source-history effects

Cross-domain minus target-only, paired on the same target and candidates.

| method | delta | ci_low | ci_high | n |
| --- | --- | --- | --- | --- |
| agent_summary_cf20 | 0.0031 | -0.0746 | 0.0790 | 64 |
| cf_direct | -0.0107 | -0.0648 | 0.0434 | 64 |
| content_direct | -0.0168 | -0.0442 | 0.0115 | 64 |
| none_cf20_scored | 0.0008 | -0.0754 | 0.0711 | 64 |
| none_content20_scored | -0.0108 | -0.0532 | 0.0304 | 64 |
| summary_cf20_plain | 0.0227 | -0.0334 | 0.0826 | 64 |
| summary_cf20_scored | 0.0031 | -0.0746 | 0.0790 | 64 |
| summary_cf20_shuffled | -0.0214 | -0.0925 | 0.0589 | 64 |
| summary_full50 | -0.0439 | -0.1214 | 0.0258 | 64 |
| summary_random20_plain | -0.0131 | -0.0741 | 0.0513 | 64 |
| target_summary_cf20_scored | 0.0110 | -0.0624 | 0.0787 | 64 |

## Memory costs and amortization

The same memory is reused between compatible methods. Per-method costs below describe logical deployment costs; summing them across methods would double-count cached/shared memory construction. Amortization assumes Q future queries reuse the same built-and-once-updated memory, so cost/query = query + (build + update)/Q. It is a cost scenario, not a longitudinal replay.

| setting | method | memory_build_input | memory_build_output | memory_update_input | memory_update_output | amortized_1 | amortized_10 | amortized_100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross_domain | agent_summary_cf20 | 1284.1250 | 56.2969 | 205.2188 | 50.3438 | 2734.4062 | 1298.0203 | 1154.3817 |
| cross_domain | cf_direct | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cross_domain | content_direct | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| cross_domain | none_cf20_scored | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 972.2656 | 972.2656 | 972.2656 |
| cross_domain | none_content20_scored | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 970.6719 | 970.6719 | 970.6719 |
| cross_domain | summary_cf20_plain | 1284.1250 | 56.2969 | 205.2188 | 50.3438 | 2396.5625 | 960.1766 | 816.5380 |
| cross_domain | summary_cf20_scored | 1284.1250 | 56.2969 | 205.2188 | 50.3438 | 2616.0625 | 1179.6766 | 1036.0380 |
| cross_domain | summary_cf20_shuffled | 1284.1250 | 56.2969 | 205.2188 | 50.3438 | 2618.2500 | 1181.8641 | 1038.2255 |
| cross_domain | summary_full50 | 1284.1250 | 56.2969 | 205.2188 | 50.3438 | 3339.6719 | 1903.2859 | 1759.6473 |
| cross_domain | summary_random20_plain | 1284.1250 | 56.2969 | 205.2188 | 50.3438 | 2396.4375 | 960.0516 | 816.4130 |
| cross_domain | target_summary_cf20_scored | 629.0781 | 50.3906 | 183.7031 | 44.9844 | 1927.1562 | 1109.8156 | 1028.0816 |
| target_only | agent_summary_cf20 | 629.0781 | 50.3906 | 183.7031 | 44.9844 | 2039.8594 | 1222.5188 | 1140.7847 |
| target_only | cf_direct | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| target_only | content_direct | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| target_only | none_cf20_scored | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 973.1719 | 973.1719 | 973.1719 |
| target_only | none_content20_scored | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 970.0625 | 970.0625 | 970.0625 |
| target_only | summary_cf20_plain | 629.0781 | 50.3906 | 183.7031 | 44.9844 | 1703.4219 | 886.0812 | 804.3472 |
| target_only | summary_cf20_scored | 629.0781 | 50.3906 | 183.7031 | 44.9844 | 1925.2656 | 1107.9250 | 1026.1909 |
| target_only | summary_cf20_shuffled | 629.0781 | 50.3906 | 183.7031 | 44.9844 | 1926.3906 | 1109.0500 | 1027.3159 |
| target_only | summary_full50 | 629.0781 | 50.3906 | 183.7031 | 44.9844 | 2649.6719 | 1832.3313 | 1750.5972 |
| target_only | summary_random20_plain | 629.0781 | 50.3906 | 183.7031 | 44.9844 | 1706.3906 | 889.0500 | 807.3159 |
| target_only | target_summary_cf20_scored | 629.0781 | 50.3906 | 183.7031 | 44.9844 | 1925.2656 | 1107.9250 | 1026.1909 |

## Shortlist ceilings and presentation order

Visible-target frequency is the maximum possible Recall@10 if the LLM could always recognize a retrieved target. Order preservation is the fraction of returned item pairs matching their presentation order. It is descriptive; the shuffled-versus-sorted intervention provides the controlled contrast.

| setting | method | visible_count | visible_target | order_preservation | parsed_ndcg_at_10 | parsed_recall_at_10 |
| --- | --- | --- | --- | --- | --- | --- |
| cross_domain | agent_summary_cf20 | 20.0000 | 0.6406 | 0.8910 | 0.2184 | 0.3750 |
| cross_domain | cf_direct | 50.0000 | 1.0000 | — | 0.2981 | 0.4844 |
| cross_domain | content_direct | 50.0000 | 1.0000 | — | 0.1682 | 0.3281 |
| cross_domain | none_cf20_scored | 20.0000 | 0.6406 | 0.8970 | 0.2572 | 0.4219 |
| cross_domain | none_content20_scored | 20.0000 | 0.5781 | 0.9131 | 0.1375 | 0.2969 |
| cross_domain | summary_cf20_plain | 20.0000 | 0.6406 | 0.7529 | 0.1572 | 0.3906 |
| cross_domain | summary_cf20_scored | 20.0000 | 0.6406 | 0.8910 | 0.2184 | 0.3750 |
| cross_domain | summary_cf20_shuffled | 20.0000 | 0.6406 | 0.7802 | 0.1605 | 0.2969 |
| cross_domain | summary_full50 | 50.0000 | 1.0000 | 0.9346 | 0.0908 | 0.2031 |
| cross_domain | summary_random20_plain | 20.0000 | 0.4531 | 0.7848 | 0.0965 | 0.2031 |
| cross_domain | target_summary_cf20_scored | 20.0000 | 0.6406 | 0.8377 | 0.2165 | 0.3438 |
| target_only | agent_summary_cf20 | 20.0000 | 0.5938 | 0.8240 | 0.2133 | 0.3125 |
| target_only | cf_direct | 50.0000 | 1.0000 | — | 0.3088 | 0.4844 |
| target_only | content_direct | 50.0000 | 1.0000 | — | 0.1850 | 0.3750 |
| target_only | none_cf20_scored | 20.0000 | 0.5938 | 0.8972 | 0.2564 | 0.4062 |
| target_only | none_content20_scored | 20.0000 | 0.5938 | 0.9056 | 0.1405 | 0.2969 |
| target_only | summary_cf20_plain | 20.0000 | 0.5938 | 0.7036 | 0.1360 | 0.3438 |
| target_only | summary_cf20_scored | 20.0000 | 0.5938 | 0.8240 | 0.2133 | 0.3125 |
| target_only | summary_cf20_shuffled | 20.0000 | 0.5938 | 0.7622 | 0.2152 | 0.4531 |
| target_only | summary_full50 | 50.0000 | 1.0000 | 0.8578 | 0.1295 | 0.2344 |
| target_only | summary_random20_plain | 20.0000 | 0.4531 | 0.7142 | 0.1137 | 0.2656 |
| target_only | target_summary_cf20_scored | 20.0000 | 0.5938 | 0.8240 | 0.2133 | 0.3125 |

## Broader offline test cohort

Only validation requests selected the source weight; all reported test requests were held out from that selection, and evaluation users were excluded from collaborative training. We report both sampled50 and full target-domain catalog metrics. No LLM was evaluated over the full catalog.

| method | source_weight | n | users | ndcg_at_10 | recall_at_10 | full_ndcg_at_10 | full_recall_at_10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cf | 0 | 613 | 526 | 0.2583 | 0.4731 | 0.0043 | 0.0114 |
| cf | 0.1000 | 613 | 526 | 0.2615 | 0.4747 | 0.0038 | 0.0098 |
| cf | 1 | 613 | 526 | 0.2592 | 0.4812 | 0.0019 | 0.0049 |
| content | 0 | 613 | 526 | 0.2214 | 0.4144 | 0.0049 | 0.0098 |
| content | 1 | 613 | 526 | 0.2080 | 0.4029 | 0.0033 | 0.0082 |
| popularity | 0 | 613 | 526 | 0.1343 | 0.2692 | 0.0044 | 0.0114 |

Validation-selected weights: cf=0.1, content=0.

The paper's authoritative offline paired intervals and independent score verification are in [OFFLINE_FINDINGS.md](OFFLINE_FINDINGS.md) and offline_analysis.json, generated by scripts/analyze_offline.py with bootstrap seed 1105 and 2,000 draws. The auxiliary offline_test_effects.csv produced here uses seed 2026; minor endpoint differences are Monte Carlo variation. Use the authoritative offline analysis when quoting paper intervals.

## Interpretation limits

This study evaluates static evidence access and controlled ranking, not autonomous planning. Tool scores use offline collaborative priors; content-LSA controls are weaker than modern large semantic encoders. Same-platform cross-domain histories do not establish cross-platform generalization. The target is the next observed review and may have a low rating. Untimed metadata and whole-period 5-core filtering remain dataset limitations. A single 3B model and a stratified 64-user subset constrain generalization. One query cap with differing realized consumption is not a full budget sweep; quality-versus-token figures show measured operating points.
