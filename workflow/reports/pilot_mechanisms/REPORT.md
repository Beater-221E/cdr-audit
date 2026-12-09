# Existing pilot mechanism audit

Observed 3B pilot only: 16 targets from 16 independent users, paired history settings, 50 candidates, 2400 query-token cap. Verified 288 actual call input-token counts against the local tokenizer. No LLM generations were performed.

## Exact token decomposition

Components sum exactly to each observed query total. Candidate payload includes IDs and, for tools, scores. Scaffold includes chat framing and repeated protocol instructions. The attribution order is scaffold, memory, then candidate payload; boundary tokenization is included in each marginal contribution.

| setting | method | scaffold | memory | candidate_payload | output | total |
| --- | --- | --- | --- | --- | --- | --- |
| cross_domain | agent_cf | 270.0000 | 0.0000 | 852.6875 | 58.0000 | 1180.6875 |
| cross_domain | agent_summary_cf | 270.0000 | 102.0000 | 852.6875 | 58.0000 | 1282.6875 |
| cross_domain | agent_summary_content | 270.0000 | 102.0000 | 860.6250 | 58.0000 | 1290.6250 |
| cross_domain | llm_summary | 75.0000 | 51.0000 | 1587.8125 | 41.5000 | 1755.3125 |
| target_only | agent_cf | 270.0000 | 0.0000 | 856.3750 | 58.0000 | 1184.3750 |
| target_only | agent_summary_cf | 270.0000 | 104.2500 | 856.3750 | 58.8125 | 1289.4375 |
| target_only | agent_summary_content | 270.0000 | 104.2500 | 856.8750 | 58.0000 | 1289.1250 |
| target_only | llm_summary | 75.0000 | 52.1250 | 1587.8125 | 44.0000 | 1758.9375 |

## Candidate-count confound

Token-only counterfactual: replace the 50-candidate catalog in the original one-call summary prompt with the CF top20 catalog, retaining summary, template, IDs, and metadata. These are exact token counts of reconstructed prompts, not new model predictions. No quality value is imputed.

| setting | original50_input | counterfactual20_input | catalog50_to_20_saving | observed_total_query_saving | agent_input_extra_over_same20 |
| --- | --- | --- | --- | --- | --- |
| cross_domain | 1713.8125 | 758.6875 | 955.1250 | 472.6250 | 466.0000 |
| target_only | 1714.9375 | 763.5000 | 951.4375 | 469.5000 | 467.1250 |

The observed query saving cannot be attributed to replacing text memory with behavior memory: both compared methods use the same summary, while tool methods repeat it. Candidate reduction saves more input tokens than the net saving; tool orchestration and scores consume some of that saving. A matched-shortlist actual LLM experiment is needed before a memory-efficiency claim.

## Does reranking add value?

Lost and gained hits are rates over all requests, so multiplying by n recovers counts. Shortlist hit is the maximum achievable Recall@10 if a reranker could perfectly identify a target present in top20.

| setting | method | n | shortlist_hit | direct_hit | agent_hit | lost_hit | gained_hit | top10_overlap | exact_top10 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cross_domain | agent_cf | 16 | 0.5625 | 0.4375 | 0.3750 | 0.0625 | 0.0000 | 0.7625 | 0.2500 |
| cross_domain | agent_summary_cf | 16 | 0.5625 | 0.4375 | 0.3750 | 0.0625 | 0.0000 | 0.7563 | 0.1250 |
| cross_domain | agent_summary_content | 16 | 0.6250 | 0.4375 | 0.3750 | 0.0625 | 0.0000 | 0.7375 | 0.2500 |
| target_only | agent_cf | 16 | 0.5625 | 0.4375 | 0.3125 | 0.1250 | 0.0000 | 0.6875 | 0.1250 |
| target_only | agent_summary_cf | 16 | 0.5625 | 0.4375 | 0.3125 | 0.1875 | 0.0625 | 0.5063 | 0.0000 |
| target_only | agent_summary_content | 16 | 0.6875 | 0.3750 | 0.3750 | 0.1875 | 0.1875 | 0.6750 | 0.0625 |

Analytic random-ranking references (not LLM runs): uniform ranking of all 50 candidates has expected Recall@10=0.2 and NDCG@10=0.0909. Uniform ranking of each actual top20 shortlist has the following expectation, averaged over whether the target was retrieved. This reference isolates the advantage supplied by retrieval alone.

| setting | method | random_shortlist_expected_recall | random_shortlist_expected_ndcg | agent_hit | agent_ndcg |
| --- | --- | --- | --- | --- | --- |
| cross_domain | agent_cf | 0.2812 | 0.1278 | 0.3750 | 0.1833 |
| cross_domain | agent_summary_cf | 0.2812 | 0.1278 | 0.3750 | 0.1901 |
| cross_domain | agent_summary_content | 0.3125 | 0.1420 | 0.3750 | 0.2522 |
| target_only | agent_cf | 0.2812 | 0.1278 | 0.3125 | 0.1684 |
| target_only | agent_summary_cf | 0.2812 | 0.1278 | 0.3125 | 0.1392 |
| target_only | agent_summary_content | 0.3438 | 0.1562 | 0.3750 | 0.1507 |

## Output-order diagnostics

Order-monotonic is the fraction of output-item pairs agreeing with ascending candidate alias / descending tool score. It measures observed order preservation, not causal position bias; establish causality with a randomized presentation-order experiment. Uniform random selection of 10 among 50 has expected mean selected position 25.5.

| setting | method | selected_alias_mean | alias_order_monotonic | tool_order_monotonic | alias_sorted |
| --- | --- | --- | --- | --- | --- |
| cross_domain | agent_cf | 25.5500 | 0.5056 | 0.9903 | 0.0000 |
| cross_domain | agent_summary_cf | 26.1000 | 0.5069 | 0.9972 | 0.0000 |
| cross_domain | agent_summary_content | 25.3000 | 0.5111 | 0.9806 | 0.0000 |
| cross_domain | llm_raw | 22.5312 | 0.9444 | None | 0.6250 |
| cross_domain | llm_retrieval | 24.6250 | 0.8500 | None | 0.2500 |
| cross_domain | llm_summary | 22.4688 | 0.9139 | None | 0.4375 |
| target_only | agent_cf | 24.3125 | 0.4708 | 0.9917 | 0.0000 |
| target_only | agent_summary_cf | 24.9933 | 0.5067 | 0.9467 | 0.0625 |
| target_only | agent_summary_content | 25.9688 | 0.5306 | 0.9542 | 0.0000 |
| target_only | llm_raw | 23.5812 | 0.8403 | None | 0.3125 |
| target_only | llm_retrieval | 23.8188 | 0.8847 | None | 0.3750 |
| target_only | llm_summary | 20.7701 | 0.9205 | None | 0.6250 |

## Paired uncertainty

95% percentile bootstrap intervals (10,000 replicates, user clusters), without multiplicity adjustment. Small-sample exploratory diagnostics, not equivalence tests.

| setting | comparison | delta | ci_low | ci_high |
| --- | --- | --- | --- | --- |
| target_only | agent_summary_cf minus llm_summary | 0.0564 | -0.0755 | 0.1992 |
| target_only | agent_summary_cf minus cf_direct | -0.0830 | -0.1994 | 0.0201 |
| target_only | agent_summary_cf minus agent_cf | -0.0292 | -0.1266 | 0.0469 |
| target_only | cf_direct minus content_direct | 0.0128 | -0.1621 | 0.1947 |
| cross_domain | agent_summary_cf minus llm_summary | 0.1451 | 0.0422 | 0.2640 |
| cross_domain | agent_summary_cf minus cf_direct | -0.0312 | -0.0938 | 0.0000 |
| cross_domain | agent_summary_cf minus agent_cf | 0.0068 | -0.0938 | 0.1169 |
| cross_domain | cf_direct minus content_direct | -0.0266 | -0.2344 | 0.1730 |

## Cross-domain summary diagnostics

{
  "top20_overlap": 0.80625,
  "top10_overlap": 0.775,
  "same_top10": 0.0,
  "summaries_source_vocab_exceeds_target": 6,
  "latest_source_domain": 10
}

Source/target keyword counts in source_history.csv use a fixed transparent domain dictionary and are descriptive proxies; they do not prove semantic dilution. Complete actual summaries are retained for manual inspection. Cross-history outcomes cannot isolate summaries because tool states also change.

## Recommended scope and decisive followup

Frame the paper as a controlled study of where recommendation computation should occur under a language-context budget: history summarization, candidate retrieval, and optional language reranking. Avoid claiming autonomous-agent, cross-domain-transfer, cold-start, or collaborative-specific superiority. Report negative reranking results and query/build/update amortization honestly.

Run the same fixed CF top20 candidates through a one-call summary reranker, compare with the current two-call agent, and repeat with the same shortlist in a deterministic shuffled order. Keep original IDs, summaries, scores availability, model, and target fixed; shuffle alone must not alter tool direct predictions. This separates extra orchestration cost and order preservation from retrieval quality. A later same-interface content-retrieval control tests collaborative priors.
