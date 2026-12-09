#!/usr/bin/env python3
"""CPU-only independent assessment of frozen discovery-v3 evidence."""
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = [
    'reports/discovery_v3/length_control/logical_results.json',
    'reports/discovery_v3/length_control/summary.json',
    'reports/discovery_v3/length_control/contrasts.json',
    'reports/discovery_v3/length_control/audit.json',
    'reports/discovery_v3/llm/contrasts.json',
    'reports/discovery_v3/llm/behavior.json',
    'reports/discovery_v3/llm/metadata_interaction_followup.json',
    'runs/mechanism_v2/backend_interface/fusion_diagnostic.json',
    'runs/mechanism_v2/backend_interface/analysis.json',
    'runs/discovery_v3/llm/prepared/reused_cases.json',
    'runs/discovery_v3/llm/prepared/cases.json',
    'runs/discovery_v3/length_control/prepared/cases.json',
]


def read(path):
    return json.loads((ROOT / path).read_text())


def exact_signflip_validation(differences, family):
    """Enumerate all sign flips exactly on the observed binary float inputs."""
    nonzero = [d for d in differences if abs(d) > 1e-12]
    ratios = [d.as_integer_ratio() for d in nonzero]
    # Float denominators are powers of two. Common-denominator integer sums
    # eliminate Gray-code accumulation error, including exact boundary ties.
    scale = max(denominator for _, denominator in ratios)
    integers = [numerator * (scale // denominator) for numerator, denominator in ratios]
    observed = abs(sum(integers))
    thresholds = {str(t): observed - math.floor(t * scale) for t in [0.0, 1e-12]}
    counts = {key: 0 for key in thresholds}
    boundary_equal = 0
    current_sum = -sum(integers)
    previous_gray = 0
    configurations = 1 << len(nonzero)
    for mask in range(configurations):
        if mask:
            gray = mask ^ (mask >> 1)
            changed = gray ^ previous_gray
            index = changed.bit_length() - 1
            current_sum += (2 if gray & changed else -2) * integers[index]
            previous_gray = gray
        statistic = abs(current_sum)
        for tolerance, threshold in thresholds.items():
            counts[tolerance] += statistic >= threshold
        boundary_equal += statistic == observed
    others = [r for r in family if not (r['reader'] == 'qwen7b' and r['contrast'] == 'AB_padded_minus_aligned' and r['metric'] == 'ndcg_at_10')]
    assert len(others) == 43
    exact_p = counts['0.0'] / configurations
    return {
        'contrast': '7B_AB_aligned_minus_padded', 'metric': 'ndcg_at_10',
        'unit': 'independent user, 64 total; 45 zero differences do not affect the sign distribution',
        'nonzero_users': len(nonzero), 'configurations': configurations,
        'statistic': 'absolute sum of signed paired differences; equivalent to absolute paired mean because n is fixed',
        'arithmetic': 'Exact integers after converting each binary float with as_integer_ratio to a common power-of-two denominator; Gray-code enumeration changes one sign per step.',
        'integer_common_denominator': scale, 'absolute_observed_sum': observed / scale,
        'extreme_counts_by_sum_tolerance': counts, 'exact_boundary_equal_count': boundary_equal,
        'exact_p_by_sum_tolerance': {t: count / configurations for t, count in counts.items()},
        'tolerance_stable': len(set(counts.values())) == 1,
        'minimum_remaining_reported_mc_p': min(r['p_signflip_two_sided'] for r in others),
        'still_smallest_against_remaining_reported_family_p': all(exact_p < r['p_signflip_two_sided'] for r in others),
        'family_size': 44, 'bonferroni44_exact_p': min(1.0, 44 * exact_p),
        'holm_first_step_if_remaining_reported_p_retained': min(1.0, 44 * exact_p),
        'interpretation': 'The original Monte Carlo estimate .0010499475 and Holm44 .04619769 are retained in their original table. Exact enumeration gives p=.0008811951 and Bonferroni44=.03877258, also the first Holm step when the other reported p values are retained. This validates the threshold crossing for this one post-scan comparison; it does not repair adaptive cohort selection or make the entire44-test table exact.'
    }


def main():
    rows = read(SOURCES[0])
    keyed = {(r['request_id'], r['method']): r for r in rows if r['reader'] == 'qwen7b'}
    users = sorted({key[0] for key in keyed})
    assert len(users) == 64
    diagnostics = []
    normal = statistics.NormalDist()
    for mode in ['padded', 'permuted', 'omitted']:
        differences = [keyed[(u, 'd2_AB_aligned')]['ndcg_at_10'] - keyed[(u, 'd2_AB_' + mode)]['ndcg_at_10'] for u in users]
        total = sum(differences)
        sd = statistics.stdev(differences)
        planning = []
        for alpha in [0.05, 0.025]:
            for minimum_effect in [0.03, 0.05]:
                n = math.ceil(((normal.inv_cdf(1-alpha/2) + normal.inv_cdf(0.8)) * sd / minimum_effect) ** 2)
                planning.append({'two_sided_alpha': alpha, 'power': 0.8, 'prespecified_minimum_ndcg_effect': minimum_effect, 'approximate_independent_users': n})
        diagnostics.append({
            'contrast': '7B_AB_aligned_minus_' + mode,
            'users': len(users), 'mean': total / len(users), 'paired_sd': sd,
            'wins': sum(d > 1e-12 for d in differences),
            'ties': sum(abs(d) <= 1e-12 for d in differences),
            'losses': sum(d < -1e-12 for d in differences),
            'leave_one_user_out_mean_range': [min((total-d)/63 for d in differences), max((total-d)/63 for d in differences)],
            'planning': planning,
        })
    cases = {}
    for source in SOURCES[-3:]:
        for case in read(source):
            if case['method'].startswith('d2_'):
                key = (case['request_id'], case['method'])
                assert key not in cases
                cases[key] = case
    checks = 0
    for u in users:
        for pair in ['AA', 'AB', 'BA', 'BB']:
            baseline = cases[(u, 'd2_' + pair + '_aligned')]
            for mode in ['omitted', 'permuted', 'padded']:
                c = cases[(u, 'd2_' + pair + '_' + mode)]
                for field in ['visible_ids', 'visible_scores', 'allowed_aliases', 'alias_to_item', 'history_sha256', 'target_id', 'memory_text', 'memory', 'candidates_sha256']:
                    assert c[field] == baseline[field], (u, pair, mode, field)
                    checks += 1
                assert c['messages'][0] == baseline['messages'][0]
                assert c['memory'] == 'none'
                if mode == 'padded':
                    assert c['prepared_input_tokens'] == baseline['prepared_input_tokens']
    assert len({cases[(u, 'd2_AB_aligned')]['user_id'] for u in users}) == 64
    contrasts = [r for r in read(SOURCES[2]) if r['reader'] == 'qwen7b' and (r['contrast'] == 'AB_padded_minus_aligned' or r['contrast'] == 'crossed_minus_matched_padded_minus_aligned')]
    contrasts += [r for r in read(SOURCES[4]) if r['reader'] == 'qwen7b' and r.get('cohort') == 'all' and r['contrast'] in ['d2_AB_omitted_minus_aligned', 'd2_AB_permuted_minus_aligned', 'd2_aligned_crossed_minus_matched']]
    fusion = read(SOURCES[7])
    backend = read(SOURCES[8])
    ab_differences = [keyed[(u, 'd2_AB_aligned')]['ndcg_at_10'] - keyed[(u, 'd2_AB_padded')]['ndcg_at_10'] for u in users]
    output = {
        'status': 'Post-selection exploratory evidence assessment; no new model calls and no independent confirmation.',
        'source_sha256': {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES},
        'independent_control_checks': checks,
        'target_visible_users': sum(cases[(u, 'd2_AB_aligned')]['target_visible'] for u in users),
        'population': '64 old development users, one target-only request/user; two domains and short/long-history strata balanced; target-injected sampled50 pool filtered to clean SVD20. Not full-catalog retrieval.',
        'three_levels': [
            {'claim': 'Candidate presentation changes output rankings.', 'assessment': 'Supported descriptively on this fixed pilot. Under 7B AB, permuting descriptions changes the exact top10 order in all64 users and its set in63. This is behavioral sensitivity, not beneficial semantics.'},
            {'claim': 'Candidate text can change recommendation quality beyond total input length.', 'assessment': 'Supported only as an exploratory existence signal for 7B AB versus repeated unknown padding: NDCG difference +0.10718, corrected p=.04620 in the44-test post-scan family. Other cells/readers do not establish a general effect. Padding has its own semantic/distributional effects.'},
            {'claim': 'Correct semantic alignment arbitrates conflicting rank priors and improves recommendation.', 'assessment': 'Not established. Aligned-vs-permuted CI crosses0; crossed-vs-matched CI crosses0; equal-token metadata interaction fails its44-test Holm family. Significance in one cell and not another does not establish interaction.'},
        ],
        'candidate_text_summary': [r for r in read(SOURCES[1]) if r['reader'] == 'qwen7b' and r['source_pair'] == 'AB'],
        'selected_contrasts_original_orientation': contrasts,
        'user_influence_and_planning': diagnostics,
        'exact_signflip_validation': exact_signflip_validation(ab_differences, read(SOURCES[2])),
        'planning_method': 'n=ceil(((z_(1-alpha/2)+z_.8)*paired_SD/prespecified_minimum_effect)^2), normal approximation to a paired mean contrast. Independent users, not number of prompts. Pilot SD is from a selected and repeatedly inspected sample; these are planning approximations, not power guarantees. No use of observed .107 as the future effect. Does not power the source-by-text interaction or account for extra model families unless alpha is adjusted.',
        'cheap_baselines': backend['direct_summary'] + fusion['summary'],
        '7b_minus_fusion': [r for r in fusion['contrasts'] if r['reader'] == 'qwen7b'],
        'baseline_interpretation': 'Zero-LLM RRF60 NDCG .33785, Recall .484375 versus7B AB .36223/.5. Paired NDCG delta .02438 CI[-.01864,.06726]. No established incremental ranking benefit over fixed fusion, while the LLM uses mean939.109 input+61 output tokens. This challenges an efficacy/efficiency claim, not the existence of interface sensitivity.',
        'remaining_identification_limits': [
            'The length experiment was specified after observing prior cells. Holm44 controls only its declared family, not all adaptive searches over this reused cohort.',
            'D2 has no personal textual memory or current natural-language constraint. Personalization enters via selected candidates, order and scores. Candidate-text effects may reflect generic item/category priors, pretrained item familiarity, or placeholder response rather than semantic arbitration of user preference.',
            'The repeated unknown control matches each serialized candidate row and whole-chat token count but is one synthetic filler; alternative fillers/random strings and per-query description permutations are needed.',
            'Permutation holds the metadata multiset fixed, but need not match each original row length and represents corrupted item metadata. It tests item-text correspondence, not deployment quality.',
            'The two readers are the same Qwen2.5 family; this is not independent model-family replication.',
            'A single next-interaction label does not judge the relevance of every item; unobserved candidates are not proven irrelevant.',
        ],
        'minimum_defensible_statement': 'In an exploratory fixed-shortlist recommendation pilot, displayed ranking priors and candidate text jointly affect LLM outputs. One7B source combination shows a quality difference between real descriptions and length-matched padding. Correct semantic alignment, general source-conflict moderation, advantage over cheap fusion, and memory-efficiency benefits remain unconfirmed.',
        'decisive_next_experiment': 'Before reading new outcomes, freeze a disjoint user cohort, backend training/cutoffs, candidate50 and shortlist20, reader and system prompt, A/B order-by-score matrix, and metadata aligned/permuted/equal-token fillers. Use at least two fixed fillers and several label-blind description permutations; average their outcomes within user. Primary tests should be (1) aligned versus permuted on7B AB and (2) the aligned-vs-control source interaction, with explicit multiplicity; include RRF60, equal-rank/score fusion, content-aware cheap ranking and full-catalog shortlist coverage. Replicate a predeclared subset in an additional model family. Using the larger pilot SD, detecting an individual paired effect .03 at80% power and alpha .025 requires approximately734 independent users; interaction power requires its own variance estimate. A null/reversed new result should narrow the paper to an interface audit or stop the semantic-gain claim.'
    }
    out = ROOT / 'reports/novelty_assessment_v4/evidence.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'output': str(out), 'checks': checks, 'target_visible': output['target_visible_users'], 'diagnostics': diagnostics}, ensure_ascii=False))


if __name__ == '__main__':
    main()
