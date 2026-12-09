"""Post-hoc, zero-inference decomposition. Never edits frozen study files."""
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/summary_mechanism_reassessment_20261115'
METRICS = ROOT / 'reports/memory_revision_v1/per_user.csv'
P2 = ROOT / 'runs/memory_boundary_supplement_v1/p2_cf_fields/analysis.json'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def decompose(rows, a, b):
    both = [r for r in rows if float(r[a + '_hr10']) and float(r[b + '_hr10'])]
    gain = [r for r in rows if float(r[a + '_hr10']) and not float(r[b + '_hr10'])]
    lost = [r for r in rows if not float(r[a + '_hr10']) and float(r[b + '_hr10'])]
    delta = lambda r: float(r[a + '_ndcg10']) - float(r[b + '_ndcg10'])
    contributions = [sum(map(delta, x)) / len(rows) for x in [both, gain, lost]]
    total = sum(map(delta, rows)) / len(rows)
    assert abs(sum(contributions) - total) < 1e-12
    return {
        'contrast': a + '-' + b, 'n': len(rows),
        'both_hit': len(both), 'gained': len(gain), 'lost': len(lost),
        'both_miss': len(rows) - len(both) - len(gain) - len(lost),
        'common_hit_conditional_mean': sum(map(delta, both)) / len(both),
        'common_hit_full_cohort_contribution': contributions[0],
        'gain_full_cohort_contribution': contributions[1],
        'loss_full_cohort_contribution': contributions[2], 'total_ndcg_difference': total,
        'common_hit_rank_unchanged': sum(delta(r) == 0 for r in both),
        'common_hit_rank_improved': sum(delta(r) > 0 for r in both),
        'common_hit_rank_worsened': sum(delta(r) < 0 for r in both),
    }


def main():
    rows = list(csv.DictReader(METRICS.open()))
    assert len(rows) == 840
    contrasts = [('LM', 'LF'), ('LM', 'L0'), ('LF', 'L0'), ('LM', 'LD'), ('LM_hard5', 'LF_hard5')]
    decompositions = [decompose(rows, a, b) for a, b in contrasts]
    strata = {}
    for hit in [True, False]:
        subset = [r for r in rows if bool(float(r['C_hr10'])) == hit]
        result = decompose(subset, 'LM', 'LF')
        lf_hits = sum(float(r['LF_hr10']) for r in subset)
        lf_misses = len(subset) - lf_hits
        result.update(lf_hits_at_risk=lf_hits, lf_misses_available=lf_misses,
                      loss_fraction_of_lf_hits=result['lost'] / lf_hits,
                      gain_fraction_of_lf_misses=result['gained'] / lf_misses)
        strata['CF_hit' if hit else 'CF_miss'] = result

    # Verify saved rankings for every user whose LM/LF NDCG differs (90 users).
    # Equal-metric users and the other contrasts use the previously independently
    # checked per-user metrics, not a new full raw-ranking audit here.
    original = read(ROOT / 'runs/cross_domain_memory_use_v1/prepared/confirmation.json')
    prepared = {r['user_id']: r for r in original}
    changed = {r['user_id']: r for r in rows if float(r['LM_ndcg10']) != float(r['LF_ndcg10'])}
    found, ranks, raw_hashes = set(), {}, {}
    for path in (ROOT / 'runs/cross_domain_memory_use_v1/reader/confirmation/readers').glob('*.json'):
        if not (path.name.endswith('__LF.json') or path.name.endswith('__LM.json')):
            continue
        record = read(path)
        uid, condition = record['user_id'], record['condition']
        if uid not in changed:
            continue
        row = prepared[uid]
        alias = next(c['alias'] for c in row['candidates'] if c['item_id'] == row['target_item_id'])
        ranking = record['ranking'][:10]
        rank = ranking.index(alias) + 1 if alias in ranking else None
        value = 1 / math.log2(rank + 1) if rank else 0.
        assert abs(value - float(changed[uid][condition + '_ndcg10'])) < 1e-12
        ranks[uid, condition] = rank
        found.add((uid, condition))
        raw_hashes[str(path.relative_to(ROOT))] = digest(path)
    assert len(found) == 2 * len(changed)
    gained = [r for r in rows if float(r['LM_hr10']) and not float(r['LF_hr10'])]
    lost = [r for r in rows if not float(r['LM_hr10']) and float(r['LF_hr10'])]
    cf_rank = lambda r: next(c['cf_rank'] for c in prepared[r['user_id']]['candidates']
                            if c['item_id'] == prepared[r['user_id']]['target_item_id'])
    rank_checks = {
        'raw_records_verified': len(found), 'metric_mismatches': 0,
        'scope': 'Both saved LF/LM rankings for all 90 users with unequal LM/LF NDCG.',
        'gained_target_ranks': sorted(ranks[r['user_id'], 'LM'] for r in gained),
        'lost_target_facts_ranks': sorted(ranks[r['user_id'], 'LF'] for r in lost),
        'lost_target_cf_ranks': sorted(cf_rank(r) for r in lost),
    }
    p2 = read(P2)
    proxy = {}
    for metric in ['hr10', 'ndcg10']:
        values = [r['contrasts']['interaction_LM_minus_LF'][metric] for r in p2['per_user']]
        sd = statistics.stdev(values)
        proxy[metric] = {
            'observed_p2_interaction': statistics.mean(values), 'paired_sd': sd,
            'iid_normal_95_halfwidth_n840': 1.959964 * sd / math.sqrt(len(values)),
            'iid_normal_80pct_sample_size_at_effect_0_01': math.ceil(((1.959964 + .841621) * sd / .01) ** 2),
        }
    report = {
        'schema': 'memory-mechanism-reassessment-v1', 'status': 'posthoc_diagnostic_only',
        'new_model_calls': 0, 'frozen_study_modified': False,
        'sources': {str(p.relative_to(ROOT)): digest(p) for p in [METRICS, P2]},
        'decompositions': decompositions, 'cf_strata': strata, 'saved_rank_verification': rank_checks,
        'precision_proxy_from_different_intervention': proxy,
        'precision_limit': 'CF-field removal is not order randomization; iid approximations omit clustering and are not power guarantees for E1.',
        'attachment_corrections': [
            'Common-hit conditional means cannot be added directly to full-cohort gain/loss contributions.',
            'For LM-LF, common-hit ranks improve in 30 and worsen in 28; the attachment reverses these counts.',
            'Net top10 membership decomposition is descriptive, not causal identification of CF anchoring.',
        ],
        'not_performed': ['new model inference', 'new semantic embedding', 'full swap semantic audit',
                          'new AI or human labeling', 'original global server log reconciliation'],
        'raw_record_hashes': raw_hashes,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'diagnostics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    with (OUT / 'decomposition.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decompositions[0]))
        writer.writeheader()
        writer.writerows(decompositions)
    print(json.dumps({k: v for k, v in report.items() if k not in ['raw_record_hashes']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
