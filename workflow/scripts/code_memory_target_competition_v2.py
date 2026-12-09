#!/usr/bin/env python3
"""Zero-call competition coding; frozen 56 cases, no fitting or resampling."""
import csv
import hashlib
import json
import math
import re
import shutil
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/memory_mechanism_v2'
ARCHIVE = OUT / 'amendments/competition_coding_2026-11-15'
EPS = 1e-12  # numeric equality tolerance, not a fitted substantive threshold


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def csv_read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def csv_write(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: 'NA' if v is None else v for k, v in r.items()} for r in rows)


def js(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def val(v):
    return None if v in ('', 'NA', None) else float(v)


def normalize(s):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', s).casefold()))


def exact_entity(a, b, category=False):
    if not a or not b or a == 'NA' or b == 'NA':
        return 'U'
    if category:
        if len(a) >= 100 or len(b) >= 100:
            return 'U'
        a, b = a.split('>')[-1], b.split('>')[-1]
    a, b = normalize(a), normalize(b)
    if len(a) < 3 or len(b) < 3:
        return 'U'
    return 'Yes' if a == b else 'No'


def main():
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    for name in ['loss_path_taxonomy.csv', 'loss_path_summary.md', 'mechanism_report_v2.md',
                 'pre_analysis_plan_v2.md', 'decision.md', 'README.md', 'STATUS.json',
                 'output_manifest.json', 'scripts_manifest.json', 'execution_readiness.json']:
        dest = ARCHIVE / name
        if not dest.exists():
            shutil.copyfile(OUT / name, dest)
    base = ARCHIVE / 'loss_path_taxonomy.csv'
    taxonomy = csv_read(base)
    ids = {r['user_id'] for r in taxonomy}
    assert len(taxonomy) == len(ids) == 56
    plan = {
        'status': 'OFFLINE_POST_HOC_DESCRIPTION_ONLY', 'model_calls': 0,
        'frame': 'unchanged archived56:lost24/gained8/matchedNDCG-unchanged24',
        'known_results': 'v1 and previous v2 findings already known; not a preregistration of old outcomes',
        'no_new_hypothesis_tests_or_CI': True, 'no_global_mediator_fit': True,
        'cf_advantage': 'rank_CF(target)-rank_CF(competitor); positive favors competitor',
        'F_proxy_margin': 'sim(F,competitor)-sim(F,target)',
        'M_proxy_margin': 'sim(M,competitor)-sim(M,target)',
        'M_new_direction': 'M_proxy_margin>eps and F_proxy_margin<=eps',
        'delta_proxy_margin': 'M_proxy_margin-F_proxy_margin; descriptive across-query geometry only',
        'joint_code': 'CF+M_proxy / CF_only / M_proxy_only / neither_measured_advantage; not mechanisms',
        'target_self_rows': 'retained for swaps but excluded from competitor denominators',
        'zero_swap_users': 'preserved with NA competitor summaries; not zero evidence',
        'aggregate': 'first user means/proportions; then group mean, plus descriptive pooled counts separately',
        'same_category_rule': 'normalized complete last category component, capped fields U',
        'not_identifiable': 'unique displacing item, random replacement, reader internal score or mediator',
        'numeric_tolerance': EPS,
    }
    js('competition_analysis_plan.json', plan)
    inputs = {str(base.relative_to(ROOT)): sha(base)}
    for name in ['sample_manifest.csv', 'technical_sample_manifest.csv', 'matching_pairs.csv']:
        p = OUT / name
        inputs[str(p.relative_to(ROOT))] = sha(p)
    candidates_path = ROOT / 'reports/memory_mechanism_v1/candidate_table.csv'
    inputs[str(candidates_path.relative_to(ROOT))] = sha(candidates_path)
    candidates = defaultdict(dict)
    membership = defaultdict(lambda: defaultdict(set))
    total_rows = 0
    with candidates_path.open(newline='') as f:
        for c in csv.DictReader(f):
            total_rows += 1
            if c['user_id'] not in ids or c['condition'] not in ('LF', 'LM') or c['candidate_pool'] != 'original':
                continue
            uid, alias, arm = c['user_id'], c['alias'], c['condition']
            if arm == 'LF':
                candidates[uid][alias] = c
            if c['included_top10'] == '1':
                membership[uid][arm].add(alias)
    assert total_rows == 452400
    assert all(len(candidates[u]) == 50 and len(membership[u]['LF']) == len(membership[u]['LM']) == 10 for u in ids)
    pairs, per_user = [], []
    for tr in taxonomy:
        u, ta = tr['user_id'], tr['target_alias']
        target = candidates[u][ta]
        assert target['target_flag'] == '1'
        inc = membership[u]['LM'] - membership[u]['LF']
        dec = membership[u]['LF'] - membership[u]['LM']
        assert inc == set(json.loads(tr['swapped_in_aliases'])) and dec == set(json.loads(tr['swapped_out_aliases']))
        tr['swapped_in_item'] = json.dumps([candidates[u][a]['item_id'] for a in sorted(inc)])
        tr['swapped_out_item'] = json.dumps([candidates[u][a]['item_id'] for a in sorted(dec)])
        ranks = {}
        for rep in ('F', 'M'):
            scorekey = 'sim_to_' + rep
            if all(val(c[scorekey]) is not None for c in candidates[u].values()):
                ranks[rep] = {a: 1 + sum(float(c2[scorekey]) > float(c[scorekey]) + EPS for c2 in candidates[u].values())
                              for a, c in candidates[u].items()}
        for direction, aliases in [('in', inc), ('out', dec)]:
            for alias in sorted(aliases):
                c = candidates[u][alias]
                selfrow = alias == ta
                cf = int(target['cf_rank']) - int(c['cf_rank'])
                margins = {rep: None if val(c['sim_to_' + rep]) is None or val(target['sim_to_' + rep]) is None
                           else float(c['sim_to_' + rep]) - float(target['sim_to_' + rep]) for rep in ('F', 'M')}
                f, m = margins['F'], margins['M']
                cfplus = cf > 0
                mplus = None if m is None else m > EPS
                fplus = None if f is None else f > EPS
                code = ('target_self' if selfrow else 'unknown_proxy' if mplus is None else
                        'CF_and_M_proxy' if cfplus and mplus else 'CF_only' if cfplus else
                        'M_proxy_only' if mplus else 'neither_measured_advantage')
                pairs.append({
                    'user_id': u, 'case_group': tr['case_group'], 'primary_path': tr['primary_path'],
                    'target_domain': tr['target_domain'], 'swap_direction': direction,
                    'candidate_alias': alias, 'candidate_item_id': c['item_id'], 'target_alias': ta,
                    'target_item_id': target['item_id'], 'candidate_is_target': selfrow,
                    'candidate_cf_rank': int(c['cf_rank']), 'target_cf_rank': int(target['cf_rank']),
                    'cf_rank_advantage_over_target': cf, 'cf_better_than_target': cfplus,
                    'candidate_brand': c['candidate_brand'], 'target_brand': target['candidate_brand'],
                    'same_target_brand': exact_entity(c['candidate_brand'], target['candidate_brand']),
                    'candidate_category': c['candidate_category'], 'target_category': target['candidate_category'],
                    'same_target_category_leaf': exact_entity(c['candidate_category'], target['candidate_category'], True),
                    'candidate_sim_F': val(c['sim_to_F']), 'target_sim_F': val(target['sim_to_F']),
                    'candidate_sim_M': val(c['sim_to_M']), 'target_sim_M': val(target['sim_to_M']),
                    'F_proxy_margin_over_target': f, 'M_proxy_margin_over_target': m,
                    'F_proxy_better_than_target': fplus, 'M_proxy_better_than_target': mplus,
                    'M_proxy_advantage_new_vs_F': None if f is None or m is None else mplus and not fplus,
                    'proxy_margin_change_M_minus_F': None if f is None or m is None else m - f,
                    'F_dense_rank_advantage_over_target': None if 'F' not in ranks else ranks['F'][ta] - ranks['F'][alias],
                    'M_dense_rank_advantage_over_target': None if 'M' not in ranks else ranks['M'][ta] - ranks['M'][alias],
                    'competition_code': code,
                    'identifiable_displacer': 'NO', 'randomness_classification': 'NOT_IDENTIFIED',
                })
        q = [p for p in pairs if p['user_id'] == u and p['swap_direction'] == 'in' and not p['candidate_is_target']]
        def avg(k):
            v = [p[k] for p in q if p[k] is not None]
            return sum(v) / len(v) if v else None
        ur = {'user_id': u, 'case_group': tr['case_group'], 'primary_path': tr['primary_path'],
              'target_domain': tr['target_domain'], 'n_swap_in_all': len(inc), 'n_competitor_swap_in': len(q),
              'target_was_swapped_in': ta in inc, 'target_was_swapped_out': ta in dec,
              'any_cf_better': any(p['cf_better_than_target'] for p in q) if q else None,
              'any_M_proxy_better': any(p['M_proxy_better_than_target'] for p in q) if q else None,
              'any_M_new_vs_F': any(p['M_proxy_advantage_new_vs_F'] for p in q) if q else None,
              'frac_cf_better': avg('cf_better_than_target'), 'frac_M_proxy_better': avg('M_proxy_better_than_target'),
              'frac_F_proxy_better': avg('F_proxy_better_than_target'), 'frac_M_new_vs_F': avg('M_proxy_advantage_new_vs_F'),
              'mean_cf_advantage': avg('cf_rank_advantage_over_target'),
              'mean_F_proxy_margin': avg('F_proxy_margin_over_target'), 'mean_M_proxy_margin': avg('M_proxy_margin_over_target'),
              'mean_proxy_margin_change': avg('proxy_margin_change_M_minus_F'),
              'competition_codes': json.dumps(dict(Counter(p['competition_code'] for p in q)), sort_keys=True)}
        per_user.append(ur)
        tr['competition_cf_better_fraction'] = ur['frac_cf_better']
        tr['competition_M_better_fraction'] = ur['frac_M_proxy_better']
        tr['competition_M_new_vs_F_fraction'] = ur['frac_M_new_vs_F']
    csv_write('target_competition_pairs.csv', pairs)
    csv_write('target_competition_by_user.csv', per_user)
    csv_write('loss_path_taxonomy.csv', taxonomy)
    groups = [('lost_all', lambda u: u['case_group'] == 'lost'),
              ('strong_CF_supported', lambda u: u['primary_path'] == 'strong_CF_supported'),
              ('boundary_CF_supported', lambda u: u['primary_path'] == 'boundary_CF_supported'),
              ('rescue_failure', lambda u: u['primary_path'] == 'rescue_failure'),
              ('gained', lambda u: u['case_group'] == 'gained'),
              ('matched_unchanged', lambda u: u['case_group'] == 'unchanged')]
    grouped = []
    for label, select in groups:
        g = [u for u in per_user if select(u)]
        contributing = [u for u in g if u['n_competitor_swap_in'] > 0]
        def mean(k):
            v = [u[k] for u in contributing if u[k] is not None]
            return sum(v)/len(v) if v else None
        gid = {u['user_id'] for u in g}
        comp = [p for p in pairs if p['user_id'] in gid and p['swap_direction'] == 'in' and not p['candidate_is_target']]
        grouped.append({'group': label, 'users': len(g), 'users_with_competitor_swap_in': len(contributing),
                        'pooled_in_competitors_descriptive_only': len(comp),
                        'users_any_cf_better': sum(bool(u['any_cf_better']) for u in contributing),
                        'users_any_M_proxy_better': sum(bool(u['any_M_proxy_better']) for u in contributing),
                        'users_any_M_new_vs_F': sum(bool(u['any_M_new_vs_F']) for u in contributing),
                        'user_mean_cf_better_fraction': mean('frac_cf_better'),
                        'user_mean_M_proxy_better_fraction': mean('frac_M_proxy_better'),
                        'user_mean_F_proxy_better_fraction': mean('frac_F_proxy_better'),
                        'user_mean_M_new_vs_F_fraction': mean('frac_M_new_vs_F'),
                        'user_mean_cf_advantage': mean('mean_cf_advantage'),
                        'user_mean_F_proxy_margin': mean('mean_F_proxy_margin'),
                        'user_mean_M_proxy_margin': mean('mean_M_proxy_margin'),
                        'pooled_joint_codes_not_independent_samples': json.dumps(dict(Counter(p['competition_code'] for p in comp)), sort_keys=True)})
    csv_write('target_competition_summary.csv', grouped)

    # Independent check: original JSON rankings + corrected saved dense scores, not CSV inclusion/similarity.
    fusion_path = ROOT / 'runs/memory_revision_v1/encoder/fusion_confirmation.json'
    inputs[str(fusion_path.relative_to(ROOT))] = sha(fusion_path)
    fusion = {r['user_id']: r for r in json.loads(fusion_path.read_text()) if r['user_id'] in ids}
    prep_path = ROOT / 'runs/cross_domain_memory_use_v1/prepared/confirmation.json'
    inputs[str(prep_path.relative_to(ROOT))] = sha(prep_path)
    prep = {r['user_id']: r for r in json.loads(prep_path.read_text()) if r['user_id'] in ids}
    raw = defaultdict(dict)
    folder = ROOT / 'runs/cross_domain_memory_use_v1/reader/confirmation/readers'
    for arm in ['LF', 'LM']:
        for p in folder.glob('*__' + arm + '.json'):
            d = json.loads(p.read_text())
            if d['user_id'] in ids:
                raw[d['user_id']][arm] = set(d['ranking'])
                inputs[str(p.relative_to(ROOT))] = sha(p)
    expected, observed = set(), set()
    for uid in ids:
        for direction, aa, bb in [('in', 'LM', 'LF'), ('out', 'LF', 'LM')]:
            expected.update((uid, direction, a) for a in raw[uid][aa] - raw[uid][bb])
    maxerr = 0.
    for row in pairs:
        uid, alias, ta = row['user_id'], row['candidate_alias'], row['target_alias']
        observed.add((uid, row['swap_direction'], alias))
        lookup = {c['alias']: c for c in prep[uid]['candidates']}
        assert lookup[ta]['item_id'] == prep[uid]['target_item_id']
        assert row['candidate_item_id'] == lookup[alias]['item_id']
        assert row['cf_rank_advantage_over_target'] == lookup[ta]['cf_rank'] - lookup[alias]['cf_rank']
        for rep in ['F', 'M']:
            ds = fusion[uid]['dense_scores'][rep]
            error = abs(row[rep + '_proxy_margin_over_target'] - (ds[alias] - ds[ta]))
            maxerr = max(maxerr, error)
            assert error < 1e-10
    assert expected == observed and len(observed) == len(pairs)
    assert [r['user_id'] for r in taxonomy] == [r['user_id'] for r in csv_read(base)]
    original = csv_read(base)
    assert all(all(str(a[k]) == str(b[k]) for k in b) for a, b in zip(taxonomy, original))
    js('competition_input_manifest.json', inputs)
    js('competition_validation.json', {'status': 'PASS', 'model_calls': 0, 'frozen_cases': 56,
       'swap_rows': len(pairs), 'raw_swap_sets_exact': True, 'max_dense_margin_error': maxerr,
       'old_taxonomy_fields_unchanged': True, 'sample_lists_unchanged': True,
       'independent_sources': 'raw LF/LM rankings; prepared CF; corrected fusion dense_scores',
       'human_review': 'NOT_DONE', 'randomness_or_causal_displacer': 'NOT_IDENTIFIED'})
    print(json.dumps({'status': 'PASS', 'model_calls': 0, 'swap_rows': len(pairs), 'summary': grouped}, ensure_ascii=False))


if __name__ == '__main__':
    main()
