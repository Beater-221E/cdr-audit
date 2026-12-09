#!/usr/bin/env python3
"""Offline loss taxonomy and prospective sample frames. Never calls a model."""
import argparse
import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261111
SALT = 'memory_mechanism_v2_20261115'
BUCKETS = ['1-5', '6-10', '11-20', '21-50']


def digest(b):
    return hashlib.sha256(b).hexdigest()


def priority(*args):
    return digest('|'.join([SALT, *map(str, args)]).encode())


def bucket(r):
    return BUCKETS[0 if r <= 5 else 1 if r <= 10 else 2 if r <= 20 else 3]


def truth(v):
    return str(v).lower() in ('1', 'true', '1.0')


def number(v):
    return None if v in ('NA', '', None) else float(v)


def normalized(s):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', s).casefold()))


def literal_label(entity, text, category=False):
    """No is literal non-match only; never a semantic-absence annotation."""
    if not entity or entity == 'NA':
        return 'U'
    if category and len(entity) >= 100:
        return 'U'  # metadata at cap: cannot know complete leaf
    e = normalized(entity.split('>')[-1] if category else entity)
    if len(e) < 3:
        return 'U'
    return 'Yes' if (' ' + e + ' ') in (' ' + normalized(text) + ' ') else 'No'


def main(root):
    out = root / 'reports/memory_mechanism_v2'
    out.mkdir(parents=True, exist_ok=True)
    for name in ('pilot_top20_results.csv', 'perturbation_response_results.csv'):
        path = out / name
        if path.exists():
            with path.open(newline='') as h:
                if next(csv.DictReader(h), None) is not None:
                    raise RuntimeError('Refusing to overwrite collected results: ' + str(path))
    manifest = {}

    def read(rel):
        data = (root / rel).read_bytes()
        manifest[rel] = digest(data)
        return data.decode('utf-8')

    def read_json(rel):
        return json.loads(read(rel))

    def read_csv(rel):
        return list(csv.DictReader(read(rel).splitlines()))

    def write_json(name, obj):
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')

    def write_csv(name, rows, fields=None):
        fields = fields or list(rows[0])
        with (out / name).open('w', newline='') as h:
            w = csv.DictWriter(h, fieldnames=fields)
            w.writeheader()
            for row in rows:
                w.writerow({k: ('NA' if v is None else v) for k, v in row.items()})

    # Fixed before joining the selected cases to text features. Known outcomes are disclosed.
    spec = {
        'status': 'OFFLINE_POST_HOC_SPECIFICATION_NOT_NEW_CONFIRMATION',
        'model_calls': 0, 'salt': SALT, 'seed': SEED,
        'known_historical_outcomes': 'IO lost24/gained8/NDCG-unchanged750, v1 STOP',
        'controls': '24 from NDCG-unchanged750; outcome used only for eligibility',
        'matching': 'without replacement; exact domain/bucket; minimize summed absolute CF rank, then source count, then fixed hash',
        'matching_cost': '1000000*abs(rankdiff)+1000*abs(sourcecountdiff)+hash_fraction',
        'path_labels': 'overlapping strong7/boundary17/rescue9; retain intersection',
        'primary_path': 'cross-classify CF hit/miss with LF rank1-5/6-10; never a causal mechanism',
        'sampling': 'main320:40 per domain/bucket; nested pilot96:12; nested format60:7/8',
        'buckets': BUCKETS,
        'coverage': 'NFKC casefold whole normalized phrase; brand or category last component; category at100char cap U',
        'semantic_nonmatch': 'U; literal No does not establish semantic absence',
        'new_model_results': 'NOT_RUN; explicit authorization required',
        'human_review': 'PENDING; algorithmic concordance is not inter-rater agreement',
    }
    write_json('offline_specification.json', spec)

    v1 = 'reports/memory_mechanism_v1/'
    docs = ['mechanism_report.md', 'pre_analysis_plan.md', 'mediator_ranking.csv',
            'inclusion_model_summary.csv', 'semantic_associations.csv',
            'ai_label_associations.csv', 'dag.md', 'variable_dictionary.csv',
            'fusion_path_table.csv', 'fusion_crossing_pairs.csv',
            'risk_sets.csv', 'decomposition.csv', 'VALIDATION.json']
    inventory = []
    for name in docs:
        text = read(v1 + name)
        inventory.append({'path': v1 + name, 'read_mode': 'complete_text', 'bytes': len(text.encode())})
    for rel in ['reports/memory_revision_v1/analysis.json', 'reports/memory_revision_v1/per_user.csv',
                'reports/memory_order_mechanism_v1/analysis.json', 'reports/memory_order_mechanism_v1/means.csv',
                'paper/aaai_workshop_memory_audit_v3/main.tex',
                'runs/cross_domain_memory_use_v1/protocol.json',
                'runs/cross_domain_memory_use_v1/analysis/confirmation.json',
                'runs/memory_revision_v1/protocol.json',
                'runs/memory_order_mechanism_v1/protocol.json',
                'scripts/build_memory_mechanism.py', 'scripts/model_memory_mechanism.py',
                'scripts/validate_memory_mechanism.py']:
        text = read(rel)
        inventory.append({'path': rel, 'read_mode': 'complete_text', 'bytes': len(text.encode())})
    process = read_csv(v1 + 'process_table.csv')
    io = {r['user_id']: r for r in process if r['cohort'] == 'IO'}
    swaps = {r['user_id']: r for r in read_csv(v1 + 'swap_summary.csv') if r['cohort'] == 'IO'}
    prepared = read_json('runs/cross_domain_memory_use_v1/prepared/confirmation.json')
    episodes = {e['user_id']: e for e in prepared}
    # Parse the full candidate table; keep original LF target metadata only.
    targets = {}
    candidate_rel = v1 + 'candidate_table.csv'
    candidate_path = root / candidate_rel
    hsh = hashlib.sha256()
    with candidate_path.open('rb') as h:
        for block in iter(lambda: h.read(1024 * 1024), b''):
            hsh.update(block)
    manifest[candidate_rel] = hsh.hexdigest()
    with candidate_path.open() as h:
        n_candidate_rows = 0
        for r in csv.DictReader(h):
            n_candidate_rows += 1
            if r['cohort'] == 'IO' and r['condition'] == 'LF' and r['target_flag'] == '1':
                targets[r['user_id']] = r
    assert len(io) == len(episodes) == len(targets) == 840
    assert len(process) == 1212 and n_candidate_rows == 452400

    raw = defaultdict(dict)
    for arm in ('LF', 'LM'):
        for p in sorted((root / 'runs/cross_domain_memory_use_v1/reader/confirmation/readers').glob('*__' + arm + '.json')):
            d = read_json(str(p.relative_to(root)))
            assert arm not in raw[d['user_id']]
            raw[d['user_id']][arm] = d
    assert len(raw) == 840 and all(set(v) == {'LF', 'LM'} for v in raw.values())

    # Pretreatment-only frame and sample selection, independent of summary outcomes/features.
    frame = []
    for uid, e in episodes.items():
        tc = next(c for c in e['candidates'] if c['item_id'] == e['target_item_id'])
        r = int(tc['cf_rank'])
        frame.append({'user_id': uid, 'target_domain': e['target_domain'], 'target_cf_rank': r,
                      'target_cf_bucket': bucket(r), 'source_count': len(e['source_evidence']),
                      'source_chars': len(e['source_text'])})
    frame_by_uid = {r['user_id']: r for r in frame}
    cells = defaultdict(list)
    for r in frame:
        cells[(r['target_domain'], r['target_cf_bucket'])].append(r)
    domains = sorted({r['target_domain'] for r in frame})
    sample = []
    capacity = []
    for di, domain in enumerate(domains):
        for bi, b in enumerate(BUCKETS):
            pool = cells[domain, b]
            assert len(pool) >= 40
            selected = sorted(pool, key=lambda r: priority('main', r['user_id']))[:40]
            pilot = sorted(selected, key=lambda r: priority('pilot', r['user_id']))[:12]
            nformat = 8 if (di + bi) % 2 == 0 else 7
            fmt = {r['user_id'] for r in sorted(pilot, key=lambda r: priority('format', r['user_id']))[:nformat]}
            pids = {r['user_id'] for r in pilot}
            capacity.append({'target_domain': domain, 'target_cf_bucket': b, 'eligible': len(pool),
                             'main': 40, 'pilot_nested': 12, 'format_nested': nformat})
            for r in selected:
                sample.append({k: r[k] for k in ['user_id', 'target_domain', 'target_cf_rank', 'target_cf_bucket', 'source_count']} |
                              {'selection_hash': priority('main', r['user_id']), 'cell_population': len(pool),
                               'design_weight': len(pool) / 40, 'is_pilot': r['user_id'] in pids,
                               'is_format_control': r['user_id'] in fmt})
    write_csv('sample_manifest.csv', sample)
    write_csv('sampling_capacity.csv', capacity)
    sample_ids = {r['user_id'] for r in sample}
    remaining = sorted([r for r in frame if r['user_id'] not in sample_ids],
                       key=lambda r: (r['source_chars'], priority('technical', r['user_id'])))
    tech = []
    for q in range(4):
        part = remaining[q * len(remaining) // 4:(q + 1) * len(remaining) // 4]
        row = dict(part[len(part) // 2])
        row['source_length_quartile'] = q + 1
        row['selection_rule'] = 'median source_chars rank within quartile; fixed hash breaks length ties'
        tech.append(row)
    write_csv('technical_sample_manifest.csv', tech)

    # Descriptive cases: all discordances, plus outcome-eligible matched controls.
    lost = sorted([u for u, r in io.items() if r['case_group'] == 'lost'], key=lambda u: priority('case', u))
    gained = sorted([u for u, r in io.items() if r['case_group'] == 'gained'], key=lambda u: priority('case', u))
    unchanged = [u for u, r in io.items() if abs(float(r['ndcg_diff_LM_LF'])) < 1e-12]
    assert (len(lost), len(gained), len(unchanged)) == (24, 8, 750)
    pairs = []
    for cell in sorted(cells):
        a = [u for u in lost if (io[u]['target_domain'], bucket(int(io[u]['target_cf_rank']))) == cell]
        b = sorted([u for u in unchanged if (io[u]['target_domain'], bucket(int(io[u]['target_cf_rank']))) == cell],
                   key=lambda u: priority('control', u))
        if not a:
            continue
        assert len(b) >= len(a)
        cost = np.array([[1000000 * abs(int(io[u]['target_cf_rank']) - int(io[v]['target_cf_rank'])) +
                          1000 * abs(int(io[u]['source_count']) - int(io[v]['source_count'])) +
                          int(priority('match', u, v)[:12], 16) / 16**12 for v in b] for u in a])
        ia, ib = linear_sum_assignment(cost)
        for i, j in zip(ia, ib):
            u, v = a[i], b[j]
            pairs.append({'lost_user_id': u, 'control_user_id': v, 'domain': cell[0], 'cf_bucket': cell[1],
                          'lost_cf_rank': int(io[u]['target_cf_rank']), 'control_cf_rank': int(io[v]['target_cf_rank']),
                          'lost_source_count': int(io[u]['source_count']), 'control_source_count': int(io[v]['source_count']),
                          'cost': float(cost[i, j])})
    controls = [r['control_user_id'] for r in pairs]
    assert len(set(controls)) == 24
    write_csv('matching_pairs.csv', pairs)
    selected = lost + gained + controls
    pair_to = {r['control_user_id']: r['lost_user_id'] for r in pairs}
    rows, checks, human = [], [], []
    for uid in selected:
        r, s, t = io[uid], swaps[uid], targets[uid]
        F = json.loads(raw[uid]['LF']['request_payload']['messages'][1]['content'])['source_evidence']
        M = json.loads(raw[uid]['LM']['request_payload']['messages'][1]['content'])['source_evidence']
        assert isinstance(F, str) and isinstance(M, str)
        fr, mr = number(r['LF_target_rank']), number(r['LM_target_rank'])
        islost = uid in lost
        strong = islost and fr <= 5
        boundary = islost and fr >= 6
        rescue = islost and int(r['target_cf_rank']) > 10
        flags = [name for name, yes in [('strong_hit_override', strong), ('boundary_swap', boundary), ('rescue_failure', rescue)] if yes]
        primary = 'rescue_failure' if rescue else 'strong_CF_supported' if strong else 'boundary_CF_supported' if boundary else 'other'
        brand, category = t['candidate_brand'], t['candidate_category']
        fb, mb = literal_label(brand, F), literal_label(brand, M)
        fc, mc = literal_label(category, F, True), literal_label(category, M, True)
        row = {'user_id': uid, 'cohort': 'IO', 'target_domain': r['target_domain'], 'target_alias': r['target_alias'],
               'case_group': r['case_group'], 'selection_group': 'all_lost' if islost else 'all_gained' if uid in gained else 'matched_unchanged',
               'matched_lost_user_id': pair_to.get(uid), 'path': json.dumps(flags or ['other']), 'primary_path': primary,
               'strong_hit_override': strong, 'boundary_swap': boundary, 'rescue_failure': rescue,
               'target_cf_rank': int(r['target_cf_rank']), 'target_cf_bucket': bucket(int(r['target_cf_rank'])),
               'source_count': int(r['source_count']), 'LF_target_rank': fr, 'LM_target_rank': mr,
               'LF_hit': int(r['LF_hit']), 'LM_hit': int(r['LM_hit']),
               'lost_target_brand': brand, 'lost_target_category': category,
               'target_category_at_cap': len(category) >= 100,
               'summary_mentions_target_brand': mb, 'facts_mention_target_brand': fb,
               'summary_mentions_target_category': mc, 'facts_mention_target_category': fc,
               'brand_literal_F_present_M_absent': fb == 'Yes' and mb == 'No',
               'category_literal_F_present_M_absent': fc == 'Yes' and mc == 'No',
               'coverage_scope': 'literal normalized phrase only; semantic nonmatch remains U',
               'summary_fallback': r['summary_fallback'],
               'reader_invalid': truth(r['reader_invalid_LF']) or truth(r['reader_invalid_LM']),
               'swapped_in_cf_ranks': r['swapped_in_cf_ranks'], 'swapped_out_cf_ranks': r['swapped_out_cf_ranks'],
               'swapped_in_brand': s['in_brands'], 'swapped_out_brand': s['out_brands'],
               'swapped_in_category': s['in_categories'], 'swapped_out_category': s['out_categories'],
               'swapped_in_aliases': s['swapped_in_aliases'], 'swapped_out_aliases': s['swapped_out_aliases'],
               'n_swapped_in': int(r['n_swapped_in']),
               'swap_in_cf_mean': number(s['in_cf_rank_mean']), 'swap_out_cf_mean': number(s['out_cf_rank_mean']),
               'sim_F_target': number(r['target_sim_F']), 'sim_M_target': number(r['target_sim_M']),
               'AI_labels': json.dumps({k: v for k, v in r.items() if k.startswith('ai_')}, ensure_ascii=False),
               'human_review_status': 'NOT_REVIEWED', 'F_sha256': digest(F.encode()), 'M_sha256': digest(M.encode())}
        rows.append(row)
        # Independent path derivation from raw ranking aliases (not process rank columns).
        ta = next(c['alias'] for c in episodes[uid]['candidates'] if c['item_id'] == episodes[uid]['target_item_id'])
        fl, ml = raw[uid]['LF']['ranking'], raw[uid]['LM']['ranking']
        raw_lost = ta in fl and ta not in ml
        flags2 = (raw_lost and fl.index(ta) < 5, raw_lost and fl.index(ta) >= 5,
                  raw_lost and ta not in episodes[uid]['cf_ranking'])
        agree = flags2 == (strong, boundary, rescue)
        assert agree
        checks.append({'user_id': uid, 'method1': 'v1_process_fields', 'method2': 'raw_ranking_aliases',
                       'flags_agree': agree, 'human_agreement': 'NOT_MEASURED'})
        human.append({'user_id': uid, 'source_facts': F, 'summary': M, 'target_brand': brand,
                      'target_category': category, 'reviewer_path': 'PENDING', 'reviewer_semantic_coverage': 'PENDING',
                      'reviewer_name': '', 'review_status': 'NOT_REVIEWED'})
    write_csv('loss_path_taxonomy.csv', rows)
    write_csv('algorithmic_path_agreement.csv', checks)
    write_csv('human_review_sheet.csv', human)

    aggregate = []
    group_defs = [('strong_hit_override', lambda r: r['strong_hit_override']),
                  ('boundary_swap', lambda r: r['boundary_swap']),
                  ('rescue_failure', lambda r: r['rescue_failure']),
                  ('boundary_CF_supported', lambda r: r['primary_path'] == 'boundary_CF_supported'),
                  ('other_lost', lambda r: r['case_group'] == 'lost' and r['primary_path'] == 'other'),
                  ('gained', lambda r: r['case_group'] == 'gained'),
                  ('matched_unchanged', lambda r: r['selection_group'] == 'matched_unchanged')]
    for name, pred in group_defs:
        g = [r for r in rows if pred(r)]
        def mean(k):
            z = [r[k] for r in g if r[k] is not None]
            return sum(z) / len(z) if z else None
        aggregate.append({'group': name, 'n': len(g),
                          'cf_rank_distribution': json.dumps(dict(sorted(Counter(r['target_cf_rank'] for r in g).items()))),
                          'LF_rank_distribution': json.dumps(dict(sorted(Counter(r['LF_target_rank'] for r in g if r['LF_target_rank'] is not None).items()))),
                          'M_brand_Yes_No_U': json.dumps(dict(Counter(r['summary_mentions_target_brand'] for r in g))),
                          'F_brand_Yes_No_U': json.dumps(dict(Counter(r['facts_mention_target_brand'] for r in g))),
                          'M_category_Yes_No_U': json.dumps(dict(Counter(r['summary_mentions_target_category'] for r in g))),
                          'F_category_Yes_No_U': json.dumps(dict(Counter(r['facts_mention_target_category'] for r in g))),
                          'brand_F_present_M_absent': sum(r['brand_literal_F_present_M_absent'] for r in g),
                          'category_F_present_M_absent': sum(r['category_literal_F_present_M_absent'] for r in g),
                          'mean_swap_in_cf_rank': mean('swap_in_cf_mean'), 'mean_swap_out_cf_rank': mean('swap_out_cf_mean'),
                          'mean_n_swaps': mean('n_swapped_in'), 'mean_sim_F': mean('sim_F_target'), 'mean_sim_M': mean('sim_M_target'),
                          'reader_invalid': sum(r['reader_invalid'] for r in g),
                          'summary_fallback': sum(truth(r['summary_fallback']) for r in g)})
    write_csv('loss_path_aggregate.csv', aggregate)
    cross = Counter((r['strong_hit_override'], r['boundary_swap'], r['rescue_failure']) for r in rows if r['case_group'] == 'lost')
    write_csv('loss_path_intersections.csv', [{'strong_hit_override': k[0], 'boundary_swap': k[1], 'rescue_failure': k[2], 'n': v} for k, v in sorted(cross.items())])
    write_json('matching_balance.json', {'controls': 24, 'eligible_unchanged': 750, 'no_replacement': True,
               'exact_domain_and_bucket': True,
               'exact_cf_rank_pairs': sum(p['lost_cf_rank'] == p['control_cf_rank'] for p in pairs),
               'exact_source_count_pairs': sum(p['lost_source_count'] == p['control_source_count'] for p in pairs),
               'sum_absolute_cf_rank_difference': sum(abs(p['lost_cf_rank'] - p['control_cf_rank']) for p in pairs),
               'sum_absolute_source_count_difference': sum(abs(p['lost_source_count'] - p['control_source_count']) for p in pairs),
               'not_population_inference': True})

    # Historical precision context only. No unknown interaction effect or power is invented.
    precision = []
    var_total = 0.
    for (domain, b), members in sorted(cells.items()):
        z = np.array([int(io[r['user_id']]['LM_hit']) - int(io[r['user_id']]['LF_hit']) for r in members])
        N, nh = len(z), 40
        contribution = (N / 840)**2 * float(z.var(ddof=1)) / nh
        var_total += contribution
        precision.append({'domain': domain, 'bucket': b, 'population_n': N, 'proposed_n': nh,
                          'historical_HR_gap': float(z.mean()), 'historical_paired_variance': float(z.var(ddof=1)),
                          'illustrative_independent_sampling_variance_contribution': contribution})
    write_csv('precision_context.csv', precision)
    write_json('precision_context.json', {'historical_gap_only_not_interaction_power': True,
               'illustrative_SE_without_component_dependence_or_FPC': math.sqrt(var_total),
               'illustrative_95_half_width': 1.96 * math.sqrt(var_total),
               'unknown_interaction_precision': 'not estimated; no position responses exist',
               'for_HR_interaction95halfwidth_le_0.02_iid_required_SD_at_n320': .02 * math.sqrt(320) / 1.96,
               'not_sample_size_justification': 'New K can be wider. This fixed-budget diagnostic may remain unresolved; no outcome-driven expansion.'})

    # Empty result files intentionally have no fabricated observations.
    write_csv('pilot_top20_results.csv', [], ['user_id', 'condition', 'requested_k', 'repeat', 'valid', 'target_rank', 'rank_censored', 'hit10', 'hit20', 'ordered_prefix_match', 'request_hash', 'response_path'])
    write_csv('perturbation_response_results.csv', [], ['user_id', 'representation', 'evidence_position', 'repeat', 'valid', 'target_rank', 'rank_censored', 'hit10', 'hit20', 'design_weight', 'request_hash', 'response_path'])
    write_json('STATUS.json', {'status': 'OFFLINE_COMPLETE_NEW_CALLS_NOT_AUTHORIZED', 'model_calls': 0,
               'taxonomy': 'COMPLETE_ALGORITHMIC_ONLY', 'human_review': 'NOT_DONE',
               'pilot': 'NOT_RUN', 'main': 'NOT_RUN', 'first_authorization_reader_cap': 376,
               'complete_pilot_reader_cap': 544, 'separately_authorized_main_reader_cap': 2560,
               'total_proposed_reader_cap': 3104, 'writer_cap': 0, 'encoder_cap': 0})
    write_csv('input_inventory.csv', inventory + [
        {'path': v1 + 'process_table.csv', 'read_mode': 'parsed_all_1212_rows', 'bytes': (root / (v1 + 'process_table.csv')).stat().st_size},
        {'path': candidate_rel, 'read_mode': 'stream_parsed_all_452400_rows', 'bytes': candidate_path.stat().st_size},
        {'path': 'runs/cross_domain_memory_use_v1/reader/confirmation/readers/', 'read_mode': 'parsed_1680_LF_LM_records_only', 'bytes': None}])
    # Only actually read files are claimed. Broader original provenance remains v1's audit.
    write_json('input_manifest.json', manifest)
    write_json('scripts_manifest.json', {str(p.relative_to(root)): digest(p.read_bytes()) for p in
               [root / 'scripts/build_memory_mechanism_v2.py', root / 'scripts/validate_memory_mechanism_v2.py', root / 'scripts/build_memory_mechanism.py',
                root / 'scripts/model_memory_mechanism.py', root / 'scripts/validate_memory_mechanism.py']})
    print(json.dumps({'model_calls': 0, 'taxonomy_rows': len(rows), 'algorithm_agreement': len(checks),
                      'sample': len(sample), 'pilot': sum(r['is_pilot'] for r in sample),
                      'format': sum(r['is_format_control'] for r in sample), 'input_files': len(manifest),
                      'loss_summary': aggregate, 'precision_halfwidth': 1.96 * math.sqrt(var_total)}, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    main(p.parse_args().root)
