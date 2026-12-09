#!/usr/bin/env python3
"""Offline extension: verify frozen raw ranks, then report user-paired evidence."""
import argparse
import collections
from functools import lru_cache
import html
import json
import math
from pathlib import Path
import shlex
import statistics
import sys

from analyze_reader_memory_dev import digest, fail, usage
from analyze_reader_memory_factual import load_results
from reader_memory_client_ledger import audit_client_ledger
from reader_memory_statistics import ndcg_decomposition, paired_user_interval, ranking_metrics

MODES = ('strict', 'deployed_cf_fallback')
ORDERS = ('cf', 'shuffle')
METRICS = ('ndcg_at_10', 'recall_at_10')
TOKEN_KEYS = ('prompt_tokens', 'completion_tokens', 'total_tokens')
ZERO = dict.fromkeys(TOKEN_KEYS, 0)
BUCKETS = [('2-3', 2, 3), ('4-7', 4, 7), ('8+', 8, math.inf)]


def read(path):
    return json.loads(Path(path).read_text())


def close(a, b, message):
    fail(math.isclose(a, b, rel_tol=0, abs_tol=1e-12), message)


def mean_by_user(rows, value):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row['user_id']].append(value(row))
    return {user: statistics.mean(groups[user]) for user in sorted(groups)}


@lru_cache(maxsize=1024)
def interval_for_values(values):
    return paired_user_interval(dict(enumerate(values)))


def paired(rows, value):
    return interval_for_values(tuple(mean_by_user(rows, value).values()))


def metric_rows(raw, requests, labels, states):
    """Recompute scores; a target outside top 10 has no observed reader rank."""
    result, call_ids = {}, set()
    for (rid, order, arm), row in raw.items():
        request = requests[rid]
        aliases = request['candidate_aliases']
        legal, target = set(aliases.values()), aliases[labels[rid]['target_id']]
        cf = [aliases[item] for item in states[rid]['full']['ranking']]
        fail(len(cf) == len(set(cf)) == len(legal) == 50 and set(cf) == legal, 'Incomplete CF ranking')
        fail(row['user_id'] == request['user_id'] and row['domain'] == request['domain'], 'Raw identity mismatch')
        for field in ('history_sha256', 'history_facts_sha256', 'candidate_pool_sha256'):
            fail(row[field] == request[field], 'Fixture mismatch: ' + field)
        fail(row['history_length'] == len(request['history']), 'History length mismatch')
        fail(row['cf_ranking_aliases'] == cf, 'CF ranking changed')
        fail(len(row['exposed_candidate_aliases']) == 50 and set(row['exposed_candidate_aliases']) == legal, 'Candidate coverage changed')
        fail(row['planner_llm_calls'] == row['format_retry_count'] == 0, 'Hidden extra calls')
        fail(row['client_call_id'] not in call_ids, 'Duplicate call ID')
        call_ids.add(row['client_call_id'])
        usage(row, row['client_call_id'])
        valid = row['parse']['valid']
        strict, deployed = row['strict_ranking_aliases'], row['deployed_ranking_aliases']
        fail(type(valid) is bool, 'Nonboolean validity')
        fail((valid and len(strict) == len(set(strict)) == 10 and set(strict) <= legal) or (not valid and strict == []), 'Illegal strict ranking')
        fail(deployed == (strict if valid else cf[:10]), 'Incorrect fallback')
        fail((row['fallback_reason'] is None) == valid, 'Incorrect fallback reason')
        value = dict(request_id=rid, user_id=request['user_id'], domain=request['domain'], order=order,
                     arm=arm, history_length=len(request['history']), valid=valid, usage=row['usage'],
                     target_alias=target, cf_target_rank=cf.index(target) + 1)
        for mode, ranking in zip(MODES, (strict, deployed)):
            value[mode] = ranking_metrics(ranking, target, valid=valid or mode != 'strict')
            value[mode + '_target_rank_at_10'] = ranking.index(target) + 1 if target in ranking[:10] else None
        result[rid, order, arm] = value
        if (rid, order, 'C') not in result:
            c = dict(value, arm='C', valid=True, usage=dict(ZERO))
            for mode in MODES:
                c[mode] = ranking_metrics(cf, target)
                c[mode + '_target_rank_at_10'] = cf.index(target) + 1 if target in cf[:10] else None
            result[rid, order, 'C'] = c
    return result


def verify_report(index, report, arms):
    saved = {}
    for row in report['per_query_metrics']:
        key = row['request_id'], row['order'], row['arm']
        fail(key not in saved, 'Duplicate saved metric row')
        saved[key] = row
    fail(set(saved) == {k for k in index if k[2] in arms}, 'Saved metrics incomplete or unexpected')
    for key, row in saved.items():
        for field in ('user_id', 'domain', 'history_length', 'valid', 'usage'):
            fail(row[field] == index[key][field], 'Saved metadata mismatch: ' + str((key, field)))
        for mode in MODES:
            for metric in METRICS:
                close(row[mode][metric], index[key][mode][metric], 'Saved score mismatch: ' + str((key, mode, metric)))


def summaries(index):
    result = {}
    for arm in sorted({k[2] for k in index}):
        rows = [r for r in index.values() if r['arm'] == arm]
        value = dict(users=len({r['user_id'] for r in rows}), queries=len(rows),
                     invalid_outputs=sum(not r['valid'] for r in rows),
                     query_mean_usage={k: statistics.mean(r['usage'][k] for r in rows) for k in TOKEN_KEYS})
        for mode in MODES:
            value[mode] = {m: statistics.mean(mean_by_user(rows, lambda r: r[mode][m]).values()) for m in METRICS}
        value['fallback_minus_strict'] = {m: value['deployed_cf_fallback'][m] - value['strict'][m] for m in METRICS}
        result[arm] = value
    return result


def pair_rows(index, treatment, baseline, order=None):
    return [dict(user_id=r['user_id'], request_id=rid, order=o, treatment=r,
                 baseline=index[rid, o, baseline], cf=index[rid, o, 'C'])
            for (rid, o, arm), r in sorted(index.items())
            if arm == treatment and (order is None or o == order)]


def contrasts(index):
    arms = {key[2] for key in index}
    comparisons = [('L0', 'C')]
    comparisons += [(a, b) for a in ('LF', 'LS', 'LE') if a in arms for b in ('C', 'L0')]
    comparisons += [(a, b) for a, b in (('LS', 'LF'), ('LE', 'LF'), ('LE', 'LS')) if a in arms and b in arms]
    return {a + '-' + b: {mode: {m: paired(pair_rows(index, a, b),
            lambda r: r['treatment'][mode][m] - r['baseline'][mode][m]) for m in METRICS}
            for mode in MODES} for a, b in comparisons}


def rank_changes(rows, mode):
    """Partition NDCG changes into top-10 entry, exit and within-hit rank shifts."""
    names = ('new_hit', 'lost_hit', 'both_hit_rank_improved', 'both_hit_rank_worsened', 'both_hit_rank_tied', 'both_miss')
    classified = []
    for row in rows:
        t, b = row['treatment'][mode], row['baseline'][mode]
        delta = t['ndcg_at_10'] - b['ndcg_at_10']
        th, bh = bool(t['recall_at_10']), bool(b['recall_at_10'])
        if th and not bh:
            category = 'new_hit'
        elif bh and not th:
            category = 'lost_hit'
        elif th and bh:
            category = 'both_hit_rank_improved' if delta > 1e-12 else 'both_hit_rank_worsened' if delta < -1e-12 else 'both_hit_rank_tied'
        else:
            category = 'both_miss'
        classified.append(dict(row, category=category, delta=delta))
    result = {}
    for name in names:
        chosen = [r for r in classified if r['category'] == name]
        result[name] = dict(queries=len(chosen), users=len({r['user_id'] for r in chosen}),
                           ndcg_contribution=paired(classified, lambda r: r['delta'] if r['category'] == name else 0.0),
                           request_orders=[[r['request_id'], r['order']] for r in chosen])
    result['net_ndcg'] = paired(classified, lambda r: r['delta'])
    close(sum(result[name]['ndcg_contribution']['mean_difference'] for name in names),
          result['net_ndcg']['mean_difference'], 'Rank-change partition does not sum')
    result['note'] = 'Request/order counts are repeated measurements; user counts can overlap categories. Contribution intervals retain all users. A missing top-10 target is censored, not rank 11.'
    return result


def attribution(index, treatment, mode):
    rows = pair_rows(index, treatment, 'L0')
    cells = {format(i, '03b'): [] for i in range(8)}
    for row in rows:
        row['parts'] = ndcg_decomposition(*(row[a][mode]['ndcg_at_10'] for a in ('cf', 'baseline', 'treatment')))
        bits = ''.join(str(int(row[a][mode]['recall_at_10'])) for a in ('cf', 'baseline', 'treatment'))
        cells[bits].append([row['request_id'], row['order']])
    return dict(hit_transitions_C_L0_text={c: dict(queries=len(v), request_orders=v) for c, v in cells.items()},
                ndcg_decomposition={p: paired(rows, lambda r: r['parts'][p]) for p in rows[0]['parts']},
                target_rank_changes_vs_L0=rank_changes(rows, mode),
                target_rank_changes_vs_C=rank_changes(pair_rows(index, treatment, 'C'), mode),
                interpretation='Score accounting, not a causal semantic mechanism. 001 is a text hit missed by both CF and L0; 101 recovers an L0 miss where CF already hit.')


def order_effects(index):
    result = {}
    for arm in ('LF', 'LS', 'LE'):
        if arm not in {k[2] for k in index}:
            continue
        by_order = {o: {mode: {m: paired(pair_rows(index, arm, 'L0', o),
                    lambda r: r['treatment'][mode][m] - r['baseline'][mode][m])
                    for m in METRICS} for mode in MODES} for o in ORDERS}
        interaction = {}
        for mode in MODES:
            interaction[mode] = {}
            for metric in METRICS:
                diffs = {o: mean_by_user(pair_rows(index, arm, 'L0', o),
                         lambda r: r['treatment'][mode][metric] - r['baseline'][mode][metric]) for o in ORDERS}
                interaction[mode][metric] = paired_user_interval({u: diffs['cf'][u] - diffs['shuffle'][u] for u in diffs['cf']})
        result[arm + '-L0'] = dict(by_order=by_order, interaction_cf_minus_shuffle=interaction)
    return result


def costs(index, base, base_ledger, le_ledger, summary_rows):
    stats = summaries(index)
    build = {k: sum(r['usage'][k] for r in summary_rows) for k in TOKEN_KEYS}
    fail(build == base_ledger['consumed_summary_usage'], 'Summary ledger mismatch')
    fail(build == {k: base['costs']['summary_construction_unique_usage'][k] for k in TOKEN_KEYS}, 'Saved build costs mismatch')
    n_users = len({r['user_id'] for r in index.values()})
    values = {}
    for arm, stat in stats.items():
        construction = {k: build[k] / n_users if arm == 'LS' else 0 for k in TOKEN_KEYS}
        values[arm] = dict(query_mean_usage=stat['query_mean_usage'], memory_construction_mean_llm_usage=construction,
                          hypothetical_query_plus_build={str(q): {k: stat['query_mean_usage'][k] + construction[k] / q for k in TOKEN_KEYS} for q in (1, 5, 20)},
                          memory_update_usage=None)
    diffs = {}
    for arm in ('LF', 'LS', 'LE'):
        if arm not in values:
            continue
        for baseline in ('L0', 'LF'):
            if arm != baseline and baseline in values:
                diffs[arm + '-' + baseline] = {k: paired(pair_rows(index, arm, baseline),
                    lambda r: r['treatment']['usage'][k] - r['baseline']['usage'][k]) for k in TOKEN_KEYS}
    combined = {k: base_ledger['all_successful_usage'][k] + (le_ledger['all_successful_usage'][k] if le_ledger else 0) for k in TOKEN_KEYS}
    return dict(by_arm=values, paired_query_token_differences=diffs,
                summary_construction_unique_usage=dict(build, unique_calls=len(summary_rows)),
                frozen_v2_client_usage=base_ledger['all_successful_usage'],
                new_LE_client_usage=le_ledger['all_successful_usage'] if le_ledger else None,
                combined_v2_and_LE_client_usage=combined,
                scope='LLM input/output tokens, not total compute, latency, energy or monetary costs. Tool text already included in query input.',
                amortization_note='Q=1/5/20 is hypothetical reuse of unchanged memory. The two display orders do not demonstrate longitudinal reuse. Updates are unmeasured, not zero.',
                construction_note='LE, LF and L0 have zero memory-construction LLM calls. Deterministic preparation still consumes CPU work.',
                prior_debug_experiments='v1 debug and v3 selected reliability regression are separate experiments, not charged to this matched v2/LE comparison.')


def analyze(index, base, base_ledger, le_ledger, summary_rows):
    arms = {k[2] for k in index}
    groups = {}
    for field in ('domain', 'order'):
        groups[field] = {v: summaries({k: r for k, r in index.items() if r[field] == v}) for v in sorted({r[field] for r in index.values()})}
    groups['history_length'] = {}
    for name, lo, hi in BUCKETS:
        subset = {k: r for k, r in index.items() if lo <= r['history_length'] <= hi}
        if subset:
            groups['history_length'][name] = dict(arms=summaries(subset), paired_contrasts=contrasts(subset))
    return dict(schema='reader_memory_extended_analysis_v1', users=len({r['user_id'] for r in index.values()}),
                paired_queries=len({k[:2] for k in index}), independent_unit='user; average both frozen orders before bootstrap',
                scope='Exploratory development32; target-injected fixed50 conditional reranking; one heldout positive per user; target-domain history only.',
                arm_quality_reliability_costs=summaries(index), paired_contrasts=contrasts(index),
                attribution={mode: {a: attribution(index, a, mode) for a in ('LF', 'LS', 'LE') if a in arms} for mode in MODES},
                L0_versus_C_rank_changes={mode: rank_changes(pair_rows(index, 'L0', 'C'), mode) for mode in MODES},
                order_effects=order_effects(index), descriptive_subgroups=groups,
                costs=costs(index, base, base_ledger, le_ledger, summary_rows), per_query_metrics=list(index.values()),
                limitations=[
                    'Previously used development users, not fresh confirmation. Exploratory intervals across many comparisons are unadjusted.',
                    'A CI spanning zero does not establish equivalence or noninferiority; no margin was prespecified.',
                    'One fixed shuffle per user measures these two displays, not all possible permutations.',
                    'Small history groups are observational and mix different users; differences do not identify a low-history benefit.',
                    'LE changes history selection and presentation as well as construction; LE versus LS is not an isolated faithfulness intervention.',
                    'All reader arms receive CF tools and scores. No text-only arm, equal-token-budget sweep, or cross-domain transfer evaluation.',
                    'Fallback restores CF on invalid output and cannot be credited to semantic memory.',
                    'Behavioral timestamps are cut off; item metadata is not a historical snapshot.'])


def fmt(v):
    return '%.5f' % v


def ci(v):
    return '%+.5f [%+.5f, %+.5f]' % (v['mean_difference'], *v['ci95'])


def table(headings, rows):
    def cells(tag, values):
        return ''.join('<' + tag + '>' + html.escape(str(v)) + '</' + tag + '>' for v in values)
    return '<table><thead><tr>' + cells('th', headings) + '</tr></thead><tbody>' + ''.join('<tr>' + cells('td', r) + '</tr>' for r in rows) + '</tbody></table>'


def render(report, path, json_name):
    stats = report['arm_quality_reliability_costs']
    arms = [a for a in ('C', 'L0', 'LF', 'LS', 'LE') if a in stats]
    content = ['<h1>Personal Agent: ranking and memory evidence</h1>', '<p>' + html.escape(report['scope']) + '</p>',
        '<p>32 independent users; two repeated display orders. C = direct CF; L0 = CF + reader; LF = full history; LS = generated summary; LE = deterministic histogram + six recent facts.</p>',
        table(['Arm', 'Strict NDCG', 'Strict Recall', 'Fallback NDCG', 'Fallback Recall', 'Invalid/64', 'Input', 'Output'],
            [[a, fmt(stats[a]['strict']['ndcg_at_10']), fmt(stats[a]['strict']['recall_at_10']),
              fmt(stats[a]['deployed_cf_fallback']['ndcg_at_10']), fmt(stats[a]['deployed_cf_fallback']['recall_at_10']),
              stats[a]['invalid_outputs'], '%.2f' % stats[a]['query_mean_usage']['prompt_tokens'], '%.2f' % stats[a]['query_mean_usage']['completion_tokens']] for a in arms]),
        '<p>Invalid rankings score zero under strict scoring and use frozen CF under fallback. No invalid outputs are dropped.</p>',
        '<h2>User-paired differences and bootstrap 95% intervals</h2>',
        table(['Contrast', 'Strict NDCG difference', 'Fallback NDCG difference', 'Fallback Recall difference'],
            [[n, ci(v['strict']['ndcg_at_10']), ci(v['deployed_cf_fallback']['ndcg_at_10']), ci(v['deployed_cf_fallback']['recall_at_10'])] for n, v in report['paired_contrasts'].items()]),
        '<h2>Where gains and losses occur</h2>']
    for mode in MODES:
        content += ['<h3>' + html.escape(mode) + '</h3>',
            table(['Text', 'CF/L0 miss to hit (001)', 'CF hit/L0 miss to hit (101)', 'L0 hit lost', 'Both hit: improved / tied / worsened',
                   'Below-CF repair', 'Above-CF gain', 'Lost above CF', 'Worse below CF'],
                [[a, v['hit_transitions_C_L0_text']['001']['queries'], v['hit_transitions_C_L0_text']['101']['queries'],
                  sum(v['hit_transitions_C_L0_text'][k]['queries'] for k in ('010', '110')),
                  '%d / %d / %d' % tuple(v['target_rank_changes_vs_L0'][k]['queries'] for k in ('both_hit_rank_improved', 'both_hit_rank_tied', 'both_hit_rank_worsened')),
                  *[fmt(v['ndcg_decomposition'][k]['mean_difference']) for k in ('repair_below_cf', 'gain_above_cf', 'lose_above_cf', 'worsen_below_cf')]]
                 for a, v in report['attribution'][mode].items()])]
    content += ['<p>Counts describe request/order outcomes, not independent users. NDCG repair + gain - loss - worsening equals text minus L0. These identities do not identify semantic mechanisms.</p>',
        '<h2>Presentation order</h2>',
        table(['Contrast', 'Mode', 'CF-order difference', 'Shuffle difference', 'Interaction: CF minus shuffle'],
            [[n, mode, ci(v['by_order']['cf'][mode]['ndcg_at_10']), ci(v['by_order']['shuffle'][mode]['ndcg_at_10']),
              ci(v['interaction_cf_minus_shuffle'][mode]['ndcg_at_10'])] for n, v in report['order_effects'].items() for mode in MODES]),
        '<h2>History length: descriptive</h2>',
        table(['History', 'Users', 'Arm', 'Strict NDCG', 'Fallback NDCG', 'Input / output'],
            [[n, g['arms'][a]['users'], a, fmt(g['arms'][a]['strict']['ndcg_at_10']), fmt(g['arms'][a]['deployed_cf_fallback']['ndcg_at_10']),
              '%.1f / %.1f' % (g['arms'][a]['query_mean_usage']['prompt_tokens'], g['arms'][a]['query_mean_usage']['completion_tokens'])]
              for n, g in report['descriptive_subgroups']['history_length'].items() for a in arms]),
        '<h2>LLM tokens including construction</h2>',
        table(['Arm', 'Query input / output', 'Build input / output', 'Q=1 total', 'Q=5 total', 'Q=20 total'],
            [[a, '%.2f / %.2f' % tuple(report['costs']['by_arm'][a]['query_mean_usage'][k] for k in TOKEN_KEYS[:2]),
              '%.2f / %.2f' % tuple(report['costs']['by_arm'][a]['memory_construction_mean_llm_usage'][k] for k in TOKEN_KEYS[:2]),
              *['%.2f' % report['costs']['by_arm'][a]['hypothetical_query_plus_build'][q]['total_tokens'] for q in ('1', '5', '20')]] for a in arms]),
        '<p>' + html.escape(report['costs']['amortization_note']) + ' ' + html.escape(report['costs']['construction_note']) + '</p>',
        '<p>Combined recorded v2 + LE tokens: ' + str(report['costs']['combined_v2_and_LE_client_usage']['total_tokens']) + '. Tool text already included in input usage.</p>',
        '<h2>Limits</h2><ul>' + ''.join('<li>' + html.escape(v) + '</li>' for v in report['limitations']) + '</ul>',
        '<p><a href="' + html.escape(json_name, quote=True) + '">Complete JSON: ranks, contribution intervals, subgroup estimates and source hashes</a></p>']
    with path.open('x') as stream:
        stream.write('<!doctype html><html lang="en"><meta charset="utf-8"><title>Reader memory evidence audit</title><style>body{font:15px/1.5 system-ui;max-width:1350px;margin:28px auto;padding:0 20px;color:#142233}table{border-collapse:collapse;width:100%;font-size:13px;margin:16px 0}th,td{padding:8px;border-bottom:1px solid #ccd4df;text-align:left}th{background:#edf2f8}h2{margin-top:32px}tr:hover{background:#f5f8fc}</style><body>' + '\n'.join(content) + '</body></html>\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('fixture', 'base-analysis', 'base-run-root', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    for arg in ('le-analysis', 'le-run-root', 'base-runtime'):
        parser.add_argument('--' + arg, type=Path)
    args = parser.parse_args()
    fail(bool(args.le_analysis) == bool(args.le_run_root), 'Provide LE analysis and run root together')
    fail(not any(p.exists() for p in (args.output, args.output.with_suffix('.html'), args.output.with_suffix('.REPRODUCE.txt'))), 'Refusing to overwrite analysis')
    requests = {r['request_id']: r for r in read(args.fixture / 'requests.json')}
    selected = read(args.fixture / 'selection.json')['selected_request_ids']
    fail(len(selected) == len(set(selected)) == 32, 'Expected 32 unique selected requests')
    fail(len({requests[r]['user_id'] for r in selected}) == 32, 'Expected 32 independent users')
    fail(all(len(requests[r]['history']) >= 2 for r in selected), 'History bucket coverage invalid')
    labels, states = read(args.fixture / 'labels.json'), read(args.fixture / 'tool_states.json')
    base = read(args.base_analysis)
    fail(base['mode'] == 'full' and base['users'] == 32 and base['reader_rows'] == 192, 'Expected complete v2 analysis')
    raw, files = load_results(args.base_run_root)
    fail(set(raw) == {(rid, o, a) for rid in selected for o in ORDERS for a in ('L0', 'LF', 'LS')}, 'Incomplete v2 pairs')
    source_files = dict(base_analysis=dict(path=str(args.base_analysis), sha256=digest(args.base_analysis)), base_results=files)
    expected_hashes = {Path(p['path']).name: p['sha256'] for p in base['input_files']['reader_results']}
    fail(all(expected_hashes.get(Path(p['path']).name) == p['sha256'] for p in files), 'Raw v2 output changed since analysis')
    summary_rows = [read(p) for p in sorted(args.base_run_root.glob('shard*/summaries/*.json'))]
    fail(len(summary_rows) == 32 and {r['request_id'] for r in summary_rows} == set(selected), 'Incomplete construction cohort')
    base_ledger = audit_client_ledger([args.base_run_root / ('shard%d' % i) for i in range(3)], list(raw.values()), summary_rows)
    fail(base_ledger['complete'], 'Incomplete v2 client ledger')
    fail(base_ledger['all_successful_usage'] == base['costs']['client_recorded_total_usage'], 'Saved v2 costs mismatch')
    index = metric_rows(raw, requests, labels, states)
    verify_report(index, base, ('L0', 'LF', 'LS'))
    le, le_ledger = None, None
    if args.le_analysis:
        le = read(args.le_analysis)
        fail(le['users'] == 32 and le['new_reader_rows'] == 64, 'Incomplete LE analysis')
        le_raw, le_files = load_results(args.le_run_root)
        fail(set(le_raw) == {(rid, o, 'LE') for rid in selected for o in ORDERS}, 'Incomplete LE pairs')
        fail(not ({r['client_call_id'] for r in le_raw.values()} & {r['client_call_id'] for r in raw.values()}), 'LE reuses baseline call')
        for (rid, o, _), row in le_raw.items():
            for field in ('exposed_candidate_aliases', 'tool_payload_sha256', 'cf_ranking_aliases'):
                fail(row[field] == raw[rid, o, 'L0'][field], 'LE changed fixed input: ' + field)
            fail(row['summary_call_id'] is None and row['summary_cache_key'] is None, 'Unexpected LE construction call')
            fail(row['memory_actual_mode'] == 'LE_deterministic_recent6_rating_histogram', 'Incorrect LE memory')
        index.update(metric_rows(le_raw, requests, labels, states))
        verify_report(index, le, ('C', 'L0', 'LF', 'LS', 'LE'))
        le_ledger = audit_client_ledger([args.le_run_root / ('shard%d' % i) for i in range(3)], list(le_raw.values()), [])
        fail(le_ledger['complete'] and le_ledger['consumed_summary_calls'] == 0, 'Incomplete or unexpected LE ledger')
        fail(le_ledger['all_successful_usage'] == le['new_LE_costs']['client_usage'], 'Saved LE costs mismatch')
        source_files.update(le_analysis=dict(path=str(args.le_analysis), sha256=digest(args.le_analysis)), le_results=le_files)
    report = analyze(index, base, base_ledger, le_ledger, summary_rows)
    source_files['fixture'] = {n: digest(args.fixture / (n + '.json')) for n in ('requests', 'labels', 'tool_states', 'selection', 'manifest')}
    source_files['analysis_script'] = dict(path=str(Path(__file__)), sha256=digest(Path(__file__)))
    report['source_files'] = source_files
    report['client_ledger_audits'] = dict(v2=base_ledger, LE=le_ledger)
    report['server_reconciliation'] = dict(v2=None, LE=le['physical_ledger'] if le else None)
    if args.base_runtime:
        runtime = read(args.base_runtime)
        fail(runtime['passed'], 'v2 server audit failed')
        fail(runtime['physical_usage_totals_known_calls_only'] == base_ledger['all_successful_usage'], 'v2 server/client costs differ')
        report['server_reconciliation']['v2'] = runtime
        source_files['base_runtime'] = dict(path=str(args.base_runtime), sha256=digest(args.base_runtime))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    render(report, args.output.with_suffix('.html'), args.output.name)
    argv = list(sys.argv)
    argv[argv.index('--output') + 1] = str(args.output.with_name(args.output.stem + '_rerun.json'))
    with args.output.with_suffix('.REPRODUCE.txt').open('x') as stream:
        stream.write('Run from repository root. Offline analysis; zero model calls. Output and sidecars must not exist.\n\npython3 -B ' + shlex.join(argv) + '\n\n32 independent users; average both display orders before bootstrap. Source hashes and ranks retained in JSON.\n')
    print(json.dumps(dict(output=str(args.output), users=report['users'], arms=list(report['arm_quality_reliability_costs']),
                         costs=report['costs']['combined_v2_and_LE_client_usage'])))


if __name__ == '__main__':
    main()
