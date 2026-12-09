"""Compare a complete deterministic factual-memory control with frozen v2 arms.

This is an offline analysis. No model calls, label-informed memory construction,
candidate edits, or post hoc ranking repairs are performed here.
"""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

from analyze_reader_memory_dev import digest, fail, usage
from reader_memory_client_ledger import audit_client_ledger
from reader_memory_statistics import ranking_metrics, ndcg_decomposition, paired_user_interval
from report_reader_memory_dev import cell, table, f, interval


ARMS = ('C', 'L0', 'LF', 'LS', 'LE')
MODES = ('strict', 'deployed_cf_fallback')
METRICS = ('ndcg_at_10', 'recall_at_10')
ORDERS = ('cf', 'shuffle')


def read(path):
    return json.loads(Path(path).read_text())


def load_results(root):
    rows = {}
    files = []
    for path in sorted(Path(root).glob('shard*/results/*.json')):
        row = read(path)
        key = (row['request_id'], row['order'], row['arm'])
        fail(key not in rows, 'Duplicate result: %r' % (key,))
        rows[key] = row
        files.append({'path': str(path), 'sha256': digest(path)})
    return rows, files


def user_means(index, users, arm, mode, metric, order=None):
    return {user: statistics.mean(row[mode][metric] for key, row in index.items()
                                 if row['user_id'] == user and key[2] == arm and (order is None or key[1] == order))
            for user in users}


def arm_stats(rows):
    result = {}
    for arm in ARMS:
        chosen = [row for row in rows if row['arm'] == arm]
        if not chosen:
            continue
        values = {'queries': len(chosen), 'users': len({r['user_id'] for r in chosen}),
                  'invalid_outputs': sum(not r['valid'] for r in chosen),
                  'invalid_rate': statistics.mean(not r['valid'] for r in chosen),
                  'query_mean_input_tokens': statistics.mean(r['usage']['prompt_tokens'] for r in chosen),
                  'query_mean_output_tokens': statistics.mean(r['usage']['completion_tokens'] for r in chosen),
                  'query_mean_total_tokens': statistics.mean(r['usage']['total_tokens'] for r in chosen)}
        for mode in MODES:
            values[mode] = {metric: statistics.mean(r[mode][metric] for r in chosen) for metric in METRICS}
        result[arm] = values
    return result


def paired_statistics(index):
    users = sorted({r['user_id'] for r in index.values()})
    result = {}
    for mode in MODES:
        contrasts = {}
        for baseline in ('C', 'L0', 'LF', 'LS'):
            contrasts['LE-' + baseline] = {}
            for metric in METRICS:
                le = user_means(index, users, 'LE', mode, metric)
                old = user_means(index, users, baseline, mode, metric)
                contrasts['LE-' + baseline][metric] = paired_user_interval({u: le[u] - old[u] for u in users})
        interaction = {}
        for metric in METRICS:
            le_cf = user_means(index, users, 'LE', mode, metric, 'cf')
            lo_cf = user_means(index, users, 'L0', mode, metric, 'cf')
            le_shuffle = user_means(index, users, 'LE', mode, metric, 'shuffle')
            lo_shuffle = user_means(index, users, 'L0', mode, metric, 'shuffle')
            interaction[metric] = paired_user_interval({u: (le_cf[u] - lo_cf[u]) - (le_shuffle[u] - lo_shuffle[u]) for u in users})
        pairs = sorted({key[:2] for key in index})
        cells = {format(i, '03b'): 0 for i in range(8)}
        parts = []
        for rid, order in pairs:
            c, lo, le = [index[rid, order, arm][mode] for arm in ('C', 'L0', 'LE')]
            bits = ''.join(str(int(x['recall_at_10'] > 0)) for x in (c, lo, le))
            cells[bits] += 1
            parts.append(ndcg_decomposition(c['ndcg_at_10'], lo['ndcg_at_10'], le['ndcg_at_10']))
        decomposition = {key: statistics.mean(p[key] for p in parts) for key in parts[0]}
        fail(abs(decomposition['net'] - contrasts['LE-L0']['ndcg_at_10']['mean_difference']) < 1e-12,
             'Attribution does not sum to the paired contrast')
        result[mode] = {'paired_contrasts': contrasts,
                        'order_interaction_LE_minus_L0_CF_minus_shuffle': interaction,
                        'hit_transition_counts_C_L0_LE': cells,
                        'ndcg_decomposition_LE_minus_L0': decomposition}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--base-run-root', type=Path, required=True)
    parser.add_argument('--base-analysis', type=Path, required=True)
    parser.add_argument('--cf-audit', type=Path, required=True)
    parser.add_argument('--runtime', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    fail(not args.output.exists() and not args.output.with_suffix('.html').exists(), 'Refusing to overwrite a frozen analysis')
    fixture = {r['request_id']: r for r in read(args.fixture / 'requests.json')}
    labels = read(args.fixture / 'labels.json')
    states = read(args.fixture / 'tool_states.json')
    selected = read(args.fixture / 'selection.json')['selected_request_ids']
    fail(len(selected) == 32 and len(set(selected)) == 32, 'Expected 32 frozen selected requests')
    cf_audit = read(args.cf_audit)
    fail(cf_audit['status'] == 'passed', 'CF audit failed')
    for name in ('requests', 'tool_states'):
        fail(cf_audit[name + '_sha256'] == digest(args.fixture / (name + '.json')), 'CF fixture mismatch')
    base = read(args.base_analysis)
    fail(base['mode'] == 'full' and base['users'] == 32 and base['reader_rows'] == 192, 'Base is not the complete v2 cohort')
    base_rows, base_files = load_results(args.base_run_root)
    rows, row_files = load_results(args.run_root)
    expected = {(rid, order, 'LE') for rid in selected for order in ORDERS}
    fail(set(rows) == expected, 'LE requires all 64 paired outputs; partial cohorts are not analyzed')
    expected_base = {(rid, order, arm) for rid in selected for order in ORDERS for arm in ('L0', 'LF', 'LS')}
    fail(set(base_rows) == expected_base, 'Base outputs do not match the selected cohort')
    index = {(r['request_id'], r['order'], r['arm']): r for r in base['per_query_metrics']}
    fail(set(index) == expected_base, 'Base metrics are incomplete')
    new_call_ids = set()
    old_call_ids = {r['client_call_id'] for r in base_rows.values()}
    zero_usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0}
    for (rid, order, arm), row in rows.items():
        request = fixture[rid]
        aliases = request['candidate_aliases']
        legal = set(aliases.values())
        target = aliases[labels[rid]['target_id']]
        cf = [aliases[item] for item in states[rid]['full']['ranking']]
        reference = base_rows[rid, order, 'L0']
        fail(row['schema'] == 'controlled_reader_result_v1' and row['arm'] == 'LE', 'Wrong LE schema or label')
        fail(row['memory_actual_mode'] == 'LE_deterministic_recent6_rating_histogram', 'Wrong deterministic memory mode')
        for field in ('user_id', 'domain', 'history_sha256', 'history_facts_sha256', 'candidate_pool_sha256',
                      'tool_payload_sha256', 'cf_ranking_aliases', 'exposed_candidate_aliases', 'history_length'):
            fail(row[field] == reference[field], 'LE changed a fixed input: ' + field)
        fail(row['cf_ranking_aliases'] == cf and len(legal) == 50, 'CF or candidate alias mismatch')
        fail(row['summary_call_id'] is None and row['summary_cache_key'] is None, 'LE must not invent a summary call')
        fail(row['planner_llm_calls'] == 0 and row['format_retry_count'] == 0, 'Unexpected hidden calls')
        cid = row['client_call_id']
        fail(cid not in new_call_ids and cid not in old_call_ids, 'Repeated or reused model call')
        new_call_ids.add(cid)
        usage(row, cid)
        valid = row['parse']['valid']
        fail(type(valid) is bool, 'Unknown parse validity')
        strict = row['strict_ranking_aliases']
        deployed = row['deployed_ranking_aliases']
        fail((valid and len(strict) == 10 and len(set(strict)) == 10 and set(strict) <= legal) or (not valid and strict == []), 'Invalid strict output')
        fail(deployed == (strict if valid else cf[:10]), 'Incorrect CF fallback')
        fail((row['fallback_reason'] is None) == valid, 'Incorrect fallback reason')
        index[rid, order, 'LE'] = {'request_id': rid, 'user_id': request['user_id'], 'domain': request['domain'],
                                   'order': order, 'arm': 'LE', 'history_length': len(request['history']),
                                   'valid': valid, 'usage': row['usage'],
                                   'strict': ranking_metrics(strict, target, valid=valid),
                                   'deployed_cf_fallback': ranking_metrics(deployed, target)}
        c = ranking_metrics(cf, target)
        index[rid, order, 'C'] = {'request_id': rid, 'user_id': request['user_id'], 'domain': request['domain'],
                                  'order': order, 'arm': 'C', 'history_length': len(request['history']), 'valid': True,
                                  'usage': dict(zero_usage), 'strict': c, 'deployed_cf_fallback': dict(c)}
    ledger = audit_client_ledger([args.run_root / ('shard%d' % i) for i in range(3)], list(rows.values()), [])
    fail(ledger['complete'], 'Incomplete client ledger: ' + str(ledger['errors']))
    fail(ledger['consumed_summary_calls'] == 0, 'Unexpected summary construction cost')
    manifests = [read(args.run_root / ('shard%d' % i) / 'manifest.json') for i in range(3)]
    for i, manifest in enumerate(manifests):
        cfg = manifest['configuration']
        old = read(args.base_run_root / ('shard%d' % i) / 'manifest.json')['configuration']
        for key in ('model', 'temperature', 'seed', 'reader_max_tokens', 'http_retries', 'format_retries'):
            fail(cfg[key] == old[key], 'Changed reader configuration: ' + key)
        for name, sha in cfg['fixture_inputs'].items():
            fail(digest(args.fixture / name) == sha, 'Changed fixture: ' + name)
    physical = None
    if args.runtime:
        physical = read(args.runtime)
        fail(physical['passed'], 'Physical ledger check failed')
        fail(physical['physical_usage_totals_known_calls_only'] == ledger['all_successful_usage'], 'Client and physical token totals differ')
        fail(physical['unique_client_call_ids'] == 64, 'Wrong number of physical calls')
    flat = list(index.values())
    groups = {}
    for dim in ('domain', 'order'):
        groups[dim] = {name: arm_stats([r for r in flat if r[dim] == name]) for name in sorted({r[dim] for r in flat})}
    groups['history_length'] = {name: arm_stats([r for r in flat if lo <= r['history_length'] <= hi])
                                for name, lo, hi in [('2-3', 2, 3), ('4-7', 4, 7), ('8+', 8, 10**9)]}
    cf_checks = {r['request_id']: r for r in cf_audit['checks']}
    groups['cf_history_oov'] = {name: arm_stats([r for r in flat if bool(cf_checks[r['request_id']]['history_oov_ids']) == has])
                               for name, has in [('no_oov', False), ('at_least_one_oov', True)]}
    result = {'schema': 'deterministic_factual_memory_analysis_v1', 'users': 32, 'new_reader_rows': 64,
              'scope': 'Exploratory same development users; target-injected fixed50 conditional reranking. LE changes selection, formatting and construction; it is not a single-factor faithfulness intervention.',
              'memory_definition': 'LE: deterministic rating histogram over all history plus six most recent factual title/rating/UTC-date entries. No LLM memory construction.',
              'arm_quality_reliability_costs': arm_stats(flat), 'statistics': paired_statistics(index),
              'descriptive_subgroups_no_confirmatory_tests': groups,
              'new_LE_costs': {'client_usage': ledger['all_successful_usage'], 'memory_construction_llm_usage': dict(zero_usage),
                               'memory_construction_llm_calls': 0, 'memory_update_llm_usage': None,
                               'memory_update_note': 'Not measured; code construction is not zero CPU compute',
                               'server_execution_reconciled': physical is not None},
              'separate_prior_costs': {'v1_debug_tokens': 147289, 'v2_full_tokens': 1149428, 'v3_gate_tokens': 335776,
                                      'probes': 'Separate runtime probes; not included in quality experiment totals'},
              'client_ledger': ledger, 'physical_ledger': physical, 'per_query_metrics': flat,
              'source_files': {'fixture_manifest': digest(args.fixture / 'manifest.json'),
                               'base_analysis': {'path': str(args.base_analysis), 'sha256': digest(args.base_analysis)},
                               'base_outputs': base_files, 'new_outputs': row_files},
              'limits': ['Both orders averaged within user before 5,000-replicate bootstrap; 32 independent users, not 64.',
                         'LE was added after v2 reliability findings; this is development exploration, not a prespecified confirmatory result.',
                         'No noninferiority margin was specified. A CI spanning zero does not prove similar quality.',
                         'All readers have the CF prior and all 50 candidates. No text-only or content-only arm or token-budget sweep.',
                         'Generated LS has independently audited factual errors; do not equate LS JSON validity with semantic correctness.',
                         'Static metadata and event-time cutoff do not reconstruct historical item metadata.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    render(result, args.output.with_suffix('.html'), args.output.name)
    print(json.dumps({'output': str(args.output), 'users': 32, 'new_reader_rows': 64,
                      'new_costs': result['new_LE_costs'], 'LE': result['arm_quality_reliability_costs']['LE'],
                      'paired': result['statistics']}))


def render(result, path, json_name):
    rows = []
    for arm in ARMS:
        q = result['arm_quality_reliability_costs'][arm]
        rows.append([arm, f(q['strict']['ndcg_at_10']), f(q['strict']['recall_at_10']),
                     f(q['deployed_cf_fallback']['ndcg_at_10']), f(q['deployed_cf_fallback']['recall_at_10']),
                     '%d/%d' % (q['invalid_outputs'], q['queries']),
                     '%.2f' % q['query_mean_input_tokens'], '%.2f' % q['query_mean_output_tokens']])
    content = ['<h1>Deterministic factual-memory control</h1>', '<p>' + cell(result['scope']) + '</p>',
               '<p>' + cell(result['memory_definition']) + '</p>',
               '<p>C/L0/LF/LS are unchanged frozen v2 results. LE alone adds 64 new reader calls. Invalid output: strict score zero; deployed score uses the predeclared CF ranking. Tool tokens are already included in query input.</p>',
               table(['Arm', 'Strict NDCG', 'Strict Recall', 'CF-fallback NDCG', 'CF-fallback Recall', 'Invalid', 'Query input', 'Query output'], rows),
               '<h2>Paired LE differences</h2>',
               table(['Contrast', 'Strict ΔNDCG [95% CI]', 'CF-fallback ΔNDCG [95% CI]'],
                     [[contrast, interval(result['statistics']['strict']['paired_contrasts'][contrast]['ndcg_at_10']),
                       interval(result['statistics']['deployed_cf_fallback']['paired_contrasts'][contrast]['ndcg_at_10'])]
                      for contrast in ('LE-C', 'LE-L0', 'LE-LF', 'LE-LS')]),
               '<h2>Same memories, different presentation orders</h2>',
               table(['Order', 'Arm', 'Strict NDCG', 'CF-fallback NDCG', 'Invalid'],
                     [[order, arm, f(q['strict']['ndcg_at_10']), f(q['deployed_cf_fallback']['ndcg_at_10']),
                       '%d/%d' % (q['invalid_outputs'], q['queries'])]
                      for order, group in result['descriptive_subgroups_no_confirmatory_tests']['order'].items()
                      for arm, q in group.items()]),
               '<p>LE−L0 order interaction, CF order minus shuffle: ' + cell(interval(result['statistics']['deployed_cf_fallback']['order_interaction_LE_minus_L0_CF_minus_shuffle']['ndcg_at_10'])) + '. One deterministic shuffle; exploratory.</p>',
               '<h2>Costs and scope</h2><pre>' + cell(json.dumps({'new_LE_costs': result['new_LE_costs'], 'separate_prior_costs': result['separate_prior_costs']}, indent=2)) + '</pre>',
               '<ul>' + ''.join('<li>' + cell(s) + '</li>' for s in result['limits']) + '</ul>',
               '<p><a href="' + cell(json_name) + '">Complete JSON, attribution cells, subgroups and client/physical accounting</a></p>']
    path.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>Factual memory control</title><style>body{font:16px/1.5 system-ui;max-width:1200px;margin:32px auto;padding:0 24px}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:left}th{background:#eef3f8}pre{white-space:pre-wrap}</style><body>' + '\n'.join(content) + '</body></html>')


if __name__ == '__main__':
    main()
