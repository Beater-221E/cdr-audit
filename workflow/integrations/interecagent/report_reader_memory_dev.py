"""Render frozen reader-memory analyses and add paired order diagnostics.

No model calls, ranking repair, or changes to experimental inputs are made.
"""
import argparse
import hashlib
import html
import json
import statistics
from pathlib import Path

from reader_memory_statistics import paired_user_interval


def read_json(path):
    return json.loads(Path(path).read_text())


def mean(values):
    return statistics.mean(values)


def order_addendum(analysis):
    rows = analysis['per_query_metrics']
    index = {}
    users = {}
    for row in rows:
        if row['arm'] not in ('L0', 'LF', 'LS'):
            continue
        key = (row['request_id'], row['order'], row['arm'])
        if key in index:
            raise ValueError('Duplicate paired result: %r' % (key,))
        index[key] = row
        users[row['request_id']] = row['user_id']
    expected = {(request_id, order, arm) for request_id in users
                for order in ('cf', 'shuffle') for arm in ('L0', 'LF', 'LS')}
    if set(index) != expected:
        raise ValueError('Order diagnostic requires a complete paired cohort')
    by_user = {}
    for request_id, user_id in users.items():
        by_user.setdefault(user_id, []).append(request_id)
    result = {
        'definition': '(LS-L0) with CF display order minus (LS-L0) with shuffled display order',
        'scope': 'Post hoc exploratory diagnostic; one deterministic shuffle, not an estimate across random permutations',
        'independent_unit': 'User; average multiple requests before bootstrap',
        'statistics': {}, 'invalid_outputs_by_order': {},
        'common_valid_subsets': {},
    }
    for evaluation in ('strict', 'deployed_cf_fallback'):
        result['statistics'][evaluation] = {}
        for metric in ('ndcg_at_10', 'recall_at_10'):
            differences = {}
            for user_id in sorted(by_user):
                contrasts = []
                for request_id in by_user[user_id]:
                    def val(order, arm):
                        return index[request_id, order, arm][evaluation][metric]
                    contrasts.append((val('cf', 'LS') - val('cf', 'L0'))
                                     - (val('shuffle', 'LS') - val('shuffle', 'L0')))
                differences[user_id] = mean(contrasts)
            result['statistics'][evaluation][metric] = paired_user_interval(differences)
    for order in ('cf', 'shuffle'):
        result['invalid_outputs_by_order'][order] = {}
        for arm in ('L0', 'LF', 'LS'):
            chosen = [row for row in index.values() if row['order'] == order and row['arm'] == arm]
            invalid = sum(not row['valid'] for row in chosen)
            result['invalid_outputs_by_order'][order][arm] = {
                'queries': len(chosen), 'invalid': invalid, 'invalid_rate': invalid / len(chosen)}
    for name, required in [('L0_LS_both_orders', ('L0', 'LS')),
                           ('all_reader_arms_both_orders', ('L0', 'LF', 'LS'))]:
        kept = [user_id for user_id in sorted(by_user)
                if all(index[request_id, order, arm]['valid']
                       for request_id in by_user[user_id]
                       for order in ('cf', 'shuffle') for arm in required)]
        subset = {'users': len(kept), 'selected_user_ids': kept,
                  'selection_warning': 'Selected using post-treatment output validity; descriptive only, never replaces the all-user analysis',
                  'metrics_by_order': {}, 'ls_minus_l0_by_order': {}}
        for order in ('cf', 'shuffle'):
            subset['metrics_by_order'][order] = {}
            for arm in required:
                subset['metrics_by_order'][order][arm] = {
                    metric: mean([mean([index[request_id, order, arm]['strict'][metric]
                                        for request_id in by_user[user_id]]) for user_id in kept])
                    for metric in ('ndcg_at_10', 'recall_at_10')}
            subset['ls_minus_l0_by_order'][order] = {
                metric: subset['metrics_by_order'][order]['LS'][metric]
                - subset['metrics_by_order'][order]['L0'][metric]
                for metric in ('ndcg_at_10', 'recall_at_10')}
        result['common_valid_subsets'][name] = subset
    return result


def cell(value):
    return html.escape(str(value))


def table(headers, rows):
    return '<table><thead><tr>' + ''.join('<th>' + cell(v) + '</th>' for v in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join('<td>' + cell(v) + '</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>'


def f(value):
    return '—' if value is None else '%.5f' % value


def interval(record):
    return '%+.5f [%+.5f, %+.5f]' % (record['mean_difference'], *record['ci95'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis', required=True)
    parser.add_argument('--runtime', required=True)
    parser.add_argument('--runtime-epochs')
    parser.add_argument('--reliability-audit')
    parser.add_argument('--prior-completed-experiment-tokens', type=int, default=0)
    parser.add_argument('--output-prefix', required=True)
    args = parser.parse_args()
    analysis = read_json(args.analysis)
    runtime = read_json(args.runtime)
    if not runtime['passed']:
        raise ValueError('Physical ledger reconciliation failed')
    if runtime['physical_usage_totals_known_calls_only'] != analysis['costs']['client_recorded_total_usage']:
        raise ValueError('Physical and client totals disagree')
    addendum = order_addendum(analysis)
    source_paths = [args.analysis, args.runtime]
    extras = {}
    for name, path in [('runtime_epochs', args.runtime_epochs), ('reliability_audit', args.reliability_audit)]:
        if path:
            extras[name] = read_json(path)
            source_paths.append(path)
    output = {
        'schema': 'reader_memory_report_addendum_v1',
        'source_files': {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in source_paths},
        'order_diagnostics': addendum,
        'physical_accounting': {'verified': True, 'calls': runtime['unique_client_call_ids'],
                                'usage': runtime['physical_usage_totals_known_calls_only']},
        'prior_v1_debug_tokens_excluded_from_current_version': 147289,
        'prior_completed_experiment_tokens_excluded_from_current_version': args.prior_completed_experiment_tokens,
        'extra_audits': extras,
        'limitations': [analysis['scope'], 'No causal semantic or attention mechanism identified.',
                        'Bootstrap intervals are exploratory; this is not a fresh held-out confirmation.',
                        'No prespecified equivalence or noninferiority margin: a confidence interval spanning zero does not establish similar quality.',
                        'Static item metadata is not a reconstructed historical metadata snapshot.',
                        'CF contains offline collaborative information; zero LLM tokens is not zero compute cost.',
                        'This stage did not run a text-only arm, a content-only tool, a token-budget sweep, or a source-domain-history intervention.',
                        'Summary format validity does not establish semantic factuality.'],
    }
    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    prefix.with_suffix('.json').write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    quality_rows = []
    for arm in ('C', 'L0', 'LF', 'LS'):
        q = analysis['arm_quality_reliability_costs'][arm]
        quality_rows.append([arm, f(q['strict']['ndcg_at_10']), f(q['strict']['recall_at_10']),
                             f(q['deployed_cf_fallback']['ndcg_at_10']), f(q['deployed_cf_fallback']['recall_at_10']),
                             '%.2f%%' % (100 * q['invalid_rate']),
                             '%.2f' % q['query_mean_input_tokens'], '%.2f' % q['query_mean_output_tokens']])
    sections = [
        '<h1>Controlled reader memory experiment</h1>',
        '<p>32 development users, 16 per domain; 50 fixed candidates; the same 7B model; two candidate presentation orders per user. C = direct CF; L0 = tool results only; LF = tool + full factual history; LS = tool + generated summary.</p>',
        '<p><strong>All-user results are primary.</strong> Invalid reader outputs receive zero in strict evaluation and the predeclared CF ranking in deployed evaluation. One user contributes one statistical unit after averaging both orders.</p>',
        table(['Arm', 'Strict NDCG@10', 'Strict Recall@10', 'CF-fallback NDCG@10', 'CF-fallback Recall@10', 'Invalid', 'Query input tokens', 'Query output tokens'], quality_rows),
        '<p>Interpretation rule: judge text against both L0 and C. Beating LF alone does not show new preference information: formatting failures, summary errors, and candidate presentation can change that contrast. A numerical improvement is not an identified semantic mechanism.</p>',
        '<h2>Paired contrasts</h2>',
        table(['Contrast', 'Strict ΔNDCG [95% user bootstrap]', 'CF-fallback ΔNDCG [95% user bootstrap]'],
              [[contrast, interval(analysis['statistics']['strict']['paired_contrasts'][contrast]['ndcg_at_10']),
                interval(analysis['statistics']['deployed_cf_fallback']['paired_contrasts'][contrast]['ndcg_at_10'])]
               for contrast in ('LS-L0', 'LS-C', 'LF-L0', 'LF-C', 'LS-LF', 'L0-C')]),
        '<h2>Presentation order is an intervention, not another user</h2>',
        '<p>The same summary, candidates, explicit CF rank and score are shown in CF order or one fixed shuffle. Selecting the better order after seeing outcomes would overstate text gains.</p>',
        table(['Order', 'Arm', 'Users', 'Strict NDCG', 'CF-fallback NDCG', 'Invalid outputs'],
              [[order, arm, group[arm]['users'], f(group[arm]['strict']['ndcg_at_10']),
                f(group[arm]['deployed_cf_fallback']['ndcg_at_10']),
                '%d/%d' % (addendum['invalid_outputs_by_order'][order][arm]['invalid'], group[arm]['queries'])]
               for order, group in analysis['descriptive_subgroups_no_confirmatory_tests']['order'].items()
               for arm in ('L0', 'LF', 'LS')]),
        '<p>Interaction = (LS−L0) in CF order − (LS−L0) in shuffled order. Strict: ' + cell(interval(addendum['statistics']['strict']['ndcg_at_10'])) + '; with CF fallback: ' + cell(interval(addendum['statistics']['deployed_cf_fallback']['ndcg_at_10'])) + '. This is a post hoc exploratory diagnostic with one shuffle.</p>',
        '<details><summary>Common-valid subsets (post-treatment selection; descriptive only)</summary><pre>' + cell(json.dumps(addendum['common_valid_subsets'], indent=2)) + '</pre></details>',
        '<h2>Repair versus improvement beyond CF</h2>',
        '<p>These are exact score accounting identities, not evidence of a semantic or attention mechanism. The four signed parts sum to LS−L0.</p>',
        table(['Evaluation', 'Repair below CF', 'Gain above CF', 'Lose above CF', 'Worsen below CF', 'Net LS−L0'],
              [[evaluation] + [f(analysis['statistics'][evaluation]['ndcg_decomposition'][key])
                               for key in ('repair_below_cf', 'gain_above_cf', 'lose_above_cf', 'worsen_below_cf', 'net')]
               for evaluation in ('strict', 'deployed_cf_fallback')]),
        '<p>Recall cells encode C/L0/LS hit status, in that order. Counts below are request-order observations (64), not 64 independent users.</p>',
        table(['C/L0/LS', 'Strict count', 'CF-fallback count'], [[bits,
              round(64 * analysis['statistics']['strict']['hit_transition_cells'][bits]),
              round(64 * analysis['statistics']['deployed_cf_fallback']['hit_transition_cells'][bits])]
              for bits in sorted(analysis['statistics']['strict']['hit_transition_cells'])]),
        '<h2>Measured token costs</h2>',
        '<p>Tool-result tokens are already in query input usage. Each summary is built once per user, not once per presentation-order repetition. Updates were not measured. CF has zero LLM tokens but nonzero model training and scoring cost.</p>',
        table(['Quantity', 'Input', 'Output', 'Total'],
              [[name, costs['prompt_tokens'], costs['completion_tokens'], costs['total_tokens']]
               for name, costs in [('Reader calls (192)', analysis['costs']['reader_actual_usage']),
                                   ('Summary construction (32)', analysis['costs']['summary_construction_unique_usage']),
                                   ('All 224 calls, physical ledger verified', runtime['physical_usage_totals_known_calls_only'])]]),
        '<p>Summary construction per user: %.2f input + %.2f output tokens. Prior v1 debugging consumed 147,289 tokens and is excluded from the current-version quality results and totals.</p>' %
        (analysis['costs']['summary_construction_unique_usage']['mean_per_history_input_tokens'],
         analysis['costs']['summary_construction_unique_usage']['mean_per_history_output_tokens']),
        '<p>Other completed experimental versions excluded from this version: %d tokens. These costs remain part of the project research ledger.</p>' % args.prior_completed_experiment_tokens,
        table(['Hypothetical queries per built memory', 'L0 total/query', 'LF total/query', 'LS query + amortized build'],
              [[q] + ['%.2f' % row[arm] for arm in ('L0', 'LF', 'LS')]
               for q, row in analysis['costs']['hypothetical_amortized_query_plus_build_tokens'].items()]),
        '<p>Q = 1/5/20 is a reuse sensitivity assumption, not measured longitudinal service. The two presentation-order repetitions do not demonstrate real user reuse.</p>',
        '<h2>Scope and reliability</h2>',
        '<ul>' + ''.join('<li>' + cell(x) + '</li>' for x in output['limitations']) + '</ul>',
        '<p>The 29 OOV history events belong to 7 users (267 history events total). Subgroup correlations do not establish that text repairs missing CF coverage.</p>',
    ]
    subgroup_rows = []
    for dim in ('domain', 'history_length', 'cf_history_oov'):
        for group_name, group in analysis['descriptive_subgroups_no_confirmatory_tests'][dim].items():
            subgroup_rows.append([dim, group_name, group['C']['users']] +
                                 [f(group[a]['deployed_cf_fallback']['ndcg_at_10']) for a in ('C', 'L0', 'LF', 'LS')])
    sections.extend(['<details><summary>Exploratory subgroups: CF-fallback NDCG@10</summary>',
                     table(['Dimension', 'Group', 'Users', 'C', 'L0', 'LF', 'LS'], subgroup_rows), '</details>'])
    for name, audit in extras.items():
        sections.append('<details><summary>' + cell(name) + '</summary><pre>' + cell(json.dumps(audit, indent=2, ensure_ascii=False)) + '</pre></details>')
    sections.append('<h2>Source artifacts</h2><ul>' + ''.join('<li><a href="' + cell(str(Path(path).resolve())) + '">' + cell(Path(path).name) + '</a> SHA256 ' + digest + '</li>' for path, digest in output['source_files'].items()) + '</ul>')
    document = '<!doctype html><html lang="en"><meta charset="utf-8"><title>Reader-memory experiment</title><style>body{font:16px/1.5 system-ui;max-width:1300px;margin:32px auto;padding:0 24px;color:#20242b}table{border-collapse:collapse;width:100%;margin:18px 0;font-size:14px}th,td{text-align:left;border-bottom:1px solid #ddd;padding:9px}th{background:#eef3f8}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}h2{margin-top:32px}details{margin:20px 0}</style><body>' + '\n'.join(sections) + '</body></html>'
    prefix.with_suffix('.html').write_text(document)
    print(json.dumps({'report': str(prefix.with_suffix('.html')), 'addendum': str(prefix.with_suffix('.json')),
                      'order_interaction_ndcg': addendum['statistics'],
                      'common_valid_users': {k: v['users'] for k, v in addendum['common_valid_subsets'].items()}}))


if __name__ == '__main__':
    main()
