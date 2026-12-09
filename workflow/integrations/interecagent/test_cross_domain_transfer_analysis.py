"""Offline contracts for missing targets, failures, pairing and source effects."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from cross_domain_transfer_analysis import analyze, score_rows, paired_contrasts, primary_decision, bootstrap_values, validate_native, validate_provenance, validate_completion, file_hash, ranking_metrics, ARMS, READER_ARMS, ORDERS


def fixture(n=3):
    requests, labels, results = [], {}, []
    items = ['i%02d' % i for i in range(50)]
    cross = items[2:] + items[:2]
    for i in range(n):
        rid = 'r%d' % i
        requests.append({'request_id': rid, 'user_id': 'u%d' % i, 'domain': 'target', 'source_domain': 'source', 'stratum': 'sparse',
                         'candidates': list(items), 'candidate_aliases': {item: 'C%02d' % (j + 1) for j, item in enumerate(items)},
                         'candidate_orders': {'cf': list(items), 'shuffled': list(reversed(items))},
                         'tool_states': {name: {'ranking': ranking, 'raw_scores': {item: float(50 - j) for j, item in enumerate(ranking)}} for name, ranking in [('target', list(items)), ('cross', list(cross))]},
                         'memories': {'target': 'target facts', 'source': 'source facts', 'combined': 'target and source facts'}})
        labels[rid] = items[0]
        for order in ORDERS:
            for arm in READER_ARMS:
                results.append({'request_id': rid, 'user_id': 'u%d' % i, 'domain': 'target', 'arm': arm, 'order': order,
                                'ranking': list(items[:10]), 'valid': True, 'errors': [],
                                'usage': {'prompt_tokens': 100, 'completion_tokens': 20, 'total_tokens': 120},
                                'input_tokens': 100, 'output_tokens': 20, 'call_id': '-'.join((rid, order, arm))})
    return requests, labels, results


def native_fixture(requests, labels):
    rows = []
    for request in requests:
        rid = request['request_id']
        row = {key: request[key] for key in ('request_id', 'user_id', 'domain', 'stratum')}
        row['target_item_id'] = labels[rid]
        for arm, tool in (('C0', 'target'), ('C1', 'cross')):
            ranking = request['tool_states'][tool]['ranking']
            row['target_rank_' + arm] = ranking.index(labels[rid]) + 1 if labels[rid] in ranking else None
            row[arm + '_top10'] = list(ranking[:10])
            metrics = ranking_metrics(ranking, labels[rid])
            row[arm + '_ndcg10'] = metrics['ndcg_at_10']
            row[arm + '_recall10'] = metrics['recall_at_10']
        rows.append(row)
    return rows


class AnalysisContracts(unittest.TestCase):
    def test_completion_marker_hashes_are_verified_without_rewriting_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ('requests.jsonl', 'labels.json', 'backend_native.jsonl', 'protocol.json', 'selection.json', 'manifest.json')
            for name in names:
                (root / name).write_text('{}\n')
            marker = {'status': 'frozen_no_llm_calls', 'output_sha256': {name: file_hash(root / name) for name in names}}
            (root / 'DONE.json').write_text(json.dumps(marker))
            self.assertTrue(validate_completion(root)['all_declared_output_hashes_match'])
            (root / 'labels.json').write_text('{"changed": true}\n')
            with self.assertRaisesRegex(ValueError, 'differs from completion marker'):
                validate_completion(root)
            (root / 'labels.json').write_text('{}\n')
            del marker['output_sha256']['labels.json']
            (root / 'DONE.json').write_text(json.dumps(marker))
            with self.assertRaisesRegex(ValueError, 'omits required inputs'):
                validate_completion(root)

    def test_structured_labels_and_shuffled_alias_bijection_preserve_metrics(self):
        requests, labels, results = fixture()
        native = native_fixture(requests, labels)
        expected = analyze(requests, labels, results, native, replicates=30)
        records = {rid: {'target_item_id': target, 'target_timestamp': 200, 'target_rating': 5.0} for rid, target in labels.items()}
        for row in requests:
            aliases = list(row['candidate_aliases'].values())
            row['candidate_aliases'] = dict(zip(row['candidates'], aliases[7:] + aliases[:7]))
        actual = analyze(requests, records, results, native, replicates=30)
        self.assertEqual(expected, actual)
        for key in ('target_item_id', 'target_timestamp', 'target_rating'):
            broken = copy.deepcopy(records)
            del broken['r0'][key]
            with self.subTest(missing=key), self.assertRaises(ValueError):
                analyze(requests, broken, results, native, replicates=10)
        requests[0]['candidate_aliases']['i00'] = 'wrong-alias'
        with self.assertRaises(ValueError):
            score_rows(requests, records, results)

    def test_confirmation_provenance_rejects_dev_overlap_or_protocol_drift(self):
        requests, labels, _ = fixture(n=4)
        for row in requests:
            row.update(phase='confirm', prediction_timestamp=200, alpha=1.0)
        records = {rid: {'target_item_id': target, 'target_timestamp': 200, 'target_rating': 5.0} for rid, target in labels.items()}
        selected = [{key: row[key] for key in ('request_id', 'user_id', 'domain', 'source_domain', 'stratum', 'phase')} for row in requests]
        for row in selected:
            row['target_timestamp'] = 200
        selected.append({**selected[0], 'request_id': 'dev0', 'user_id': 'dev-user', 'phase': 'dev'})
        selection = {'requests': selected, 'smoke_request_ids': list(labels)}
        manifest = {'requests': 4, 'users': 4, 'phase_counts': {'confirm': 4}, 'cohort_phase_counts': {'confirm': 4, 'dev': 1},
                    'source_alpha': 1.0, 'source_cf_abandoned_if_alpha_zero': False}
        protocol = {'schema': 'cross-domain-transfer-v1', 'primary_contrasts': ['D-C', 'D-C1_native'],
                    'practical_margin_absolute_ndcg': .01, 'primary_intervals': '97.5% marginal percentile intervals'}
        valid = (requests, records, protocol, selection, manifest)
        self.assertEqual(validate_provenance(*valid)['development_users_excluded'], 1)
        zero_alpha = copy.deepcopy(valid)
        zero_alpha[4].update(source_alpha=0.0, source_cf_abandoned_if_alpha_zero=True)
        for row in zero_alpha[0]:
            row['alpha'] = 0.0
            row['tool_states']['cross'] = copy.deepcopy(row['tool_states']['target'])
        degenerate = validate_provenance(*zero_alpha)
        self.assertTrue(degenerate['factorial_degenerate'])
        self.assertTrue(degenerate['source_cf_abandoned_if_alpha_zero'])
        self.assertIn('cannot establish', degenerate['factorial_interpretation'])
        zero_alpha[0][0]['tool_states']['cross']['raw_scores']['i00'] += 1
        with self.assertRaisesRegex(ValueError, 'identical frozen tool states'):
            validate_provenance(*zero_alpha)
        mutations = [(3, lambda x: x['requests'][-1].update(user_id='u0')),
                     (3, lambda x: x['requests'][0].update(phase='dev')),
                     (0, lambda x: x[0].update(phase='dev')),
                     (0, lambda x: x[0].update(prediction_timestamp=199)),
                     (2, lambda x: x.update(primary_contrasts=['D-C', 'D-C1'])),
                     (2, lambda x: x.update(practical_margin_absolute_ndcg=0)),
                     (2, lambda x: x.update(primary_intervals='95% percentile intervals')),
                     (4, lambda x: x.update(requests=5))]
        for index, mutate in mutations:
            changed = copy.deepcopy(valid)
            mutate(changed[index])
            with self.subTest(index=index), self.assertRaises(ValueError):
                validate_provenance(*changed)

    def test_unretrieved_target_stays_zero_in_all_six_arms(self):
        requests, labels, results = fixture()
        labels['r0'] = 'outside-the-frozen-candidate-pool'
        report = analyze(requests, labels, results, native_fixture(requests, labels), replicates=30)
        self.assertEqual(report['users'], 3)
        self.assertEqual(report['candidate_coverage']['users_without_target_in_common_pool'], 1)
        missing = [row for row in report['per_query_metrics'] if row['request_id'] == 'r0']
        self.assertEqual(len(missing), len(ARMS) * len(ORDERS))
        self.assertTrue(all(row[mode]['ndcg_at_10'] == row[mode]['recall_at_10'] == 0 for row in missing for mode in ('strict', 'cf_fallback')))

    def test_invalid_rankings_use_their_own_cf_not_a_shared_fallback(self):
        requests, labels, results = fixture()
        for row in results:
            if row['request_id'] == 'r0':
                row.update(valid=False, ranking=[], errors=['invalid_json'])
        rows = {row['arm']: row for row in score_rows(requests, labels, results) if row['request_id'] == 'r0' and row['order'] == 'cf'}
        self.assertEqual(rows['A']['strict']['recall_at_10'], 0)
        self.assertEqual(rows['A']['cf_fallback']['recall_at_10'], 1)
        self.assertEqual(rows['D']['cf_fallback']['recall_at_10'], 0)
        self.assertEqual(rows['D']['usage']['total_tokens'], 120)

    def test_missing_duplicate_unknown_ids_and_inconsistent_usage_fail(self):
        original = fixture()
        cases = []
        cases.append(original[2][:-1])
        cases.append(original[2] + [copy.deepcopy(original[2][0])])
        unknown = copy.deepcopy(original[2]); unknown[0]['ranking'][0] = 'not-a-candidate'; cases.append(unknown)
        usage = copy.deepcopy(original[2]); usage[0]['input_tokens'] += 1; cases.append(usage)
        repeated_call = copy.deepcopy(original[2]); repeated_call[1]['call_id'] = repeated_call[0]['call_id']; cases.append(repeated_call)
        for rows in cases:
            with self.subTest(rows=len(rows)):
                with self.assertRaises(ValueError):
                    score_rows(original[0], original[1], rows)

    def test_orders_are_averaged_within_users_before_bootstrap(self):
        requests, labels, results = fixture(n=2)
        for row in results:
            row['ranking'] = list(requests[0]['candidates'][1:11])
            if row['arm'] == 'D' and row['request_id'] == 'r0' and row['order'] == 'cf':
                row['ranking'] = list(requests[0]['candidates'][:10])
        contrasts = paired_contrasts(score_rows(requests, labels, results), replicates=100)
        delta = contrasts['D-C']['strict']['ndcg_at_10']
        self.assertEqual(delta['n_users'], 2)
        self.assertEqual(delta['mean_difference'], .25)
        self.assertEqual(delta['positive_users'], 1)

    def test_source_path_interaction_is_a_paired_difference_of_differences(self):
        requests, labels, results = fixture()
        miss = requests[0]['candidates'][1:11]
        for row in results:
            if row['arm'] in ('A', 'C'):
                row['ranking'] = list(miss)
        contrasts = paired_contrasts(score_rows(requests, labels, results), replicates=30)
        for mode in ('strict', 'cf_fallback'):
            self.assertEqual(contrasts['D-C'][mode]['ndcg_at_10']['mean_difference'], 1)
            self.assertEqual(contrasts['B-A'][mode]['ndcg_at_10']['mean_difference'], 1)
            self.assertEqual(contrasts['source_text_by_tool_interaction_(D-C)-(B-A)'][mode]['ndcg_at_10']['mean_difference'], 0)

    def test_practical_gain_requires_both_corrected_lower_bounds_strictly_above_delta(self):
        requests, labels, results = fixture()
        scored = score_rows(requests, labels, results)
        native = validate_native(requests, labels, native_fixture(requests, labels))
        for row in scored:
            if row['arm'] in ('C', 'C1'):
                row['strict']['ndcg_at_10'] = 0.0
            elif row['arm'] == 'D':
                row['strict']['ndcg_at_10'] = .01
        self.assertFalse(primary_decision(scored, native, replicates=100)['both_primary_lower_bounds_exceed_delta'])
        for row in scored:
            if row['arm'] == 'D':
                row['strict']['ndcg_at_10'] = .02
        self.assertTrue(primary_decision(scored, native, replicates=100)['both_primary_lower_bounds_exceed_delta'])
        for row in native.values():
            row['C1_native']['ndcg_at_10'] = .03
        decision = primary_decision(scored, native, replicates=100)
        self.assertTrue(decision['comparisons']['D-C']['lower_bound_exceeds_delta'])
        self.assertFalse(decision['both_primary_lower_bounds_exceed_delta'])
        self.assertIn('does not establish ineffectiveness', decision['interpretation'])

    def test_corrected_interval_contains_the_descriptive_interval(self):
        interval = bootstrap_values((-.2, -.1, 0., .1, .3), 1000, 20261111)
        self.assertLessEqual(interval['ci97_5'][0], interval['ci95'][0])
        self.assertGreaterEqual(interval['ci97_5'][1], interval['ci95'][1])

    def test_missing_duplicate_and_inconsistent_native_records_fail(self):
        requests, labels, results = fixture()
        native = native_fixture(requests, labels)
        cases = [None, native[:-1], native + [copy.deepcopy(native[0])]]
        wrong_label = copy.deepcopy(native); wrong_label[0]['target_item_id'] = 'wrong'; cases.append(wrong_label)
        wrong_rank = copy.deepcopy(native); wrong_rank[0]['target_rank_C0'] = 2; cases.append(wrong_rank)
        wrong_score = copy.deepcopy(native); wrong_score[0]['C0_ndcg10'] = .5; cases.append(wrong_score)
        zero_rank = copy.deepcopy(native); zero_rank[0]['target_rank_C1'] = 0; cases.append(zero_rank)
        for rows in cases:
            with self.subTest(native=type(rows).__name__):
                with self.assertRaises(ValueError):
                    analyze(requests, labels, results, rows, replicates=10)

    def test_native_retrieval_hits_outside_common_pool_are_not_replaced(self):
        requests, labels, results = fixture(n=2)
        for rid in labels:
            labels[rid] = 'outside-common-pool'
        native = native_fixture(requests, labels)
        for row in native:
            row['C1_top10'] = [labels[row['request_id']], *row['C1_top10'][:9]]
            row['target_rank_C1'] = 1
            row['C1_ndcg10'] = row['C1_recall10'] = 1.0
        report = analyze(requests, labels, results, native, replicates=30)
        self.assertEqual(report['arms']['C1']['strict']['ndcg_at_10'], 0)
        self.assertEqual(report['native_backend_evaluation']['arms']['C1_native']['ndcg_at_10'], 1)
        self.assertEqual(report['primary_decision']['comparisons']['D-C1_native']['mean_difference'], -1)
        self.assertEqual(report['primary_decision']['comparisons']['D-C1_native']['n_users'], 2)


if __name__ == '__main__':
    unittest.main()
