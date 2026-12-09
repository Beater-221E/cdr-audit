"""Statistical contract tests; synthetic ranks are not recommendation evidence."""
import copy
import math
import unittest

import analyze_reader_memory_factual_extended as analysis
from reader_memory_statistics import ranking_metrics


def synthetic_index():
    index = {}
    cases = [('u1', 'cf', 1, 2, 1, True), ('u1', 'shuffle', 1, 1, None, False),
             ('u2', 'cf', 20, None, 3, True), ('u2', 'shuffle', 20, 3, 4, True)]
    for user, order, cr, lr, tr, valid in cases:
        for arm, rank in (('C', cr), ('L0', lr), ('LS', tr)):
            ranking = ['x%d' % i for i in range(50)]
            if rank is not None:
                ranking[rank - 1] = 'target'
            strict = ranking_metrics(ranking[:10], 'target', valid=(valid or arm != 'LS'))
            cf = 1 / math.log2(cr + 1) if cr <= 10 else 0
            deployed = strict if valid or arm != 'LS' else dict(ndcg_at_10=cf, recall_at_10=float(cf > 0))
            index[user, order, arm] = dict(request_id=user, user_id=user, domain='synthetic', order=order,
                arm=arm, history_length=2, valid=valid or arm != 'LS',
                usage=dict(prompt_tokens=10, completion_tokens=3, total_tokens=13),
                strict=strict, deployed_cf_fallback=deployed)
    return index


class PairedEvidenceTests(unittest.TestCase):
    def test_user_is_the_resampling_unit(self):
        rows = [dict(user_id='u1', v=0), dict(user_id='u1', v=2),
                dict(user_id='u2', v=8), dict(user_id='u2', v=10)]
        result = analysis.paired(rows, lambda row: row['v'])
        self.assertEqual(result['n_users'], 2)
        self.assertEqual(result['mean_difference'], 5)
        self.assertEqual(result['ci95'], [1, 9])

    def test_rank_partition_counts_within_hits_and_keeps_invalid(self):
        index = synthetic_index()
        strict = analysis.attribution(index, 'LS', 'strict')
        deployed = analysis.attribution(index, 'LS', 'deployed_cf_fallback')
        ranks = strict['target_rank_changes_vs_L0']
        for name in ('new_hit', 'lost_hit', 'both_hit_rank_improved', 'both_hit_rank_worsened'):
            self.assertEqual(ranks[name]['queries'], 1)
        self.assertEqual(deployed['target_rank_changes_vs_L0']['lost_hit']['queries'], 0)
        self.assertEqual(strict['hit_transitions_C_L0_text']['001']['queries'], 1)
        expected = ((1 - 1 / math.log2(3)) - 1 + .5 + (1 / math.log2(5) - .5)) / 4
        self.assertAlmostEqual(ranks['net_ndcg']['mean_difference'], expected)
        self.assertAlmostEqual(strict['ndcg_decomposition']['net']['mean_difference'], expected)
        self.assertEqual(ranks['net_ndcg']['n_users'], 2)
        self.assertAlmostEqual(deployed['ndcg_decomposition']['net']['mean_difference'] - expected, .25)

    def test_order_interaction_is_a_paired_difference(self):
        result = analysis.order_effects(synthetic_index())['LS-L0']['interaction_cf_minus_shuffle']['strict']['ndcg_at_10']
        u1 = (1 - 1 / math.log2(3)) - (-1)
        u2 = .5 - (1 / math.log2(5) - .5)
        self.assertEqual(result['n_users'], 2)
        self.assertAlmostEqual(result['mean_difference'], (u1 + u2) / 2)

    def test_saved_metric_tampering_and_duplicates_rejected(self):
        index = synthetic_index()
        report = dict(per_query_metrics=copy.deepcopy(list(index.values())))
        analysis.verify_report(index, report, ('C', 'L0', 'LS'))
        report['per_query_metrics'][0]['strict']['ndcg_at_10'] = .123
        with self.assertRaisesRegex(ValueError, 'Saved score mismatch'):
            analysis.verify_report(index, report, ('C', 'L0', 'LS'))
        report = dict(per_query_metrics=list(index.values()) + [next(iter(index.values()))])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            analysis.verify_report(index, report, ('C', 'L0', 'LS'))

    def test_summary_build_counted_once_and_updates_unknown(self):
        build = dict(prompt_tokens=80, completion_tokens=20, total_tokens=100)
        ledger = dict(consumed_summary_usage=build,
                      all_successful_usage=dict(prompt_tokens=200, completion_tokens=60, total_tokens=260))
        base = dict(costs=dict(summary_construction_unique_usage=build))
        result = analysis.costs(synthetic_index(), base, ledger, None, [dict(usage=build)])
        self.assertEqual(result['by_arm']['LS']['hypothetical_query_plus_build']['1']['total_tokens'], 63)
        self.assertEqual(result['by_arm']['LS']['hypothetical_query_plus_build']['5']['total_tokens'], 23)
        self.assertEqual(result['by_arm']['L0']['hypothetical_query_plus_build']['1']['total_tokens'], 13)
        self.assertIsNone(result['by_arm']['LS']['memory_update_usage'])
        self.assertEqual(result['combined_v2_and_LE_client_usage']['total_tokens'], 260)


if __name__ == '__main__':
    unittest.main()
