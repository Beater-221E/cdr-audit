#!/usr/bin/env python3
"""Synthetic implementation checks only; not recommendation-quality evidence."""
import hashlib
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal_rec.evidence_coverage import (candidate_scores, compare_rankings,
    select_mask_groups, state_intervention, within_tolerance, rank_items,
    score_kendall_tau_b)


class MinimalTool:
    def __init__(self):
        self.index = {item: i for i, item in enumerate(['a', 'b', 'c', 'd'])}
        self.embeddings = np.array([[1, 0], [0, 1], [2, 1], [-1, 2]], dtype=np.float32)


def event(item, rating=5, timestamp=1):
    return dict(user_id='u', domain='domain', item_id=item, rating=rating, timestamp=timestamp)


class CoverageStateTests(unittest.TestCase):
    def setUp(self):
        self.tool = MinimalTool()

    def test_exact_hash_selection_and_event_order_independence(self):
        h = [event(x) for x in ['a', 'b', 'c', 'd', 'a', 'oov']]
        expected = sorted(['a', 'b', 'c', 'd'], key=lambda x: hashlib.sha256(
            ('coverage-v7-mask-20261107|u|domain|' + x).encode()).hexdigest())[:2]
        self.assertEqual(select_mask_groups(self.tool, h, 'u', 'domain'), expected)
        self.assertEqual(select_mask_groups(self.tool, h[::-1], 'u', 'domain'), expected)

    def test_repeat_groups_oov_denominator_and_rating_weights(self):
        h = [event('a', 5), event('b', 4), event('a', 4), event('oov', 5)]
        s = state_intervention(self.tool, h, ['a'])
        self.assertEqual(s['full'].dtype, np.dtype('float64'))
        self.assertEqual(s['masked'].dtype, np.dtype('float64'))
        np.testing.assert_allclose(s['full'], [0.45, 0.2])
        np.testing.assert_allclose(s['masked'], [0, 0.2])
        np.testing.assert_allclose(s['b'], [0.45, 0])
        self.assertEqual(s['b_event_indices'], [0, 2])
        self.assertEqual(s['denominator'], 4)
        self.assertEqual(s['oov_events'], 1)
        # Renormalization by retained-event count would change this result.
        self.assertNotEqual(float(s['masked'][1]), 0.4)

    def test_null_restoration_and_score_identity(self):
        h = [event('a'), event('b', 4), event('c')]
        for mask in ([], ['a'], ['a', 'c']):
            s = state_intervention(self.tool, h, mask)
            self.assertTrue(within_tolerance(s['restored'], s['full']))
            self.assertTrue(within_tolerance(s['full'] - s['masked'], s['b']))
            candidates = ['a', 'b', 'c', 'd']
            full = candidate_scores(self.tool, s['full'], candidates)
            masked = candidate_scores(self.tool, s['masked'], candidates)
            b = candidate_scores(self.tool, s['b'], candidates)
            self.assertTrue(within_tolerance(full - masked, b))
            if not mask:
                np.testing.assert_array_equal(s['full'], s['masked'])
                np.testing.assert_array_equal(full, masked)

    def test_bad_masks_candidates_and_identity_rejected(self):
        for h in ([event('a')], [event('a'), event('oov')]):
            with self.assertRaises(ValueError):
                select_mask_groups(self.tool, h, 'u', 'domain')
        with self.assertRaises(ValueError):
            select_mask_groups(self.tool, [event('a'), event('b')], 'other', 'domain')
        with self.assertRaises(ValueError):
            state_intervention(self.tool, [event('a')], ['b'])
        with self.assertRaises(ValueError):
            candidate_scores(self.tool, np.array([1, 1]), ['a', 'a'])
        with self.assertRaises(ValueError):
            candidate_scores(self.tool, np.array([1, 1]), ['oov'])

    def test_sort_ties_and_tau(self):
        self.assertEqual(rank_items(['d', 'b', 'a'], [0, 1, 1]), ['a', 'b', 'd'])
        self.assertEqual(score_kendall_tau_b([1, 2, 3], [3, 2, 1]), -1)
        self.assertEqual(score_kendall_tau_b([1, 1, 2], [1, 1, 2]), 1)
        self.assertIsNone(score_kendall_tau_b([1, 1], [2, 2]))

    def test_ranking_diagnostics_include_improvement_and_no_change(self):
        c = [str(i) for i in range(50)]
        scores = np.arange(50, dtype=float)
        improved = scores.copy()
        improved[0] = 100
        r = compare_rankings(c, scores, improved, '0')
        self.assertEqual(r['full_target_rank'], 50)
        self.assertEqual(r['masked_target_rank'], 1)
        self.assertEqual(r['recall_change'], 1)
        self.assertEqual(r['ndcg_change'], 1)
        r = compare_rankings(c, scores, scores, '0')
        self.assertTrue(r['ordered_top10_equal'])
        self.assertEqual(r['top10_overlap_count'], 10)
        self.assertEqual(r['ndcg_change'], 0)

    def test_float64_promotion_precedes_accumulation(self):
        self.tool.embeddings = np.array([[1e8, 0], [1, 1], [-1e8, 0], [0, 1]], dtype=np.float32)
        s = state_intervention(self.tool, [event('a'), event('b'), event('c')], ['b'])
        self.assertAlmostEqual(float(s['full'][0]), 1 / 3)
        self.assertTrue(within_tolerance(s['restored'], s['full']))


if __name__ == '__main__':
    unittest.main()
