"""Integrity tests for the new experiment, without data or model requests."""
import unittest
from collections import Counter

import numpy as np

from history_budget_feasibility_v1 import (
    CUTOFF, DOMAINS, RankingTool, budget_scores, ordered_indices,
    select_request, visible_history,
)
from prepare_cross_domain_transfer_v1 import factual_memory


def event(item, stamp, user='u'):
    return dict(user_id=user, item_id=item, timestamp=stamp, rating=5.0)


class BudgetIntegrityTest(unittest.TestCase):
    def setUp(self):
        self.domain, self.source = DOMAINS
        self.tool = RankingTool(['a','b','c','s'], [[1,0],[0,1],[.5,.5],[1,0]], 'test')
        self.catalog = {self.domain:['a','b','c'], self.source:['s']}
        self.popularity = Counter({'a':1,'b':10,'c':2,'s':1})
        self.request = dict(domain=self.domain, history=[event('c',1),event('b',2)],
                            source_history=[event('s',0)])

    def test_zero_budget_really_empty(self):
        self.assertEqual(visible_history(self.request['history'],0),[])
        self.assertEqual(len(visible_history(self.request['history'],1)),1)

    def test_zero_history_uses_training_popularity(self):
        ids,a,b,fallback = budget_scores(self.tool,self.request,0,self.catalog,self.popularity)
        self.assertTrue(fallback)
        self.assertEqual(ids[int(ordered_indices(ids,a)[0])],'b')
        np.testing.assert_array_equal(a,b[0.0])

    def test_zero_target_can_use_source_behavior(self):
        ids,a,b,_ = budget_scores(self.tool,self.request,0,self.catalog,self.popularity)
        self.assertEqual(ids[int(ordered_indices(ids,b[1.0])[0])],'a')

    def test_hidden_history_changes_neither_scores_nor_seen_filter(self):
        modified = dict(self.request,history=[event('a',-20),event('a',-10),event('b',2)])
        ids,a,b,_ = budget_scores(self.tool,self.request,1,self.catalog,self.popularity)
        ids2,a2,b2,_ = budget_scores(self.tool,modified,1,self.catalog,self.popularity)
        self.assertEqual(ids,ids2)
        self.assertIn('a',ids)
        self.assertNotIn('b',ids)
        np.testing.assert_array_equal(a,a2)
        for alpha in b:
            np.testing.assert_array_equal(b[alpha],b2[alpha])

    def test_nonzero_budget_with_oov_history_has_declared_fallback(self):
        request = dict(self.request,history=[event('unknown',2)],source_history=[event('unknown-source',0)])
        ids,a,b,fallback = budget_scores(self.tool,request,1,self.catalog,self.popularity)
        self.assertTrue(fallback)
        for value in b.values():
            np.testing.assert_array_equal(a,value)

    def test_factual_statistics_use_only_visible_records(self):
        items={i:dict(title=i,categories='category',brand='brand') for i in ('b','c')}
        text,facts=factual_memory(visible_history(self.request['history'],1),self.domain,items,'Target')
        self.assertIn('Observed reviews: 1.',text)
        self.assertEqual([f['item_id'] for f in facts],['b'])

    def test_fixed_target_and_strict_prefix_selection(self):
        # The timestamp-tied pair is never a held-out singleton target.
        target_events=[event('a',CUTOFF-4),event('b',CUTOFF-3),
                       event('c',CUTOFF-2),event('d',CUTOFF-1),
                       event('e',CUTOFF),event('f',CUTOFF),event('g',CUTOFF+1)]
        source_events=[event('s'+str(i),CUTOFF-10+i) for i in range(8)]
        source_events += [event('future',CUTOFF+1)]
        histories={('u',self.domain):target_events,('u',self.source):source_events}
        catalog={self.domain:set('abcdefg'),self.source:{'s0'}}
        q=select_request('u',self.domain,histories,catalog)
        self.assertEqual(q['target_id'],'g')
        self.assertEqual(len(q['history']),4)
        self.assertEqual(len(q['source_history']),6)
        self.assertTrue(all(e['timestamp']<q['prediction_timestamp']
                            for e in q['history']+q['source_history']))
        self.assertEqual(q['available_target_history_count'],6)


if __name__=='__main__':
    unittest.main()
