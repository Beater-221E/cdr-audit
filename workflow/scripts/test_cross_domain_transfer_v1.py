#!/usr/bin/env python3
"""Contract tests for independent selection, natural retrieval and exact facts."""
import copy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from prepare_cross_domain_transfer_v1 import DOMAINS, choose_cohort, factual_memory, full_scores, ranking, target_metrics


class ToyTool:
    item_ids=['seen','a','b','source']
    index={i:j for j,i in enumerate(item_ids)}
    embeddings=np.array([[1.,0.],[2.,0.],[0.,3.],[0.,1.]])
    def user_state(self,history):
        return sum((self.embeddings[self.index[e['item_id']]]*e['rating']/5
            for e in history if e['item_id'] in self.index),np.zeros(2))/max(1,len(history))


class Contracts(unittest.TestCase):
    def test_selection_cannot_consult_target_labels(self):
        rows=[{'user_id':domain+str(i),'domain':domain,'request_id':domain+str(i),
               'target_id':'good','stratum':'1-4'} for domain in DOMAINS for i in range(8)]
        first,counts=choose_cohort(rows,2,3)
        changed=copy.deepcopy(rows)
        for q in changed:q['target_id']='bad'
        second,_=choose_cohort(changed,2,3)
        self.assertEqual([(q['user_id'],q['phase']) for q in first],[(q['user_id'],q['phase']) for q in second])
        self.assertEqual(len({q['user_id'] for q in first}),10)
        self.assertTrue(all(v=={'eligible':8,'dev':2,'confirm':3,'unused_reserve':3} for v in counts.values()))

    def test_natural_retrieval_excludes_seen_and_ignores_target(self):
        q={'domain':DOMAINS[0],'history':[{'item_id':'seen','rating':5}],
           'source_history':[{'item_id':'source','rating':5}],'target_id':'b'}
        ids,a,b=full_scores(ToyTool(),q,{DOMAINS[0]:['seen','a','b']})
        self.assertEqual(ids,['a','b'])
        self.assertEqual(ranking(ids,dict(zip(ids,a))),['a','b'])
        self.assertEqual(ranking(ids,dict(zip(ids,a+b))),['b','a'])
        q['target_id']='missing'
        ids2,a2,b2=full_scores(ToyTool(),q,{DOMAINS[0]:['seen','a','b']})
        self.assertEqual(ids,ids2);np.testing.assert_equal(a,a2);np.testing.assert_equal(b,b2)

    def test_exact_memory_and_no_target_identifier(self):
        events=[{'user_id':'u','item_id':str(i),'domain':DOMAINS[0],
                 'timestamp':1600000000+i,'rating':5} for i in range(8)]
        items={str(i):{'title':'title '+str(i),'brand':'brand','categories':['cat']} for i in range(8)}
        text,facts=factual_memory(events,DOMAINS[0],items,'Target')
        self.assertIn('Observed reviews: 8.',text)
        self.assertEqual([f['item_id'] for f in facts],['2','3','4','5','6','7'])
        self.assertTrue(all(f['date_utc'].endswith('Z') for f in facts))
        self.assertEqual([f['title'] for f in facts],['title '+str(i) for i in range(2,8)])
        self.assertNotIn('item_id:',text)

    def test_absent_target_is_zero_and_ties_stable(self):
        self.assertEqual(target_metrics(['a','b'],'x'),{'target_rank':None,'recall_at_10':0.,'ndcg_at_10':0.})
        self.assertEqual(ranking(['b','a'],{'b':1,'a':1}),['a','b'])


if __name__=='__main__':unittest.main()
