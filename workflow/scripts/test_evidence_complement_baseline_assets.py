#!/usr/bin/env python3
"""Synthetic fixtures verify logic; these are not recommendation results."""
import copy,unittest
import numpy as np
from prepare_evidence_complement_baseline_assets import visible_vectors,dense_content_scores,memory_assets

class CharacterTokenizer:
    def encode(self,text,add_special_tokens=False):return list(text)

def fixture():
    h=[{'item_id':'a','timestamp':1,'rating':5},{'item_id':'b','timestamp':2,'rating':5},
       {'item_id':'a','timestamp':3,'rating':4},{'item_id':'o','timestamp':4,'rating':5}]
    case={'history':h,'natural_oov_history':[h[-1]],'blocks':{'B':['b']}}
    lines=['aaa','bbb','aaa','ooo']
    occ={'events':[{'history_event_index':i,'item_id':e['item_id'],'line':lines[i],'text_key':str(i),
                   'provenance':{'item_id':e['item_id']}} for i,e in enumerate(h)]}
    ev=np.array([[1.,0.],[.8,.6],[1.,0.],[0.,1.]])
    cv=np.array([[1.,0.],[0.,1.]])
    return case,occ,ev,cv

class BaselineAssetTests(unittest.TestCase):
    def test_exact_clipped_variant_keys(self):
        o={'events':[{'text_key':'full'},{'text_key':'clip'}], 'candidate_ids':['c'],'candidate_text_keys':{'c':'full'}}
        ev,cv=visible_vectors(o,{'full':0,'clip':1},np.eye(2))
        np.testing.assert_array_equal(ev,np.eye(2));np.testing.assert_array_equal(cv,[[1,0]])
        with self.assertRaises(ValueError):visible_vectors(o,{'full':0},np.eye(2))

    def test_strict_budget_skips_complete_repeated_group(self):
        c,o,e,v=fixture();m=memory_assets(c,o,e,v,CharacterTokenizer(),budget=3)
        for result in m.values():
            self.assertLessEqual(result['reference_tokens'],3)
            self.assertTrue(result['complete_selected_groups'])
            self.assertNotIn('a',result['item_ids'])
        self.assertEqual(m['recent']['item_ids'],['o'])

    def test_coverage_priority_over_covered_relevance(self):
        c,o,e,v=fixture();m=memory_assets(c,o,e,v,CharacterTokenizer(),budget=7)
        self.assertEqual(set(m['coverage_relevance']['item_ids']),{'b','o'})
        self.assertEqual(m['oov']['item_ids'],['o'])
        self.assertNotIn('o',m['warm']['item_ids'])

    def test_empty_is_explicit_when_no_group_fits(self):
        c,o,e,v=fixture();m=memory_assets(c,o,e,v,CharacterTokenizer(),budget=2)
        self.assertTrue(all(x['empty'] and x['reference_tokens']==0 for x in m.values()))

    def test_candidate_order_does_not_select_target(self):
        c,o,e,v=fixture();one=memory_assets(c,o,e,v,CharacterTokenizer(),budget=7)
        two=memory_assets(c,o,e,v[::-1],CharacterTokenizer(),budget=7)
        self.assertEqual(one,two)

    def test_centroid_is_rating_weighted_and_partial_is_explicit(self):
        h=[{'item_id':'a','timestamp':1,'rating':5},{'item_id':'b','timestamp':2,'rating':2.5}]
        e=np.eye(2);v=np.eye(2)
        s=dense_content_scores(h,e,v,['x','y'],3)
        self.assertAlmostEqual(s['x']/s['y'],2.)
        partial=dense_content_scores(h,e,v,['x','y'],3,exclude=['a'])
        self.assertEqual(partial,{'x':0.,'y':1.})
        with self.assertRaises(ValueError):dense_content_scores(h,e[:1],v,['x','y'],3)
        with self.assertRaises(ValueError):dense_content_scores(h,e,v,['x','y'],2)

if __name__=='__main__':unittest.main()
