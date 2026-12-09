"""Synthetic mathematical checks only; not recommendation experiment results."""
import hashlib,sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evidence_complement_baselines import (EmbeddingTable,MATCHED_KIND,item_text,unit_rows,content_scores,recency_cf_scores,rrf_fusion,rank_scores,select_relevant_items,select_mmr_items,selected_events)
from personal_rec.run import item_text as frozen_renderer

def table(ids,vectors):
 p=dict(input_kind=MATCHED_KIND,fields=['title','categories'],renderer='personal_rec.run.item_text',encoder_id='synthetic-test-only',encoder_revision='test-v1',inputs_sha256=hashlib.sha256(b'synthetic only').hexdigest(),rendered_visible_texts_sha256=hashlib.sha256(b'synthetic visible only').hexdigest(),item_key_visible_texts_compatible=True)
 return EmbeddingTable(ids,np.array(vectors),p)
def event(item,t,r=5.):return dict(item_id=item,timestamp=t,rating=r)
class Baselines(unittest.TestCase):
 def test_exact_fields_and_renderer(self):
  for m in [dict(title='a '*100,categories=[['first','second','last']],description='hidden',brand='hidden'),dict(title=' a\n b ',categories='c'*70),dict(title='',categories=[])]:
   self.assertEqual(item_text(m),frozen_renderer(m));self.assertEqual(item_text(m),item_text(dict(m,description='different',brand='different')))
 def test_provenance_guard(self):
  with self.assertRaises(ValueError):EmbeddingTable(['a'],np.ones((1,2)),{})
  t=table(['a'],[[1,0]]);t.provenance=dict(t.provenance,input_kind='richer_metadata')
  with self.assertRaises(ValueError):content_scores(t,[event('a',1)],['a'],2)
  with self.assertRaises(ValueError):EmbeddingTable(['a'],np.ones((1,2)),dict(t.provenance,input_kind=MATCHED_KIND,item_key_visible_texts_compatible=False))
 def test_safe_unit_norm(self):
  v=unit_rows([[0,0],[1e308,1e308]]);np.testing.assert_array_equal(v[0],[0,0]);self.assertAlmostEqual(np.linalg.norm(v[1]),1.)
  with self.assertRaises(ValueError):unit_rows([[np.nan,1]])
 def test_oov_empty_fusion_neutrality(self):
  t=table(['a','b'],[[1,0],[0,1]])
  self.assertEqual(content_scores(t,[],['a','b'],2),dict(a=0.,b=0.))
  coverage={};self.assertEqual(content_scores(t,[event('unknown',1)],['a','b'],2,allow_missing_history=True,coverage=coverage),dict(a=0.,b=0.));self.assertEqual(coverage['missing_history_events'],1)
  base=dict(a=.2,b=.8,c=.4);zero=dict(a=0.,b=0.,c=0.)
  self.assertEqual(rrf_fusion([base]),rrf_fusion([base,zero]));self.assertEqual(rank_scores(rrf_fusion([zero,zero])),['a','b','c']);self.assertEqual(rrf_fusion([]),{})
 def test_future_oov_never_silently_filtered(self):
  t=table(['a'],[[1,0]])
  for when in [2,3]:
   with self.assertRaises(ValueError):content_scores(t,[event('unknown',when)],['a'],2)
   with self.assertRaises(ValueError):select_mmr_items(t,[event('a',when)],['a'],2,1)
 def test_primary_requires_complete_history_embedding_coverage(self):
  t=table(['a'],[[1,0]]);h=[event('unknown',1)]
  for function in (content_scores,select_relevant_items,select_mmr_items):
   args=(t,h,['a'],2) if function==content_scores else (t,h,['a'],2,1)
   with self.assertRaises(ValueError):function(*args)
   with self.assertRaises(ValueError):function(*args,allow_missing_history=True)
   coverage={};function(*args,allow_missing_history=True,coverage=coverage)
   self.assertEqual(coverage['missing_history_item_ids'],['unknown']);self.assertEqual(coverage['covered_history_events'],0)
 def test_recency_expected_ranking(self):
  tool=SimpleNamespace(index={'a':0,'b':1},embeddings=np.eye(2));day=86400;h=[event('a',0),event('a',day),event('b',365*day-1)]
  s=recency_cf_scores(tool,h,['a','b'],365*day,half_life_days=180)
  self.assertGreater(s['b'],s['a']);self.assertAlmostEqual(s['a'],(2.**(-365/180)+2.**(-364/180))/3)
  self.assertEqual(recency_cf_scores(tool,[event('oov',1)],['a','b'],2),dict(a=0.,b=0.))
 def test_candidate_permutation_ties_missing(self):
  t=table(['a','b','c'],[[1,0],[1,0],[0,1]]);h=[event('a',1)];s=content_scores(t,h,['a','b','c'],2)
  self.assertEqual(s,content_scores(t,h,['c','b','a'],2));self.assertEqual(rank_scores(s),['a','b','c'])
  with self.assertRaises(ValueError):content_scores(t,h,['unknown'],2)
 def test_mmr_diversity_and_group_occurrences(self):
  t=table(['a','b','c'],[[1,0],[1,0],[.6,.8]]);h=[event('c',1),event('b',2),event('a',3),event('a',4)]
  self.assertEqual(select_relevant_items(t,h,['a','c'],5,2),['a','b']);chosen=select_mmr_items(t,h,['a','c'],5,2)
  self.assertEqual(chosen,['a','c']);self.assertEqual(len(selected_events(h,chosen)),3)
  self.assertEqual(chosen,select_mmr_items(t,h,['c','a'],5,2));self.assertEqual(select_mmr_items(t,h,[],5,2),[])
 def test_rrf_true_score_ties(self):
  s=rrf_fusion([dict(a=1.,b=1.,c=0.)]);self.assertEqual(s['a'],s['b']);self.assertAlmostEqual(s['a'],1/61.5)
  with self.assertRaises(ValueError):rrf_fusion([dict(a=1),dict(b=1)])
if __name__=='__main__':unittest.main(verbosity=2)
