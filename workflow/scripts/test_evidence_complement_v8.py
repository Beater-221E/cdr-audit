#!/usr/bin/env python3
"""Meaningful offline intervention/serialization/provenance regression tests."""
import copy
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import tempfile
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from personal_rec.cf import RankingTool
from prepare_evidence_complement_v8 import (CELL_GRID,make_case,select_blocks,resolve_cell,
    resume_verified,sha,write_new)

class Tokens:
    def encode(self,text,add_special_tokens=False):return text.split()

class CrossoverTests(unittest.TestCase):
    def setUp(self):
        self.ids=[f'h{i}' for i in range(6)]+[f'c{i}' for i in range(50)]
        self.tool=RankingTool(self.ids,np.random.default_rng(3).normal(size=(56,4)).astype('float32'),'test')
        self.items={i:{'item_id':i,'domain':'d','title':'title '+i,'categories':'category','brand':'brand'} for i in self.ids+['oov']}
        history=[dict(user_id='u',item_id=f'h{i}',timestamp=i+1,rating=4+(i%2),domain='d') for i in range(6)]
        history += [dict(history[2],timestamp=7),dict(user_id='u',item_id='oov',timestamp=8,rating=5,domain='d')]
        self.q={'id':'q','user_id':'u','target_domain':'d','target_id':'c0','target_rating':5,'target_timestamp':10,
                'history':history,'source_history':[],'candidates':[f'c{i}' for i in range(50)],'request':'Recommend items.'}
        self.cal={'d':{'mu':0,'sigma':1}}
    def case(self,q=None):return make_case(q or self.q,self.tool,self.items,Tokens(),self.cal,'development')
    def test_disjoint_groups_keep_repeats(self):
        c=self.case();a,b=set(c['blocks']['A']),set(c['blocks']['B'])
        self.assertFalse(a&b);self.assertEqual(len(a),len(b));self.assertEqual(len(a),3)
        for name,group in [('MA',a),('MB',b)]:
            expected=[i for i,e in enumerate(self.q['history']) if e['item_id'] in group]
            self.assertEqual(c['memories'][name]['history_event_indices'],expected)
            self.assertEqual(len(c['memories'][name]['event_provenance']),len(expected))
        self.assertIn('oov',[e['item_id'] for e in c['natural_oov_history']])
        self.assertEqual(c['denominator'],8)
    def test_no_target_or_candidate_influence_on_blocks_or_facts(self):
        original=self.case();changed=copy.deepcopy(self.q)
        changed['target_id']='c37';changed['candidates'].reverse()
        alternate=self.case(changed)
        self.assertEqual(original['blocks'],alternate['blocks'])
        self.assertEqual(original['memories'],alternate['memories'])
        self.assertNotEqual(original['candidate_ids'],alternate['candidate_ids'])
    def test_crossover_balance_identity_and_fixed_bytes(self):
        c=self.case();cells={x['cell_id']:resolve_cell(c,x) for x in CELL_GRID}
        self.assertEqual(cells['TA_MA']['memory'],cells['TB_MA']['memory'])
        self.assertEqual(cells['TA_MB']['memory'],cells['TB_MB']['memory'])
        for state in ('TA','TB'):
            group=[x for x in CELL_GRID if x['state']==state]
            self.assertEqual({x['coverage'] for x in group},{'none','covered','omitted'})
            for x in group:self.assertEqual(cells[x['cell_id']]['display_scores'],cells[state+'_none']['display_scores'])
        for cell in cells.values():
            self.assertEqual(cell['candidate_ids'],self.q['candidates'])
            self.assertEqual(cell['aliases'],c['aliases'])
            self.assertNotIn('target_id',cell)
    def test_restoration_is_full_and_oov_cannot_be_added_to_cf(self):
        c=self.case()
        for state in ('restored_TA','restored_TB'):
            np.testing.assert_allclose(c['states'][state],c['states']['full'],rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(c['scores'][state]['raw'],c['scores']['full']['raw'],rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(np.array(c['states']['TA'])+c['states']['contribution_B'],c['states']['full'])
        np.testing.assert_allclose(np.array(c['states']['TB'])+c['states']['contribution_A'],c['states']['full'])
        self.assertNotIn('oov',c['blocks']['A']+c['blocks']['B']+c['blocks']['R_warm'])
    def test_future_or_bad_identity_rejected(self):
        changed=copy.deepcopy(self.q);changed['history'][0]['timestamp']=10
        with self.assertRaises(ValueError):self.case(changed)
        changed=copy.deepcopy(self.q);changed['history'][0]['user_id']='another'
        with self.assertRaises(ValueError):self.case(changed)
    def test_minimum_warm_groups(self):
        with self.assertRaises(ValueError):select_blocks(self.q['history'][:1],'u','d',self.tool.index)
        blocks=select_blocks(self.q['history'][:2],'u','d',self.tool.index)
        self.assertEqual([len(blocks[k]) for k in ('A','B','R_warm')],[1,1,0])
    def test_changed_output_and_changed_signature_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);signature={'input_sha256':{'input':'hash'}}
            write_new(p/'manifest.json',{'signature':signature});write_new(p/'validation.json',{'passed':True})
            write_new(p/'DONE.json',{'output_sha256':{n:sha(p/n) for n in ('manifest.json','validation.json')}})
            self.assertEqual(resume_verified(p,signature),{'passed':True})
            with self.assertRaises(ValueError):resume_verified(p,{'different':True})
            (p/'validation.json').write_text(json.dumps({'passed':False}))
            with self.assertRaises(ValueError):resume_verified(p,signature)

if __name__=='__main__':unittest.main()
