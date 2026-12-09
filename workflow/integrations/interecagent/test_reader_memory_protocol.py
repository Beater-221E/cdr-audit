"""CPU-only protocol checks using frozen unlabeled inputs and stub HTTP responses."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
from reader_memory_core import digest, validate_row, candidate_records, strict_ranking, strict_summary, build_tool_payload
from reader_memory_run import Client, ExperimentStop, assigned_rows, load_classes, save_new
FIXTURE=Path(__file__).resolve().parents[2]/'runs/interecagent_reproduction/reader_memory_dev32_v1/fixture'

class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=json.loads((FIXTURE/'requests.json').read_text()); cls.states=json.loads((FIXTURE/'tool_states.json').read_text())
    def test_full_fixture_and_real_tools_all_fifty_both_orders(self):
        for r in self.rows: validate_row(r,self.states[r['request_id']])
        r=self.rows[0]; s=self.states[r['request_id']]; classes=load_classes()
        payloads=[build_tool_payload(r,s,o,classes) for o in ('cf','shuffle')]
        for p in payloads:
            self.assertEqual(len(p['records']),50); self.assertEqual(len(p['trace']),3)
            self.assertEqual(p['records'],candidate_records(r,s,p['candidate_order']))
            self.assertIn('"cf_rank":50',p['output'])
        self.assertEqual({v['id']:v for v in payloads[0]['records']},{v['id']:v for v in payloads[1]['records']})
        self.assertNotEqual(payloads[0]['records'],payloads[1]['records'])
    def test_future_history_and_wrong_state_rejected(self):
        r=copy.deepcopy(self.rows[0]); s=copy.deepcopy(self.states[r['request_id']]); r['history'][0]['timestamp']=r['prediction_timestamp']
        with self.assertRaises(ValueError): validate_row(r,s)
        r=copy.deepcopy(self.rows[0]); s['history_sha256']='wrong'
        with self.assertRaises(ValueError): validate_row(r,s)
    def test_strict_ranking_no_repair_and_summary_history_only(self):
        r=self.rows[0]; allowed=set(r['candidate_aliases'].values()); good=sorted(allowed)[:10]
        self.assertTrue(strict_ranking(json.dumps({'ranking':good}),allowed)['valid'])
        for bad in (good[:-1],good+[sorted(allowed)[10]],good[:-1]+[good[0]],good[:-1]+['C99']):
            result=strict_ranking(json.dumps({'ranking':bad}),allowed); self.assertFalse(result['valid']); self.assertEqual(result['ranking'],bad)
        text=json.dumps({'summary_text':'A factual summary.','source_fact_ids':[r['history_facts'][0]['fact_id']]})
        self.assertTrue(strict_summary(text,r['history_facts'],'stop')['valid']); self.assertFalse(strict_summary(text,r['history_facts'],'length')['valid'])
        self.assertFalse(strict_summary(json.dumps({'summary_text':'Bad','source_fact_ids':['C01']}),r['history_facts'],'stop')['valid'])
    def test_smoke_filter_after_full_assignment(self):
        smoke=set(json.loads((FIXTURE/'selection.json').read_text())['smoke_request_ids'])
        for shard in range(3): self.assertEqual(assigned_rows(self.rows,shard,3,smoke),[r for r in assigned_rows(self.rows,shard,3) if r['request_id'] in smoke])
    def test_resume_unique_call_no_overwrite_and_transport_stop(self):
        class Response:
            def __enter__(self): return self
            def __exit__(self,*args): return False
            def read(self): return json.dumps({'choices':[{'message':{'content':'{}'},'finish_reason':'stop'}],'usage':{'prompt_tokens':5,'completion_tokens':2,'total_tokens':7}}).encode()
        with tempfile.TemporaryDirectory() as d:
            c=Client('http://127.0.0.1:1/v1','unit',Path(d),'unit-run')
            with patch('urllib.request.urlopen',return_value=Response()) as net:
                a=c.call('once',[],10,'query','r'); b=c.call('once',[],10,'query','r'); self.assertEqual(net.call_count,1); self.assertEqual(a['client_call_id'],b['client_call_id'])
            with self.assertRaises(FileExistsError): save_new(Path(d)/'calls'/(a['client_call_id']+'.result.json'),{})
            with patch('urllib.request.urlopen',side_effect=urllib.error.URLError('intentional test')) as net:
                for _ in range(2):
                    with self.assertRaises(ExperimentStop): c.call('failure',[],10,'query','r')
                self.assertEqual(net.call_count,1)
            failure=[json.loads(p.read_text()) for p in (Path(d)/'calls').glob('*.result.json') if json.loads(p.read_text())['status']!='ok'][0]
            self.assertIsNone(failure['usage'])

if __name__=='__main__': unittest.main()
