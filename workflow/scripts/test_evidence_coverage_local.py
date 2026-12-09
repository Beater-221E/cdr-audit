#!/usr/bin/env python3
"""Meaningful boundary checks for the independently frozen local v7 run."""
from __future__ import annotations
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import run_evidence_coverage_local as local

class LocalTests(unittest.TestCase):
    def test_local_endpoint_boundary(self):
        for value in ('http://127.0.0.1:18080/v1','http://127.0.0.1:18080/v1','http://localhost:18080/v1'):
            self.assertEqual(local.local_url(value),value)
        for value in ('https://api.openai.com/v1','https://api.example.com/v1','http://8.8.8.8/v1',
                      'http://token@127.0.0.1/v1','http://127.0.0.1/v1?key=secret','http://0.0.0.0/v1'):
            with self.assertRaises(ValueError):local.local_url(value)

    def test_provider_must_be_prelocked_and_no_key_read(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);args=argparse.Namespace(base_url='http://127.0.0.1:18080/v1',requests_per_minute=600)
            with patch.dict('os.environ',{'TRITONAI_API_KEY':'do-not-use','OPENAI_API_KEY':'do-not-use'}):
                with self.assertRaises(ValueError):local.LocalClient(args,out)
                local.write(out/'provider_identity.json',dict(model=local.MODEL,system_fingerprint='local-hash'))
                client=local.LocalClient(args,out)
                self.assertEqual(client.secret,'local-inference-no-external-credential')
                self.assertEqual(client.expected['model'],local.MODEL)

    def test_invalid_output_stays_invalid_and_halts_stage(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'confirmation';p.mkdir()
            specs=[dict(request_id='u'+str(i),method='full_facts',replicate_id=0) for i in range(20)]
            local.write(p/'confirmation_schedule.json',dict(specs=specs))
            rows=[dict(s,valid=i<18,usage_complete=True,reasoning_tokens=0) for i,s in enumerate(specs)]
            local.v7.write_jsonl(p/'predictions.jsonl',rows)
            with self.assertRaises(local.v7.ProtocolDeviation):local.validate(td,'confirmation','confirmation')
            self.assertTrue((Path(td)/'HALTED.json').exists())
            self.assertEqual(local.read(p/'confirmation_VALIDITY.json')['by_method']['full_facts']['valid'],18)

    def test_all_rows_including_failure_are_retained_at_95pct(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'confirmation';p.mkdir()
            specs=[dict(request_id='u'+str(i),method='full_facts',replicate_id=0) for i in range(20)]
            local.write(p/'confirmation_schedule.json',dict(specs=specs))
            local.v7.write_jsonl(p/'predictions.jsonl',[dict(s,valid=i<19,usage_complete=True,reasoning_tokens=0) for i,s in enumerate(specs)])
            result=local.validate(td,'confirmation','confirmation')
            self.assertEqual(result['status'],'valid_completed');self.assertEqual(result['exported_rows'],20)

    def test_model_and_endpoint_separate_cache_identity(self):
        messages=[dict(role='user',content='x')];identity=dict(stage='reader',request_id='u')
        old=dict(model='api-glm-5.3',messages=messages,temperature=0,max_tokens=256)
        new=dict(old,model=local.MODEL)
        self.assertNotEqual(local.v7.digest([identity,old]),local.v7.digest([identity,new]))

    def test_numeric_alias_adapter_preserves_ranking_and_records_raw_validity(self):
        ids=[f'i{i}' for i in range(1,51)];aliases=[f'C{i:02d}' for i in range(1,51)]
        q=dict(_rid='synthetic',user_id='u',target_domain='d',target_id='i1',request='Recommend.',
            history=[{},{}],b_item_ids=['old'],candidates=ids)
        t=dict(aliases=dict(zip(ids,aliases)),candidate_text=dict(zip(ids,ids)),facts='facts',facts_sha256='facts',
            request_sha256='request',event_provenance=[{}],facts_reference_tokens=12)
        score={s:dict(display_scores={item:float(i) for i,item in enumerate(ids)},ranking=list(reversed(ids))) for s in ('full','masked')}
        case=local.v7.make_case(q,t,score,'full_facts')
        raw=json.dumps([f'C{i}' for i in range(1,11)])
        call=dict(text=raw,status='ok',finish_reason='stop',call_id='synthetic',request_sha256='payload',request={},
            input_tokens=321,output_tokens=47,reasoning_tokens=0,usage_complete=True,unknown_cost_attempts=0,
            api_model_returned=local.MODEL,system_fingerprint='local-hash',hit_output_cap=False)
        row=local.v7.prediction(case,call,0,dict(checkpoint_sha256='cf',protocol_sha256='protocol'),'development')
        self.assertTrue(row['valid']);self.assertEqual(row['ranking'],ids[:10]);self.assertEqual(row['response'],raw)
        self.assertFalse(row['raw_strict_valid']);self.assertTrue(row['alias_normalized']);self.assertTrue(row['canonical_valid'])
        self.assertEqual((row['input_tokens'],row['output_tokens']),(321,47))

    def test_model_manifest_and_ready_must_match_provider(self):
        with tempfile.TemporaryDirectory() as td:
            base=Path(td);identity=dict(model=local.MODEL,system_fingerprint='local-hash')
            manifest=dict(identity,identity_sha256='synthetic-hash',files={'weight':{}},chat_template_sha256='template',
                token_accounting=dict(reasoning_tokens=0))
            local.write(base/'identity.json',identity);local.write(base/'manifest.json',manifest)
            ready=dict(provider_identity=identity,model_manifest_sha256=local.sha(base/'manifest.json'),
                source_sha256=local.sha(local.ROOT/'scripts/serve_local_qwen.py'))
            local.write(base/'ready.json',ready)
            self.assertEqual(local.validate_provider_receipt(base/'identity.json',base/'manifest.json',base/'ready.json'),identity)
            local.write(base/'ready.json',dict(ready,model_manifest_sha256='wrong-manifest'))
            with self.assertRaises(ValueError):local.validate_provider_receipt(base/'identity.json',base/'manifest.json',base/'ready.json')
            local.write(base/'ready.json',dict(ready,provider_identity=dict(identity,system_fingerprint='another-model')))
            with self.assertRaises(ValueError):local.validate_provider_receipt(base/'identity.json',base/'manifest.json',base/'ready.json')
            local.write(base/'ready.json',ready)
            self.assertEqual(local.validate_provider_receipt(base/'identity.json',base/'manifest.json',base/'ready.json',
                local.ROOT/'scripts/serve_local_qwen.py'),identity)
            with self.assertRaises(ValueError):
                local.validate_provider_receipt(base/'identity.json',base/'manifest.json',base/'ready.json',base/'other.py')

    def test_real_http_cache_usage_and_model_guard(self):
        received=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                payload=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                received.append((payload,self.headers.get('Authorization')))
                response=dict(model=local.MODEL,system_fingerprint='frozen-local-hash',
                    choices=[dict(message=dict(content=json.dumps([f'C{i:02d}' for i in range(1,11)])),finish_reason='stop')],
                    usage=dict(prompt_tokens=321,completion_tokens=47,total_tokens=368,
                        completion_tokens_details=dict(reasoning_tokens=0)))
                data=json.dumps(response).encode();self.send_response(200)
                self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)))
                self.end_headers();self.wfile.write(data)
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                out=Path(td);local.write(out/'provider_identity.json',dict(model=local.MODEL,system_fingerprint='frozen-local-hash'))
                args=argparse.Namespace(base_url=f'http://127.0.0.1:{server.server_port}/v1',model=local.MODEL,
                    requests_per_minute=600,timeout=5,http_retries=1,retry_transport_failures=False)
                client=local.LocalClient(args,out);identity=dict(stage='reader',request_id='synthetic-http-test')
                messages=[dict(role='user',content='Synthetic protocol test only.')]
                first=client.cached_call(identity,messages,256);second=client.cached_call(identity,messages,256)
                self.assertEqual(first,second);self.assertEqual(len(received),1)
                self.assertEqual((first['input_tokens'],first['output_tokens']),(321,47))
                self.assertEqual(first['reasoning_tokens'],0);self.assertTrue(first['usage_complete'])
                self.assertEqual(received[0][1],'Bearer local-inference-no-external-credential')
                self.assertEqual(received[0][0]['max_tokens'],256)
                self.assertEqual(local.read(out/'health.json')['counts']['cached_calls'],1)
                client.expected['system_fingerprint']='different-frozen-provider'
                with self.assertRaises(local.v7.ProtocolDeviation):client.cached_call(dict(identity,request_id='new'),messages,256)
                self.assertTrue((out/'HALTED.json').exists())
        finally:server.shutdown();server.server_close();thread.join()

if __name__=='__main__':unittest.main()
