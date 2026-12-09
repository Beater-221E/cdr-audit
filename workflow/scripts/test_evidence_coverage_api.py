#!/usr/bin/env python3
"""Offline transport-level tests; no requests leave this process."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import run_evidence_coverage_api as api
from prepare_evidence_coverage_text import writer_messages

class Response:
    status=200
    headers={}
    def __init__(self,obj):self.obj=obj
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self):return json.dumps(self.obj).encode()

class Transport:
    def __init__(self):self.n=0;self.writer_n=0;self.fingerprint='fixed';self.reasoning=0
    def __call__(self,request,timeout):
        self.n+=1;payload=json.loads(request.data)
        if payload['max_tokens']==128:
            self.writer_n+=1
            # First writer supports technical preflight; second tests the
            # unavailable-summary fallback without another summary generation.
            content='A supported preference.' if self.writer_n==1 else ''
        else:content=json.dumps([f'C{i:02d}' for i in range(1,11)])
        return Response(dict(model='test-provider-model',system_fingerprint=self.fingerprint,
            choices=[dict(message=dict(content=content),finish_reason='stop')],
            usage=dict(prompt_tokens=25,completion_tokens=12,total_tokens=37,
                completion_tokens_details=dict(reasoning_tokens=self.reasoning))))

def fixtures(folder):
    qs=[];texts=[];scores={}
    for user,domain in [('u1','D1'),('u2','D2')]:
        items=[f'{user}_i{i}' for i in range(50)]
        q=dict(id=user,request_id=user,user_id=user,target_domain=domain,target_id=items[0],target_timestamp=10,
            request='Recommend.',history=[dict(item_id='old1',timestamp=1),dict(item_id='old2',timestamp=2)],
            b_item_ids=['old1'],candidates=items)
        facts='A positive historical item.'
        t=dict(request_id=user,user_id=user,domain=domain,request_sha256=api.digest(q),facts=facts,
            facts_sha256=api.digest(facts),facts_reference_tokens=8,candidate_ids=items,
            aliases={i:f'C{k+1:02d}' for k,i in enumerate(items)},candidate_text={i:'Example' for i in items},
            event_provenance=[{}],writer_messages=writer_messages(facts),
            writer_messages_sha256=api.digest(writer_messages(facts)))
        state=dict(display_scores={i:float(k) for k,i in enumerate(items)},ranking=list(reversed(items)))
        scores[user]={s:copy.deepcopy(state) for s in ('full','masked','null','restored')}
        qs.append(q);texts.append(t)
    for name,value in [('requests',qs),('text',texts),('scores',scores)]:api.write(folder/f'{name}.json',value)
    (folder/'checkpoint').write_bytes(b'OFFLINE TEST CHECKPOINT')
    return SimpleNamespace(command='preflight',requests=str(folder/'requests.json'),text=str(folder/'text.json'),
        scores=str(folder/'scores.json'),checkpoint=str(folder/'checkpoint'),output=str(folder/'api'),
        protocol=str(api.ROOT/'configs/evidence_coverage_v7_protocol.json'),phase=None,auxiliary_json=None,
        base_url='$LLM_ENDPOINT',model='api-glm-5.3',timeout=1,concurrency=6,
        requests_per_minute=90,http_retries=3,retry_transport_failures=True)

class OfflineIntegration(unittest.TestCase):
    def test_cache_writer_failure_and_physical_cost(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);args=fixtures(folder);transport=Transport()
            with patch.dict('os.environ',{'TRITONAI_API_KEY':'offline-test-no-network'}), \
                 patch.object(api.shared.urllib.request,'urlopen',transport), \
                 patch.object(api.shared.SharedRateLimiter,'acquire',return_value=0):
                api.run(args)
                self.assertEqual(transport.n,9)
                self.assertTrue(api.read(folder/'api/PREFLIGHT.json')['ready'])
                args.command='pilot';api.run(args)
                rows=[json.loads(x) for x in (folder/'api/development/predictions.jsonl').read_text().splitlines()]
                self.assertEqual(len(rows),12)
                failures=[r for r in rows if r['writer_valid'] is False]
                self.assertEqual(len(failures),2)
                self.assertTrue(all(not r['reader_call_executed'] for r in failures))
                self.assertEqual(transport.n,12) # 2 writers +10 readers; failed writer skips2 readers.
                before=(folder/'api/development/predictions.jsonl').read_bytes();calls=transport.n
                api.run(args)
                self.assertEqual(transport.n,calls)
                self.assertEqual((folder/'api/development/predictions.jsonl').read_bytes(),before)
                physical=[json.loads(x) for x in (folder/'api/calls.jsonl').read_text().splitlines()]
                self.assertEqual(len(physical),12)
                self.assertEqual(sum(r['input_tokens'] for r in physical),12*25)
                self.assertTrue(all(r['usage_known'] for r in physical))

    def test_configuration_deviation_halts(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp);args=fixtures(folder);transport=Transport();transport.reasoning=1
            with patch.dict('os.environ',{'TRITONAI_API_KEY':'offline-test-no-network'}), \
                 patch.object(api.shared.urllib.request,'urlopen',transport), \
                 patch.object(api.shared.SharedRateLimiter,'acquire',return_value=0):
                with self.assertRaises(api.ProtocolDeviation):api.run(args)
                self.assertEqual(transport.n,1)
                self.assertTrue((folder/'api/HALTED.json').exists())
                self.assertTrue((folder/'api/calls.jsonl').exists())
                with self.assertRaises(api.ProtocolDeviation):api.run(args)
                self.assertEqual(transport.n,1)

if __name__=='__main__':unittest.main()
