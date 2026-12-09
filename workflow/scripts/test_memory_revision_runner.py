#!/usr/bin/env python3
"""No-model integration tests for request accounting and interruption safety."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_memory_revision as runner


class Response:
    status = 200
    def __init__(self, body): self.body = body
    def __enter__(self): return self
    def __exit__(self, *args): pass
    def read(self): return json.dumps(self.body).encode()


class AccountingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = self.root / 'run'
        self.run.mkdir()
        (self.run / 'FREEZE.json').write_text('{}')
        self.log = self.root / 'server.jsonl'
        self.log.write_text('')
        self.server = {'url':'http://127.0.0.1:18090','log':'server.jsonl','gpu':1}
        self.patchers = [patch.object(runner,'REPO',self.root),patch.object(runner,'RUN',self.run),
                         patch.object(runner,'SERVERS',[self.server]),
                         patch.object(runner,'health',return_value=({}, {'model':runner.base.MODEL}))]
        for p in self.patchers: p.start()
        self.aliases = ['X'+str(n).zfill(3) for n in range(1,51)]
        payload = {'model':runner.base.MODEL, 'messages':[], 'temperature':0,'max_tokens':256}
        self.request = {'request_id':'test-one','condition':'LF_hard5','user_id':'user',
                        'payload':payload,'prompt_hash':runner.base.digest(payload),
                        'candidate_aliases':self.aliases,'fallback_ranking':self.aliases[10:20]}
        self.calls = 0
        self.output = json.dumps({'ranking':self.aliases[:10]})
        self.corrupt_receipt = False

    def tearDown(self):
        for p in reversed(self.patchers): p.stop()
        self.temp.cleanup()

    def open(self, request, timeout):
        self.calls += 1
        usage = {'prompt_tokens':100,'completion_tokens':30,'total_tokens':130}
        row = {'record_type':'physical_completion','request_id':'response-one',
               'client_call_id':'test-one','client_run_id':'memory_revision_v1',
               'requested':json.loads(request.data),'returned_content':self.output,
               'usage':usage,'finish_reason':'stop','status':'ok'}
        if self.corrupt_receipt: row['returned_content']='different output'
        with self.log.open('a') as stream: stream.write(json.dumps(row)+'\n')
        return Response({'id':'response-one','model':runner.base.MODEL,'usage':usage,
                         'choices':[{'message':{'content':self.output},'finish_reason':'stop'}]})

    def execute(self):
        with patch.object(runner.base.LocalClient,'opener',return_value=self):
            return runner.infer(self.request,self.server)

    def test_completed_request_is_reused_without_second_call(self):
        first=self.execute(); second=self.execute()
        self.assertEqual(first,second)
        self.assertEqual(self.calls,1)
        self.assertTrue(first['valid'])

    def test_unknown_prior_attempt_is_not_repeated(self):
        path=self.run/'reader/started/test-one.json'
        path.parent.mkdir(parents=True);path.write_text('{}')
        with self.assertRaisesRegex(RuntimeError,'Prior execution uncertain'):self.execute()
        self.assertEqual(self.calls,0)

    def test_bad_output_uses_actual_pool_cf(self):
        self.output='not a ranking'
        record=self.execute()
        self.assertFalse(record['valid'])
        self.assertEqual(record['ranking'],self.aliases[10:20])
        self.assertEqual(self.calls,1)

    def test_mismatched_physical_receipt_blocks_and_does_not_retry(self):
        self.corrupt_receipt=True
        with self.assertRaises(AssertionError):self.execute()
        self.assertFalse((self.run/'reader/done/test-one.json').exists())
        with self.assertRaisesRegex(RuntimeError,'Prior execution uncertain'):self.execute()
        self.assertEqual(self.calls,1)

    def test_changed_freeze_cannot_reuse_result(self):
        self.execute()
        (self.run/'FREEZE.json').write_text('{"changed":true}')
        with self.assertRaisesRegex(RuntimeError,'different or missing'):self.execute()
        self.assertEqual(self.calls,1)


if __name__=='__main__':unittest.main()
