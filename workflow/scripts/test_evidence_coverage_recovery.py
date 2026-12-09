#!/usr/bin/env python3
"""Meaningful failure-mode tests; fixtures are never experimental results."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
import evidence_coverage_recovery_runtime as runtime

def call(**changes):
    value=dict(status='ok',finish_reason='stop',text=json.dumps([f'C{i:02d}' for i in range(1,11)]),
        usage_complete=True,reasoning_tokens=0,response_path='response.json',call_id='fixture')
    value.update(changes);return value

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.path=Path(self.temp.name)
        self.stop=threading.Event();self.health=runtime.RecoveryHealth(self.path,self.stop)
    def tearDown(self):self.temp.cleanup()
    def test_three_transport_failures_stop(self):
        bad=call(status='api_error',response_path=None,usage_complete=False,reasoning_tokens=None)
        for _ in range(2):self.health.observe({'stage':'reader'},bad)
        self.assertFalse(self.stop.is_set())
        with self.assertRaises(runtime.v7.ProtocolDeviation):self.health.observe({'stage':'reader'},bad)
        self.assertTrue(self.stop.is_set())
    def test_rolling_parse_failure_stops(self):
        for i in range(19):self.health.observe({'stage':'reader'},call(text='bad' if i==0 else call()['text']))
        with self.assertRaises(runtime.v7.ProtocolDeviation):self.health.observe({'stage':'reader'},call(text='bad'))
    def test_one_invalid_remains_in_window_without_semantic_retry(self):
        for i in range(20):self.health.observe({'stage':'reader'},call(text='bad' if i==0 else call()['text']))
        self.assertFalse(self.stop.is_set());self.assertEqual(self.health.counts['new_calls'],20)
    def test_cache_does_not_fake_fresh_probe_health(self):
        for _ in range(30):self.health.observe({'stage':'reader'},call(),cache_hit=True)
        self.assertEqual(len(self.health.window),0);self.assertEqual(self.health.counts['new_calls'],0)
    def test_missing_usage_and_reasoning_stop(self):
        with self.assertRaises(runtime.v7.ProtocolDeviation):self.health.observe({'stage':'reader'},call(usage_complete=False))
    def test_stage_with_all_fallback_cannot_complete(self):
        folder=self.path/'confirmation';folder.mkdir()
        specs=[dict(request_id='u',method='full_none',replicate_id=0)]
        runtime.v7.write(folder/'confirmation_schedule.json',dict(specs=specs))
        (folder/'predictions.jsonl').write_text(json.dumps(dict(specs[0],valid=False,usage_complete=False,reasoning_tokens=None))+'\n')
        with self.assertRaises(runtime.v7.ProtocolDeviation):runtime.validate_completed_stage(self.path,'confirmation')
    def test_trusted_ca_keeps_verification(self):
        info=runtime.configure_ca();self.assertTrue(info['certificate_verification']);self.assertTrue(info['hostname_verification'])

if __name__=='__main__':unittest.main(verbosity=2)
