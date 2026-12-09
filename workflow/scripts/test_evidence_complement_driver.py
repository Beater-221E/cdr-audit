#!/usr/bin/env python3
"""Offline fixtures for the serial v7-to-v8 boundary; no API calls."""
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import run_evidence_complement_formal as f

class DriverTests(unittest.TestCase):
    def fixture(self,directory):
        r=Path(directory);(r/'api').mkdir()
        f.write(r/'report.json',{'valid':True})
        f.write(r/'status.json',{'status':'complete_valid','child_pid':None})
        f.write(r/'validity.json',{'status':'valid_completed','by_method':{'m':{'rows':100,'valid':99}}})
        f.write(r/'done.json',{'status':'valid_completed_recovery','report_sha256':f.sha(r/'report.json')})
        (r/'code.py').write_text('original')
        f.write(r/'gate.json',dict(approved=True,v7_completion=str(r/'done.json'),v7_status=str(r/'status.json'),
            v7_api=str(r/'api'),v7_validity_paths=[str(r/'validity.json')],v7_report_json=str(r/'report.json'),
            development_assets='dev',reserve_assets='reserve',expected_sha256={str(r/'code.py'):f.sha(r/'code.py')}))
        with patch.object(f.signal,'signal'):
            d=f.Driver(SimpleNamespace(gate=str(r/'gate.json'),output=str(r/'out')))
        return d,r
    def test_valid_completion(self):
        with tempfile.TemporaryDirectory() as p:
            d,r=self.fixture(p);d.wait_for_v7()
            self.assertEqual(f.read(r/'out/execution_status.json')['status'],'v7_verified')
    def test_halt_and_report_tampering(self):
        with tempfile.TemporaryDirectory() as p:
            d,r=self.fixture(p);f.write(r/'api/HALTED.json',{'reason':'transport'})
            with self.assertRaisesRegex(RuntimeError,'halted'):d.wait_for_v7()
        with tempfile.TemporaryDirectory() as p:
            d,r=self.fixture(p);f.write(r/'report.json',{'changed':True})
            with self.assertRaisesRegex(ValueError,'report hash'):d.wait_for_v7()
    def test_bad_method_not_hidden_by_aggregate(self):
        with tempfile.TemporaryDirectory() as p:
            d,r=self.fixture(p)
            f.write(r/'validity.json',{'status':'valid_completed','by_method':{'good':{'rows':1000,'valid':1000},'bad':{'rows':10,'valid':9}}})
            with self.assertRaisesRegex(ValueError,'per-method'):d.wait_for_v7()
    def test_waits_until_child_exits(self):
        with tempfile.TemporaryDirectory() as p:
            d,r=self.fixture(p);f.write(r/'status.json',{'status':'running','child_pid':os.getpid()})
            def finish(seconds):
                self.assertLessEqual(seconds,30);f.write(r/'status.json',{'status':'complete_valid','child_pid':None})
            with patch.object(f.time,'sleep',side_effect=finish) as wait:d.wait_for_v7()
            self.assertEqual(wait.call_count,1)
    def test_stale_status_without_done_keeps_waiting(self):
        with tempfile.TemporaryDirectory() as p:
            d,r=self.fixture(p);(r/'done.json').unlink()
            f.write(r/'status.json',{'status':'running','child_pid':None})
            with patch.object(f.time,'sleep',side_effect=RuntimeError('test_wait')):
                with self.assertRaisesRegex(RuntimeError,'test_wait'):d.wait_for_v7()
            self.assertEqual(f.read(r/'out/execution_status.json')['status'],'waiting')
    def test_rechecks_gate_before_launch(self):
        with tempfile.TemporaryDirectory() as p:
            d,r=self.fixture(p);(r/'code.py').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Reviewed input/code'):d.wait_for_v7()
            with patch.object(f.subprocess,'Popen') as launch:
                with self.assertRaisesRegex(ValueError,'Reviewed input/code'):d.command('forbidden',['unused.py'])
                launch.assert_not_called()

if __name__=='__main__':unittest.main()
