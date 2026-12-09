#!/usr/bin/env python3
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import run_evidence_coverage_recovery_epoch2 as epoch

class EpochTests(unittest.TestCase):
    def test_same_call_id_in_new_epoch_is_a_new_physical_call(self):
        row=dict(call_id='same',attempt=1,usage_known=False)
        groups,rows=epoch.physical_union([row],[row],[row],set(),set())
        self.assertEqual(len(rows),3);self.assertEqual(len({r['physical_run_namespace'] for r in rows}),3)
        self.assertTrue(all(not r['usage_known'] for r in rows))
    def test_explicit_imports_count_once_at_origin(self):
        row=dict(call_id='old',attempt=1,usage_known=True)
        groups,rows=epoch.physical_union([row],[row],[row],{'old'},{('old',1)})
        self.assertEqual(len(rows),1);self.assertEqual(rows[0]['physical_run_namespace'],'api_v3')
    def test_new_attempt_after_inherited_incomplete_attempt_counts(self):
        first=dict(call_id='pending',attempt=1,usage_known=False);second=dict(call_id='pending',attempt=2,usage_known=True)
        groups,rows=epoch.physical_union([], [first],[first,second],set(),{('pending',1)})
        self.assertEqual(len(rows),2);self.assertEqual(rows[0]['physical_run_namespace'],'recovery_v1/api')
        self.assertEqual(rows[1]['physical_run_namespace'],'recovery_v2/api')
    def test_duplicate_origin_rejected(self):
        row=dict(call_id='same',attempt=1)
        with self.assertRaises(RuntimeError):epoch.physical_union([row,row],[],[],set(),set())
    def test_http422_and_invalid_format_terminal_preserved(self):
        bad=dict(status='api_error',http_status=422,attempts=1)
        self.assertTrue(epoch.terminal_is_final(bad,[dict(status='http_error')]))
        self.assertTrue(epoch.terminal_is_final(dict(status='ok',text='bad ranking'),[dict(status='response_saved')]))
        self.assertFalse(epoch.terminal_is_final(None,[]))
    def test_finished_retryable_cache_cannot_silently_retry(self):
        with self.assertRaises(RuntimeError):epoch.terminal_is_final(dict(status='api_error'),[dict(status='retryable_error')])
    def test_inherited_payload_mutation_detected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/'source';output=root/'output';recovery=root/'recovery'
            a=source/'api/call_cache/id/request.json';b=output/'call_cache/id/request.json'
            for p in (a,b):p.parent.mkdir(parents=True,exist_ok=True);p.write_text('original')
            recovery.mkdir();(recovery/'cache_import_manifest.json').write_text(json.dumps([dict(call_id='id',file_sha256={'request.json':epoch.previous.sha(a)})]))
            with patch.object(epoch,'SOURCE',source),patch.object(epoch,'OUTPUT',output),patch.object(epoch,'RECOVERY',recovery):
                epoch.verify_imported_files();b.write_text('modified')
                with self.assertRaises(RuntimeError):epoch.verify_imported_files()

if __name__=='__main__':unittest.main(verbosity=2)
