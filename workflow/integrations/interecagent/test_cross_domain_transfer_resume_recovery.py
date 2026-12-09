"""Recovery boundaries execute without model calls or frozen artifact edits."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cross_domain_transfer_resume_recovery as recovery


def records():
    key = ['r1', 'cf', 'B']
    payload = recovery.original.api_payload('model', [{'role': 'user', 'content': 'frozen'}], 384)
    cid = recovery.call_id('run1', key)
    usage = {'prompt_tokens': 5, 'completion_tokens': 1, 'total_tokens': 6}
    started = {'run_id': 'run1', 'key': key, 'request_id': 'r1', 'client_call_id': cid, 'phase': 'query',
               'base_url': 'http://127.0.0.1:18093/v1', 'payload': payload, 'payload_sha256': recovery.run.digest(payload)}
    adapter = {key: started[key] for key in ('run_id', 'request_id', 'client_call_id', 'phase', 'base_url', 'payload_sha256')}
    adapter.update(schema='server_completion_overlay_v1', status='ok', content='{"ranking": []}', finish_reason='stop', usage=usage,
                   reconstructed_from_server=True, original_http_delivery_received=False, raw_response=None, elapsed_seconds=None)
    sidecar = {key: started[key] for key in ('run_id', 'key', 'request_id', 'client_call_id', 'payload_sha256')}
    sidecar.update(schema='cross_domain_transfer_delivery_recovery_v1', verification_passed=True, original_http_delivery_received=False,
                   server_returned_content=adapter['content'], finish_reason='stop', usage=usage,
                   physical_completion={'returned_content': adapter['content'], 'usage': usage}, client_record_adapter=adapter)
    return sidecar, started, payload


class RecoveryContracts(unittest.TestCase):
    def test_wrong_payload_run_or_call_id_is_rejected(self):
        sidecar, started, payload = records()
        self.assertIsNone(recovery.recovered_adapter(sidecar, started, payload, 'run1')['raw_response'])
        cases = []
        bad_payload = copy.deepcopy(payload); bad_payload['messages'][0]['content'] = 'changed'
        cases.append((sidecar, started, bad_payload, 'run1'))
        cases.append((sidecar, started, payload, 'different-run'))
        bad_call = copy.deepcopy(sidecar); bad_call['client_call_id'] = 'wrong-call'
        cases.append((bad_call, started, payload, 'run1'))
        with patch('urllib.request.urlopen') as http:
            for args in cases:
                with self.subTest(reason=str(args[-1])), self.assertRaises(ValueError):
                    recovery.recovered_adapter(*args)
            http.assert_not_called()

    def test_an_additional_orphan_or_recovered_http_result_is_rejected(self):
        recovery.validate_initial_calls({'received', 'orphan'}, {'received'}, {'received'}, 'orphan')
        for starts, results in (({'received', 'orphan', 'extra'}, {'received'}),
                                ({'received', 'orphan'}, {'received', 'orphan'}),
                                ({'received'}, {'received'})):
            with self.subTest(starts=starts, results=results), self.assertRaises(ValueError):
                recovery.validate_initial_calls(starts, results, {'received'}, 'orphan')

    def test_exact_recovery_never_calls_http_or_creates_an_http_result(self):
        sidecar, started, payload = records()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'preflight_prompts').mkdir()
            key = tuple(started['key'])
            (root / 'preflight_prompts' / recovery.stem_for(key)).write_text(json.dumps(payload))
            ctx = {'expected': {key}, 'run_id': 'run1', 'output': root, 'configuration': {'base_url': started['base_url']},
                   'recovery_key': key, 'recovery_id': started['client_call_id'], 'recovery_returns': 0, 'adapter': sidecar['client_record_adapter'],
                   'attempt': root, 'provenance': {'sidecar_sha256': 'fixture'}, 'new_keys': set(), 'issued_keys': set()}
            with patch.object(recovery.BudgetedRecoveryClient, 'context', ctx), patch('urllib.request.urlopen') as http:
                client = recovery.BudgetedRecoveryClient(started['base_url'], 'model', root, 'run1')
                value = client.call(list(key), payload['messages'], 384, 'query', 'r1')
                self.assertEqual(value, sidecar['client_record_adapter'])
                self.assertIsNone(value['elapsed_seconds'])
                with self.assertRaises(ValueError):
                    client.call(list(key), payload['messages'], 384, 'query', 'r1')
                http.assert_not_called()
            self.assertFalse((root / 'calls').exists())
            self.assertEqual(ctx['issued_keys'], set())

    def test_unknown_or_already_completed_key_cannot_expand_new_call_budget(self):
        sidecar, started, payload = records()
        key, old_key = tuple(started['key']), ('r2', 'cf', 'A')
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'preflight_prompts').mkdir()
            (root / 'preflight_prompts' / recovery.stem_for(old_key)).write_text(json.dumps(payload))
            ctx = {'expected': {key, old_key}, 'run_id': 'run1', 'output': root, 'configuration': {'base_url': started['base_url']},
                   'recovery_key': key, 'new_keys': set(), 'issued_keys': set()}
            with patch.object(recovery.BudgetedRecoveryClient, 'context', ctx), patch('urllib.request.urlopen') as http:
                client = recovery.BudgetedRecoveryClient(started['base_url'], 'model', root, 'run1')
                for attempted in (('not-selected', 'cf', 'A'), old_key):
                    with self.subTest(key=attempted), self.assertRaises(ValueError):
                        client.call(list(attempted), payload['messages'], 384, 'query', attempted[0])
                http.assert_not_called()
            self.assertEqual(ctx['issued_keys'], set())


if __name__ == '__main__':
    unittest.main()
