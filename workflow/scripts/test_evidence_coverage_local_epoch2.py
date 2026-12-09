#!/usr/bin/env python3
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import run_evidence_coverage_local_epoch2 as epoch


class EpochCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.client = object.__new__(epoch.EpochClient)
        self.client.output = Path(self.temp.name)
        self.client.endpoint = 'http://127.0.0.1:18080/v1/chat/completions'
        self.client.payload = lambda messages, cap: dict(messages=messages, max_tokens=cap)
        self.identity = dict(stage='reader')
        self.messages = [dict(role='user', content='test')]
        self.cid = epoch.local.v7.digest([epoch.local.v7.shared.SCHEMA,
            self.client.endpoint, self.identity, self.client.payload(self.messages, 256)])
        self.previous = epoch.CACHE_ONLY
        epoch.CACHE_ONLY = True
        self.addCleanup(setattr, epoch, 'CACHE_ONLY', self.previous)

    def test_absent_terminal_cannot_reach_parent_or_network(self):
        with patch.object(epoch.ORIGINAL_CLIENT, 'cached_call') as parent:
            with self.assertRaisesRegex(ValueError, 'forbids any new model request'):
                self.client.cached_call(self.identity, self.messages, 256)
            parent.assert_not_called()

    def test_existing_invalid_terminal_is_passed_without_retry(self):
        path = self.client.output / 'call_cache' / self.cid / 'call.json'
        path.parent.mkdir(parents=True)
        path.write_text('{"status":"ok","text":"[]"}')
        invalid = dict(status='ok', text='[]', valid=False)
        with patch.object(epoch.ORIGINAL_CLIENT, 'cached_call', return_value=invalid) as parent:
            result = self.client.cached_call(self.identity, self.messages, 256)
        self.assertIs(result, invalid)
        parent.assert_called_once_with(self.identity, self.messages, 256)
        self.assertEqual(path.read_text(), '{"status":"ok","text":"[]"}')


if __name__ == '__main__':
    unittest.main()
