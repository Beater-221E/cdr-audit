#!/usr/bin/env python3
import json
import threading
import unittest
from local_epoch_health import EpochHealth, v7


class EpochHealthTests(unittest.TestCase):
    def setUp(self):
        self.writes = {}
        self.stop = threading.Event()
        self.health = EpochHealth('/tmp/unused-epoch-health', self.stop,
                                  lambda path, value: self.writes.update({path.name: value}))
        self.identity = {'stage': 'reader'}

    def call(self, valid=True, **changes):
        result = dict(status='ok', finish_reason='stop',
                      text=json.dumps([f'C{i:02d}' for i in range(1, 11)]) if valid else '[]',
                      usage_complete=True, reasoning_tokens=0, response_path='response.json')
        result.update(changes)
        return result

    def test_two_invalid_in_twenty_do_not_halt(self):
        for index in range(20):
            self.health.observe(self.identity, self.call(index >= 2))
        self.assertFalse(self.stop.is_set())
        self.assertEqual(self.writes['health.json']['rolling200_valid'], 18)

    def test_ten_invalid_in_two_hundred_pass(self):
        for index in range(200):
            self.health.observe(self.identity, self.call(index >= 10))
        self.assertFalse(self.stop.is_set())
        self.assertEqual(self.writes['health.json']['rolling200_valid'], 190)

    def test_eleven_invalid_in_two_hundred_halt(self):
        with self.assertRaisesRegex(v7.ProtocolDeviation, 'rolling200'):
            for index in range(200):
                self.health.observe(self.identity, self.call(index >= 11))
        self.assertTrue(self.stop.is_set())

    def test_three_consecutive_transport_failures_halt(self):
        with self.assertRaisesRegex(v7.ProtocolDeviation, 'three_consecutive'):
            for _ in range(3):
                self.health.observe(self.identity, self.call(status='api_error', response_path=None))

    def test_missing_usage_halts(self):
        with self.assertRaisesRegex(v7.ProtocolDeviation, 'usage_or_reasoning'):
            self.health.observe(self.identity, self.call(usage_complete=False))

    def test_nonzero_reasoning_halts(self):
        with self.assertRaisesRegex(v7.ProtocolDeviation, 'usage_or_reasoning'):
            self.health.observe(self.identity, self.call(reasoning_tokens=1))

    def test_cached_failures_count_without_retry_or_new_window(self):
        for _ in range(200):
            self.health.observe(self.identity, self.call(False), cache_hit=True)
        self.assertEqual(self.health.counts['cached_calls'], 200)
        self.assertEqual(self.health.counts['cached_valid'], 0)
        self.assertEqual(len(self.health.window), 0)
        self.assertFalse(self.stop.is_set())

    def test_transport_counter_resets_on_success(self):
        self.health.observe(self.identity, self.call(status='api_error', response_path=None))
        self.health.observe(self.identity, self.call())
        self.assertEqual(self.health.consecutive_transport, 0)


if __name__ == '__main__':
    unittest.main()
