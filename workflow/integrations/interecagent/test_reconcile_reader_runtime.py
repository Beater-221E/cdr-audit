import unittest
from reconcile_reader_runtime import reconcile


class RuntimeReconciliationTests(unittest.TestCase):
    def setUp(self):
        self.usage = {'prompt_tokens': 100, 'completion_tokens': 10, 'total_tokens': 110}
        self.client = {'client_call_id': 'a', 'run_id': 'run', 'status': 'ok', 'phase': 'reader', 'usage': dict(self.usage)}
        self.start = {'client_call_id': 'a'}
        self.server = {'client_call_id': 'a', 'client_run_id': 'run', 'status': 'ok', 'usage': dict(self.usage)}

    def check(self, clients=None, servers=None, deliveries=None):
        return reconcile(clients if clients is not None else [self.client], [self.start],
                         servers if servers is not None else [self.server], deliveries or [])

    def test_one_physical_call_matches(self):
        result = self.check()
        self.assertTrue(result['passed'])
        self.assertEqual(result['physical_usage_totals_known_calls_only'], self.usage)

    def test_duplicate_physical_completion_rejected(self):
        self.assertFalse(self.check(servers=[self.server, self.server])['passed'])

    def test_missing_delivery_is_not_zero_usage(self):
        result = self.check(clients=[], deliveries=[{'event': 'response_delivery_failed'}])
        self.assertFalse(result['passed'])
        self.assertEqual(result['physical_usage_totals_known_calls_only'], self.usage)

    def test_usage_mismatch_rejected(self):
        self.client['usage'] = {'prompt_tokens': 99, 'completion_tokens': 10, 'total_tokens': 109}
        self.assertFalse(self.check()['passed'])

    def test_unknown_usage_explicit(self):
        self.server['usage'] = None
        result = self.check()
        self.assertFalse(result['passed'])
        self.assertEqual(result['unknown_usage_call_ids'], ['a'])
        self.assertEqual(result['calls_with_known_physical_usage'], 0)


if __name__ == '__main__':
    unittest.main()
