import unittest
from reader_runtime_epochs import interval_summary, split_epochs


class RuntimeEpochTests(unittest.TestCase):
    def test_pause_excluded_and_overlap_not_double_counted(self):
        rows = [dict(started_unix=0, elapsed_seconds=10), dict(started_unix=5, elapsed_seconds=10), dict(started_unix=3600, elapsed_seconds=5)]
        batches = split_epochs(rows)
        self.assertEqual([len(batch) for batch in batches], [2, 1])
        first = interval_summary([(0, 10), (5, 15)])
        self.assertEqual(first['active_union_seconds'], 15)
        self.assertEqual(first['summed_request_seconds'], 20)
        self.assertEqual(first['maximum_concurrent_requests'], 2)
        self.assertAlmostEqual(first['mean_concurrent_requests_during_active_union'], 20 / 15)
        self.assertEqual(sum(interval_summary([(r['started_unix'], r['started_unix'] + r['elapsed_seconds']) for r in batch])['span_seconds'] for batch in batches), 20)

    def test_touching_endpoints_not_concurrent(self):
        summary = interval_summary([(0, 1), (1, 2)])
        self.assertEqual(summary['maximum_concurrent_requests'], 1)
        self.assertEqual(summary['active_union_seconds'], 2)


if __name__ == '__main__':
    unittest.main()
