"""CPU regression tests for exposure boundaries; no model or API request."""
import unittest

from run_fixed_candidate_pilot import audit_map_sequence, parse_rank, validate_rank, score_after_generation


class FixedCandidateProtocolTests(unittest.TestCase):
    def setUp(self):
        self.items = ["item%02d" % index for index in range(1, 51)]
        self.aliases = {item: "C%02d" % index for index, item in enumerate(self.items, 1)}

    def map_call(self, items):
        return {"item_ids": items, "aliases": [self.aliases[item] for item in items]}

    def test_cf_prefix_is_valid_exposure(self):
        audit = audit_map_sequence([self.map_call(self.items[:10])], self.items, self.aliases)
        self.assertFalse(audit["map_sequence_violation"])
        self.assertEqual(audit["exposure_outside_cf_top10"], [])

    def test_native_clear_then_map_cannot_satisfy_cf_ceiling_protocol(self):
        ranking = self.items[10:] + self.items[:10]
        calls = [self.map_call(ranking[:10]), self.map_call(self.items[:10])]
        audit = audit_map_sequence(calls, ranking, self.aliases)
        self.assertTrue(audit["map_sequence_violation"])
        self.assertEqual(audit["map_sequence_violations"][0]["map_call_index"], 1)
        self.assertEqual(len(audit["exposure_outside_cf_top10"]), 10)
        self.assertEqual(calls[1]["item_ids"], self.items[:10])

    def test_five_mapped_items_do_not_make_a_valid_ten_item_list(self):
        aliases = [self.aliases[item] for item in self.items[:5]]
        import json
        parsed = validate_rank(parse_rank(json.dumps(aliases)), set(self.aliases.values()), set(aliases))
        self.assertFalse(parsed["is_valid_list"])
        self.assertEqual(parsed["missing_entry_count"], 5)
        self.assertEqual(parsed["list_coverage_at_10"], 0.5)

    def test_more_than_ten_mapped_items_and_unexposed_output_fail(self):
        audit = audit_map_sequence([self.map_call(self.items[:11])], self.items, self.aliases)
        self.assertTrue(audit["map_sequence_violation"])
        import json
        output = [self.aliases[self.items[10]]] + [self.aliases[item] for item in self.items[:9]]
        parsed = validate_rank(parse_rank(json.dumps(output)), set(self.aliases.values()),
                               {self.aliases[item] for item in self.items[:10]})
        self.assertFalse(parsed["is_valid_list"])
        self.assertEqual(parsed["unexposed_aliases"], ["C11"])

    def test_raw_target_guess_is_not_strict_protocol_quality(self):
        import json
        output = [self.aliases[self.items[10]]] + [self.aliases[item] for item in self.items[:9]]
        parsed = validate_rank(parse_rank(json.dumps(output)), set(self.aliases.values()),
                               {self.aliases[item] for item in self.items[:10]})
        rows = [{"request_id": "r", "candidates": self.items, "candidate_aliases": self.aliases}]
        states = {"r": {"full": {"ranking": self.items}}}
        labels = {"r": {"target_id": self.items[10]}}
        results = [{"request_id": "r", "arm": "no_text", "rank": parsed,
                    "valid_protocol_and_list": False,
                    "usage": {"successful_response_usage_sum": {"prompt_tokens": 5, "completion_tokens": 10}}}]
        report = score_after_generation(results, rows, states, labels)["no_text"]
        self.assertEqual(report["recall_at_10"], 1.0)
        self.assertEqual(report["ndcg_at_10"], 1.0)
        self.assertEqual(report["invalid_as_zero_recall_at_10"], 0.0)
        self.assertEqual(report["invalid_as_zero_ndcg_at_10"], 0.0)
        self.assertEqual(report["cf_recall_at_10"], 0.0)


if __name__ == "__main__":
    unittest.main()
