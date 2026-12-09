"""CPU measurement tests: no real labels, upstream models, or LLM calls."""
import unittest

from run_fixed_candidate_pilot import parse_rank, validate_rank, score_after_generation


class RankMeasurementTests(unittest.TestCase):
    def test_prose_mentions_are_not_a_recommendation(self):
        value = parse_rank("I considered [C01] and [C02] while thinking.")
        self.assertEqual(value["aliases"], [])

    def test_unbalanced_brackets_are_not_exact_aliases(self):
        value = parse_rank('["[C01", "C02]"]')
        self.assertEqual(len(value["format_errors"]), 2)

    def test_json_unknown_duplicate_and_missing_are_visible(self):
        value = validate_rank(parse_rank('["C01", "C01", "C99"]'), {"C01", "C02"}, {"C01"})
        self.assertEqual(value["unknown_aliases"], ["C99"])
        self.assertEqual(value["duplicate_aliases"], ["C01"])
        self.assertEqual(value["missing_entry_count"], 7)
        self.assertFalse(value["is_valid_list"])

    def test_numbered_list_does_not_take_prior_prose_mention(self):
        value = parse_rank("I considered [C99].\n1. [C02] Item Two\n2. [C01] Item One")
        self.assertEqual(value["aliases"], ["C02", "C01"])

    def test_unexposed_but_legal_alias_is_invalid(self):
        aliases = {"C%02d" % index for index in range(1, 11)}
        value = validate_rank({"format": "json", "aliases": sorted(aliases), "format_errors": []},
                              aliases, aliases - {"C10"})
        self.assertEqual(value["unexposed_aliases"], ["C10"])
        self.assertFalse(value["is_valid_list"])

    def test_ambiguous_json_blocks_not_selected_using_target(self):
        value = parse_rank('```json\n["C01"]\n```\n```json\n["C02"]\n```')
        self.assertEqual(value["format"], "ambiguous_json_lists")
        self.assertEqual(value["aliases"], [])

    def test_unknown_position_is_not_removed_before_scoring(self):
        result = {"request_id": "synthetic", "arm": "no_text", "valid_protocol_and_list": False,
                  "rank": {"aliases": ["C99", "C01", "C01"], "list_coverage_at_10": 0.1},
                  "usage": {"successful_response_usage_sum": {"prompt_tokens": 12, "completion_tokens": 3}}}
        rows = [{"request_id": "synthetic", "candidates": ["ITEM-A"],
                 "candidate_aliases": {"ITEM-A": "C01"}}]
        summary = score_after_generation([result], rows,
                   {"synthetic": {"full": {"ranking": ["ITEM-A"]}}},
                   {"synthetic": {"target_id": "ITEM-A"}})
        self.assertEqual(result["quality"]["target_rank"], 2)
        self.assertAlmostEqual(result["quality"]["ndcg_at_10"], 0.6309297535714575)
        self.assertEqual(summary["no_text"]["invalid_as_zero_ndcg_at_10"], 0)


if __name__ == "__main__":
    unittest.main()
