"""Regression tests use observed false rejections and factual counterexamples."""
import copy
import unittest
from datetime import datetime, timezone

from summary_date_validation import validate_summary_dates


def fact(day, identifier):
    return {"fact_id": identifier, "timestamp": datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp()}


class DateValidationTests(unittest.TestCase):
    def setUp(self):
        self.facts = [fact("2017-01-08", "Fjan"), fact("2017-07-17", "Ffirst"), fact("2019-07-28", "Flast")]

    def test_actual_named_day_false_rejection_and_wrong_day(self):
        self.assertEqual(validate_summary_dates("Both ratings were on January 8, 2017.", self.facts)["status"], "verified")
        rejected = validate_summary_dates("Both ratings were on January 23, 2017.", self.facts)
        self.assertEqual(rejected["status"], "contradicted")
        self.assertEqual(rejected["claims"][0]["normalized"], "2017-01-23")

    def test_actual_month_range_false_rejection_and_wrong_endpoint(self):
        result = validate_summary_dates("Ratings from July 2017 to July 2019.", self.facts)
        self.assertEqual(result["status"], "verified")
        self.assertEqual([c["normalized"] for c in result["claims"]], ["2017-07", "2019-07"])
        self.assertEqual(validate_summary_dates("July 2017 to August 2019", self.facts)["status"], "contradicted")

    def test_equivalent_formats_do_not_change_facts_or_text(self):
        original = copy.deepcopy(self.facts)
        for text in ["2017-01-08", "2017-1-8", "8 January 2017", "Jan. 8th, 2017", "8th Jan. 2017", "January 8,2017"]:
            result = validate_summary_dates(text, self.facts)
            self.assertEqual(result["status"], "verified", text)
            self.assertEqual(len(result["claims"]), 1)
            self.assertFalse(result["text_rewritten"])
        self.assertEqual(self.facts, original)

    def test_calendar_invalid_and_ambiguous_numeric_dates_are_distinguished(self):
        result = validate_summary_dates("February 30, 2017", self.facts)
        self.assertEqual(result["status"], "contradicted")
        self.assertEqual(result["claims"][0]["reason"], "invalid_calendar_date")
        self.assertEqual(validate_summary_dates("08/01/2017", self.facts)["status"], "needs_review")

    def test_product_years_and_model_numbers_are_not_date_claims(self):
        text = "The user rated a 2021 Planner, a Canon PGI-2017XL, and an HP 2019 model."
        result = validate_summary_dates(text, self.facts)
        self.assertEqual(result["status"], "no_explicit_date")
        self.assertEqual(result["claims"], [])

    def test_membership_cannot_establish_item_date_association(self):
        result = validate_summary_dates("The July product was rated on January 8, 2017.", self.facts)
        self.assertEqual(result["status"], "verified")
        self.assertIn("not item-date binding", result["limitation"])


if __name__ == "__main__":
    unittest.main()
