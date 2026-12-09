"""Targeted regression checks for observed writer date and capacity failures."""
import copy
import json
import unittest

import reader_memory_v3 as v3


class WriterRepairTests(unittest.TestCase):
    def setUp(self):
        self.facts = [
            {"fact_id": "Fone", "timestamp": 1566878241, "title": "HP ink", "rating": 4.0},
            {"fact_id": "Ftwo", "timestamp": 1581479612, "title": "Calculator", "rating": 4.0},
            {"fact_id": "Fthree", "timestamp": 1483894081, "title": "Battery terminals", "rating": 5.0},
        ]

    def parse(self, text, finish="stop"):
        return v3.strict_summary(json.dumps({"summary_text": text, "source_fact_ids": ["Fone", "Ftwo", "Fthree"]}), self.facts, finish)

    def test_actual_wrong_date_cases_render_correctly_without_mutation(self):
        original = copy.deepcopy(self.facts)
        rendered = v3.rendered_facts(self.facts)
        self.assertEqual([f["date_utc"] for f in rendered], ["2019-08-27", "2020-02-12", "2017-01-08"])
        self.assertEqual(self.facts, original)
        self.assertTrue(all("timestamp" not in f for f in rendered))
        self.assertEqual(v3.SUMMARY_CAP, 1024)
        self.assertIn('{"4.0":2,"5.0":1}', v3.summary_messages(self.facts)[1]["content"])
        self.assertEqual(self.facts, original)

    def test_dates_verified_but_product_years_not_false_rejected(self):
        self.assertTrue(self.parse("This user rated the product on 2019-08-27 and a 2021 Planner.")["valid"])
        for text in ["The rating was on 2019-08-23.", "The rating was on 23/08/2019.", "Both were on January 23, 2017.", "The rating was on 2019-8-27."]:
            self.assertFalse(self.parse(text)["valid"], text)
        self.assertFalse(self.parse("Ratings were positive.", "length")["valid"])


if __name__ == "__main__":
    unittest.main()
