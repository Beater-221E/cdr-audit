import math
import unittest
from reader_memory_statistics import ndcg_decomposition, ranking_metrics, user_means, paired_user_interval, summarize_paired_queries


class StatisticsContracts(unittest.TestCase):
    def test_invalid_target_mention_is_not_a_hit(self):
        self.assertEqual(ranking_metrics(["target"], "target", False)["recall_at_10"], 0)
        self.assertEqual(ranking_metrics(list(range(11)), 10)["recall_at_10"], 0)
        self.assertAlmostEqual(ranking_metrics(["a", "target"], "target")["ndcg_at_10"], 1 / math.log2(3))

    def test_repair_does_not_imply_exceeding_cf(self):
        result = ndcg_decomposition(.24, .20, .23)
        self.assertAlmostEqual(result["repair_below_cf"], .03)
        self.assertEqual(result["gain_above_cf"], 0)
        result = ndcg_decomposition(.24, .20, .26)
        self.assertAlmostEqual(result["repair_below_cf"], .04)
        self.assertAlmostEqual(result["gain_above_cf"], .02)

    def test_damage_and_loss_of_existing_gain_are_retained(self):
        result = ndcg_decomposition(.24, .26, .20)
        self.assertAlmostEqual(result["lose_above_cf"], .02)
        self.assertAlmostEqual(result["worsen_below_cf"], .04)

    def test_repeated_orders_do_not_inflate_user_count(self):
        means = user_means([{"user_id": "a", "x": 1}, {"user_id": "a", "x": 0},
                            {"user_id": "b", "x": 0}], "x")
        result = paired_user_interval(means, replicates=100)
        self.assertEqual(result["n_users"], 2)
        self.assertEqual(result["mean_difference"], .25)

    def test_all_eight_hit_cells_and_paired_completeness(self):
        queries = []
        for index in range(8):
            bits = format(index, "03b")
            outcomes = {arm: {"ndcg_at_10": float(bit), "recall_at_10": float(bit)}
                        for arm, bit in zip(("C", "L0", "LS"), bits)}
            outcomes["LF"] = dict(outcomes["L0"])
            queries.append({"user_id": str(index), "request_id": str(index), "order": "cf", "outcomes": outcomes})
        result = summarize_paired_queries(queries)
        self.assertEqual(set(result["hit_transition_cells"].values()), {.125})
        self.assertEqual(result["ndcg_decomposition"]["net"], 0)
        with self.assertRaises(ValueError):
            summarize_paired_queries(queries + queries[:1])
        del queries[0]["outcomes"]["LS"]
        with self.assertRaises(ValueError):
            summarize_paired_queries(queries)


if __name__ == "__main__":
    unittest.main()
