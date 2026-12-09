#!/usr/bin/env python3
"""Independent stdlib-only recomputation of frozen v10 pilot outputs."""
import collections
import hashlib
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DISCOUNT_SUM_10 = math.fsum(1.0 / math.log2(rank + 1) for rank in range(1, 11))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exposure(ranking):
    return {item: 1.0 / math.log2(index + 2) for index, item in enumerate(ranking[:10])}


def quality(ranking, target):
    if target not in ranking[:10]:
        return 0.0, 0.0
    return 1.0 / math.log2(ranking.index(target) + 2), 1.0


def main():
    paths = {
        "requests": ROOT / "runs/feature_salience_v10/prepared/requests.json",
        "labels": ROOT / "runs/feature_salience_v10/prepared/labels.json",
        "predictions": ROOT / "runs/feature_salience_v10/pilot_v1/predictions.jsonl",
    }
    cases = json.loads(paths["requests"].read_text())
    labels = json.loads(paths["labels"].read_text())
    predictions = [json.loads(line) for line in paths["predictions"].read_text().splitlines() if line.strip()]
    methods = sorted({row["method"] for row in predictions})
    by_key = {(row["request_id"], row["method"]): row for row in predictions}
    assert len(by_key) == len(predictions) == 160
    assert len(cases) == 16 and len(methods) == 10
    case_index = {case["request_id"]: case for case in cases}
    for row in predictions:
        case = case_index[row["request_id"]]
        ranking = row["ranking"]
        assert len(ranking) == len(set(ranking)) == 10
        assert set(ranking) <= set(case["candidates"])
        if row["fallback_used"]:
            assert ranking == case["direct_ranking"][:10]

    comparisons = {}
    for name, method_a, method_b in [
            ("ln2", "steer_A_ln2", "steer_B_ln2"),
            ("ln10", "steer_A_ln10", "steer_B_ln10"),
            ("repeat", "repeat_A", "repeat_B")]:
        records = []
        for case in cases:
            request_id = case["request_id"]
            a, b = set(case["features"]["A"]["candidate_match_ids"]), set(case["features"]["B"]["candidate_match_ids"])
            ranking_a = by_key[request_id, method_a]["ranking"]
            ranking_b = by_key[request_id, method_b]["ranking"]
            sham = by_key[request_id, "sham"]["ranking"]
            direct = case["direct_ranking"][:10]
            ea, eb = exposure(ranking_a), exposure(ranking_b)
            # Independently implement the requested paired difference, including
            # overlap in both denominators; no target labels enter this formula.
            terms = [(float(item in a)/len(a) - float(item in b)/len(b)) *
                     (ea.get(item, 0.0) - eb.get(item, 0.0)) for item in case["candidates"]]
            d = math.fsum(terms)
            # An independently rearranged four-mean identity catches index/sign bugs.
            alternative = (math.fsum(ea.get(item, 0.0) for item in a)/len(a)
                           - math.fsum(ea.get(item, 0.0) for item in b)/len(b)
                           - math.fsum(eb.get(item, 0.0) for item in a)/len(a)
                           + math.fsum(eb.get(item, 0.0) for item in b)/len(b))
            assert abs(d-alternative) < 1e-14
            records.append({"request_id": request_id, "D": d,
                            "A_equals_B": ranking_a == ranking_b,
                            "A_equals_sham": ranking_a == sham,
                            "B_equals_sham": ranking_b == sham,
                            "either_differs_from_sham": ranking_a != sham or ranking_b != sham,
                            "A_equals_direct_CF": ranking_a == direct,
                            "B_equals_direct_CF": ranking_b == direct,
                            "n_A": len(a), "n_B": len(b), "n_overlap": len(a&b)})
        ds = [r["D"] for r in records]
        comparisons[name] = {
            "mean_D": statistics.mean(ds), "sum_D": math.fsum(ds),
            "mean_D_normalized_to_top10_mass": statistics.mean(ds)/DISCOUNT_SUM_10,
            "n": len(ds), "positive_D": sum(d > 1e-15 for d in ds),
            "negative_D": sum(d < -1e-15 for d in ds),
            "zero_D": sum(abs(d) <= 1e-15 for d in ds),
            "A_B_identical_rankings": sum(r["A_equals_B"] for r in records),
            "either_moves_from_sham": sum(r["either_differs_from_sham"] for r in records),
            "zero_D_despite_movement_from_sham": sum(abs(r["D"]) <= 1e-15 and r["either_differs_from_sham"] for r in records),
            "both_arms_match_direct_CF": sum(r["A_equals_direct_CF"] and r["B_equals_direct_CF"] for r in records),
            "records": records,
        }

    method_results = {}
    for method in methods + ["direct_CF"]:
        scores, inputs, outputs = [], [], []
        valid = fallback = same_sham = same_cf = 0
        for case in cases:
            request_id = case["request_id"]
            if method == "direct_CF":
                ranking = case["direct_ranking"][:10]
                inputs.append(0); outputs.append(0)
            else:
                row = by_key[request_id, method]
                ranking = row["ranking"]
                inputs.append(row["input_tokens"]); outputs.append(row["output_tokens"])
                valid += bool(row["valid_output"])
                fallback += bool(row["fallback_used"])
            scores.append(quality(ranking, labels[request_id]["target_id"]))
            same_sham += ranking == by_key[request_id, "sham"]["ranking"]
            same_cf += ranking == case["direct_ranking"][:10]
        method_results[method] = {
            "n": len(cases), "ndcg_at_10": statistics.mean(x[0] for x in scores),
            "recall_at_10": statistics.mean(x[1] for x in scores),
            "valid_output_count": valid if method != "direct_CF" else None,
            "fallback_count": fallback, "exact_match_sham_count": same_sham,
            "exact_match_direct_CF_count": same_cf,
            "mean_input_tokens": statistics.mean(inputs), "mean_output_tokens": statistics.mean(outputs),
            "total_input_tokens": sum(inputs), "total_output_tokens": sum(outputs),
        }
    exact_counts = {}
    for a, b in [("native_plain", "sham"), ("sham", "sham_repeat")]:
        exact_counts[a+"_equals_"+b] = sum(by_key[c["request_id"], a]["ranking"] == by_key[c["request_id"], b]["ranking"] for c in cases)
    report = {"schema": "v10_independent_stdlib_validation_v1",
              "status": "complete", "implementation": "standard_library_only_no_analyzer_helpers_or_results_read",
              "source_sha256": {name: sha(path) for name, path in paths.items()},
              "validator_sha256": sha(Path(__file__)), "labels_used_only_for_quality": True,
              "exposure_definition": "Primary mean_D uses the prespecified unnormalized 1/log2(rank+1) for ranks1..10. mean_D_normalized_to_top10_mass is a diagnostic of the initial analyzer's extra normalization, not the primary estimand.",
              "discount_sum_top10": DISCOUNT_SUM_10,
              "prepared_and_primary_outputs_modified": False,
              "paired_D": comparisons, "method_results": method_results,
              "exact_match_checks": exact_counts,
              "total_physical_predictions": len(predictions),
              "total_input_tokens": sum(row["input_tokens"] for row in predictions),
              "total_output_tokens": sum(row["output_tokens"] for row in predictions)}
    output = ROOT / "reports/feature_salience_v10/independent_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2)+"\n")
    brief = {"paired_D": {name: {k: v for k, v in value.items() if k != "records"} for name, value in comparisons.items()},
             "method_results": method_results, "exact_match_checks": exact_counts,
             "output": str(output)}
    print(json.dumps(brief, indent=2))


if __name__ == "__main__":
    main()
