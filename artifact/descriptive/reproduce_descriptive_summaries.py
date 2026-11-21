#!/usr/bin/env python3
"""Verify published descriptive aggregates using only pseudonymous CSV files.

Usage: python reproduce_descriptive_summaries.py [--data-dir DIRECTORY]
Requires only Python's standard library. No private inputs, model calls,
tokenizers, embeddings, new tests, or new confidence intervals are used.
Writes only public_descriptive_validation.json, leaving references unchanged.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import statistics


def csv_rows(folder, name):
    with (folder / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def linear_quantile(values, probability):
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def describe(values):
    assert values
    return {
        "n": len(values), "min": min(values), "median": statistics.median(values),
        "q1": linear_quantile(values, .25), "q3": linear_quantile(values, .75),
        "max": max(values), "mean": statistics.mean(values),
        "population_sd": statistics.pstdev(values),
    }


def compare(actual, expected, path="", result=None):
    if result is None:
        result = {"numeric_values_compared": 0, "max_absolute_difference": 0.0, "differences": []}
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            result["differences"].append({"path": path, "reason": "dictionary keys differ"})
            return result
        for key in expected:
            compare(actual[key], expected[key], path + "/" + key, result)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            result["differences"].append({"path": path, "reason": "list lengths differ"})
            return result
        for index, (a, e) in enumerate(zip(actual, expected)):
            compare(a, e, path + "/" + str(index), result)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        delta = abs(actual - expected)
        result["numeric_values_compared"] += 1
        result["max_absolute_difference"] = max(result["max_absolute_difference"], delta)
        if not math.isfinite(delta) or delta > 1e-12:
            result["differences"].append({"path": path, "actual": actual, "expected": expected})
    elif actual != expected:
        result["differences"].append({"path": path, "actual": actual, "expected": expected})
    return result


def reconstruct_lengths(folder):
    groups = defaultdict(list)
    rows = csv_rows(folder, "text_lengths_per_user.csv")
    cells = set()
    for row in rows:
        assert re.fullmatch(r"u\d{6}", row["user_id"])
        key = (row["user_id"], row["arm"])
        assert key not in cells
        cells.add(key)
        groups[row["arm"]].append(row)
    assert len(rows) == 1176 and set(groups) == {"F", "N", "M1", "M3", "M4", "D1"}
    return {arm: {metric: describe([int(r[metric]) for r in group])
                  for metric in ("whitespace_words", "unicode_characters")}
            for arm, group in groups.items()}


def reconstruct_lexical(folder):
    rows = csv_rows(folder, "own_donor_lexical_pairs.csv")
    components = set()
    users = set()
    for row in rows:
        assert re.fullmatch(r"g\d{6}", row["donor_component_id"])
        assert row["donor_component_id"] not in components
        components.add(row["donor_component_id"])
        assert row["user_a"] != row["user_b"]
        for key in ("user_a", "user_b"):
            assert re.fullmatch(r"u\d{6}", row[key]) and row[key] not in users
            users.add(row[key])
    assert len(rows) == 98 and len(users) == 196
    return {
        "unique_reciprocal_pairs": len(rows),
        "lexical_cosine": describe([float(r["M1_lexical_count_cosine"]) for r in rows]),
        "exact_equal_pairs": sum(int(r["M1_exact_string_equal"]) for r in rows),
        "interpretation": "Lexical count-vector overlap; not a semantic, preference, factuality, or meaning-preservation measure.",
    }


def reconstruct_lists(folder):
    groups = defaultdict(list)
    models = defaultdict(list)
    rows = csv_rows(folder, "cf_list_per_user.csv")
    cells = set()
    for row in rows:
        assert re.fullmatch(r"u\d{6}", row["user_id"])
        key = (row["model"], row["user_id"], row["arm"])
        assert key not in cells
        cells.add(key)
        for field in ("valid", "shared_nonrepeat_valid", "shared_and_arm_valid"):
            row[field] = int(row[field])
            assert row[field] in (0, 1)
        assert row["shared_and_arm_valid"] == int(row["valid"] and row["shared_nonrepeat_valid"])
        if row["valid"]:
            count = int(row["cf_intersection_count"])
            assert 0 <= count <= 10
            row["cf_intersection_fraction"] = float(row["cf_intersection_fraction"])
            row["cf_jaccard"] = float(row["cf_jaccard"])
            assert math.isclose(row["cf_intersection_fraction"], count / 10, abs_tol=1e-14)
            assert math.isclose(row["cf_jaccard"], count / (20 - count), abs_tol=1e-14)
        else:
            assert all(row[k] == "" for k in ("cf_intersection_count", "cf_intersection_fraction", "cf_jaccard"))
        groups[row["model"], row["arm"]].append(row)
        models[row["model"]].append(row)
    assert len(rows) == 2744 and set(models) == {"Qwen", "Mistral"}
    arms = ["F", "N", "M1", "M3", "M4", "D1", "M1r"]
    result, invalid = {}, []
    for model in ("Qwen", "Mistral"):
        common = {r["user_id"] for r in models[model] if r["shared_nonrepeat_valid"]}
        result[model] = {"common_valid_nonrepeat_users": len(common), "arms": {}}
        for arm in arms:
            group = groups[model, arm]
            assert len(group) == 196
            result[model]["arms"][arm] = {}
            for policy, flag in (("arm_valid", "valid"), ("common_valid", "shared_and_arm_valid")):
                selected = [r for r in group if r[flag]]
                result[model]["arms"][arm][policy] = {
                    "n": len(selected),
                    "cf_intersection_fraction": describe([r["cf_intersection_fraction"] for r in selected]),
                    "cf_jaccard": describe([r["cf_jaccard"] for r in selected]),
                }
            invalid.append({"model": model, "arm": arm, "n": len(group),
                            "valid": sum(r["valid"] for r in group),
                            "invalid": sum(not r["valid"] for r in group),
                            "common_valid": sum(r["shared_and_arm_valid"] for r in group)})
    # Independently reconstruct the shared mask from all six validity flags.
    for model, model_rows in models.items():
        by_user = defaultdict(dict)
        for row in model_rows:
            by_user[row["user_id"]][row["arm"]] = row
        for user_rows in by_user.values():
            expected = int(all(user_rows[a]["valid"] for a in arms[:-1]))
            assert all(r["shared_nonrepeat_valid"] == expected for r in user_rows.values())
    return result, invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    folder = parser.parse_args().data_dir
    lengths = reconstruct_lengths(folder)
    lexical = reconstruct_lexical(folder)
    lists, invalid = reconstruct_lists(folder)
    references = {
        "text_lengths": "text_lengths_summary.json",
        "own_donor_lexical": "own_donor_lexical_summary.json",
        "cf_lists": "cf_list_summary.json",
    }
    actual = {"text_lengths": lengths, "own_donor_lexical": lexical, "cf_lists": lists}
    checks = {name: compare(actual[name], json.loads((folder / file).read_text())) for name, file in references.items()}
    expected_invalid = csv_rows(folder, "reader_invalid_counts.csv")
    for row in expected_invalid:
        for key in ("n", "valid", "invalid", "common_valid"):
            row[key] = int(row[key])
    checks["reader_invalid_counts"] = compare(invalid, expected_invalid)
    files = ["text_lengths_per_user.csv", "own_donor_lexical_pairs.csv", "cf_list_per_user.csv", "reader_invalid_counts.csv", *references.values()]
    validation = {
        "passed": all(not result["differences"] for result in checks.values()),
        "scope": "Public pseudonymous CSV-to-aggregate arithmetic only; does not independently validate private text lengths, lexical similarities, raw rankings, or initial validity labels.",
        "private_inputs_read": False, "models_encoders_tokenizers_called": 0,
        "new_confidence_intervals_or_hypothesis_tests": False,
        "absolute_tolerance": 1e-12,
        "numeric_values_compared": sum(r["numeric_values_compared"] for r in checks.values()),
        "max_absolute_difference": max(r["max_absolute_difference"] for r in checks.values()),
        "checks": checks,
        "public_input_sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in files},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "environment": {"python": platform.python_version(), "dependencies": "Python standard library only"},
        "reference_files_and_previous_validations_modified": False,
    }
    (folder / "public_descriptive_validation.json").write_text(json.dumps(validation, indent=2, allow_nan=False) + "\n")
    print(json.dumps(validation, indent=2))
    if not validation["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
