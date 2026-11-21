#!/usr/bin/env python3
"""Reproduce anonymous candidate-order outcome analyses without model inference.

Python 3.10+ and NumPy are required. All four validity/fallback policies, both
metrics, all frozen contrasts, and cohort-interaction intervals are computed.
This module is separate from the earlier revision analysis in reproduce.py.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
COHORTS = ("IO", "CV")
CONDITIONS = ("C", "LF_cf", "LM_cf", "LF_hash", "LM_hash")
METRICS = ("hr10", "ndcg10")
POLICIES = ("cf_fallback", "strict_zero", "common_valid", "no_summary_fallback")
CONTRASTS = {
    "order_interaction": {"LM_hash": 1, "LF_hash": -1, "LM_cf": -1, "LF_cf": 1},
    "summary_minus_facts_hash": {"LM_hash": 1, "LF_hash": -1},
    "summary_minus_facts_cf": {"LM_cf": 1, "LF_cf": -1},
    "summary_order_change": {"LM_hash": 1, "LM_cf": -1},
    "facts_order_change": {"LF_hash": 1, "LF_cf": -1},
    "summary_hash_minus_cf_ranker": {"LM_hash": 1, "C": -1},
    "facts_hash_minus_cf_ranker": {"LF_hash": 1, "C": -1},
}
SEED, N_BOOT, TOLERANCE = 20261111, 10000, 1e-12


def read_json(path):
    return json.loads(Path(path).read_text())


def flag(value):
    if value in (True, "True", "true", "1", 1):
        return True
    if value in (False, "False", "false", "0", 0):
        return False
    raise ValueError("Invalid Boolean value")


def load_rows():
    with (HERE / "data/order_per_user.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1212 or len({r["evaluation_id"] for r in rows}) != 1212:
        raise ValueError("Unexpected or duplicate evaluation rows")
    for row in rows:
        for key in row:
            if key.endswith(("_hr10", "_ndcg10")):
                row[key] = float(row[key])
                if not np.isfinite(row[key]) or not 0 <= row[key] <= 1:
                    raise ValueError("Metric outside [0, 1]")
            elif key.endswith("_valid") or key == "own_summary_fallback":
                row[key] = flag(row[key])
        for condition in CONDITIONS:
            if row[condition + "_hr10"] not in (0., 1.):
                raise ValueError("HR must be a binary per-user hit indicator")
    for cohort, expected_users, expected_components in (("IO", 840, 420), ("CV", 372, 372)):
        selected = [r for r in rows if r["cohort"] == cohort]
        if len(selected) != expected_users or len({r["component_id"] for r in selected}) != expected_components:
            raise ValueError("Unexpected cohort or component count")
    return rows


def cohort_values(rows, policy):
    keep = np.array([
        all(r[c + "_valid"] for c in CONDITIONS[1:]) if policy == "common_valid"
        else not r["own_summary_fallback"] if policy == "no_summary_fallback"
        else True for r in rows], dtype=bool)
    values = {metric: {condition: np.array([
        0. if policy == "strict_zero" and not r[condition + "_valid"]
        else r[condition + "_" + metric] for r in rows], dtype=float)
        for condition in CONDITIONS} for metric in METRICS}
    return keep, values


def make_plan(rows, keep, cohort):
    # Every policy restarts its cohort-specific child stream, matching the
    # frozen specification. Anonymized identifiers are never sorted.
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(2)[COHORTS.index(cohort)])
    domains = {}
    component_domains = {}
    for i, row in enumerate(rows):
        component_domains.setdefault(row["component_id"], set()).add(row["target_domain"])
        if keep[i]:
            domains.setdefault(row["target_domain"], {}).setdefault(row["component_id"], []).append(i)
    if any(len(d) != 1 for d in component_domains.values()):
        raise ValueError("A component crosses domain strata")
    plans = []
    n_users = int(keep.sum())
    for domain in sorted(domains):
        members = [np.array(indices, dtype=np.int64) for indices in domains[domain].values()]
        if len(members) < 2:
            raise ValueError("Insufficient retained units in a stratum")
        sizes = np.array([len(indices) for indices in members], dtype=np.int64)
        draws = rng.multinomial(len(members), np.full(len(members), 1. / len(members)), size=N_BOOT)
        if not np.all(draws.sum(axis=1) == len(members)):
            raise ValueError("Malformed bootstrap multiplicities")
        plans.append({"members": members, "sizes": sizes, "draws": draws.astype(np.int16),
                      "weight": int(sizes.sum()) / n_users})
    return plans, n_users, sum(len(p["members"]) for p in plans)


def bootstrap_matrix(matrix, plans, cohort, n_users):
    result = np.zeros((N_BOOT, matrix.shape[1]), dtype=float)
    # In CV every bootstrap unit is one user, so domain weighting simplifies
    # exactly to the sum of integer HR contrast numerators divided by N.
    # This avoids interpreting a -4e-19 upper endpoint as a negative interval.
    cv_hr_integer_sums = np.zeros((N_BOOT, len(CONTRASTS)), dtype=np.int64)
    for plan in plans:
        group_sums = np.array([matrix[indices].sum(axis=0) for indices in plan["members"]])
        denominator = plan["draws"] @ plan["sizes"]
        result += plan["weight"] * (plan["draws"] @ group_sums) / denominator[:, None]
        if cohort == "CV":
            if not np.all(plan["sizes"] == 1):
                raise ValueError("CV bootstrap units must be individual users")
            hr_sums = group_sums[:, :len(CONTRASTS)]
            if not np.array_equal(hr_sums, hr_sums.astype(np.int64)):
                raise ValueError("Noninteger HR contrast")
            cv_hr_integer_sums += plan["draws"].astype(np.int64) @ hr_sums.astype(np.int64)
    if cohort == "CV":
        exact_hr = cv_hr_integer_sums / n_users
        max_error = float(np.max(np.abs(result[:, :len(CONTRASTS)] - exact_hr)))
        if max_error > TOLERANCE:
            raise ValueError("Integer and floating CV HR aggregation disagree")
        result[:, :len(CONTRASTS)] = exact_hr
    return result, cv_hr_integer_sums if cohort == "CV" else None


def stable_endpoint(value):
    # Use an explicit numerical tolerance for strict boundary decisions. This
    # does not change the scientific practical margin of 0.01.
    for boundary in (0., -.01, .01):
        if abs(value - boundary) <= TOLERANCE:
            return boundary
    return float(value)


def interval(values, distribution):
    raw_low, raw_high = np.quantile(distribution, [.025, .975])
    low, high = stable_endpoint(raw_low), stable_endpoint(raw_high)
    return {"estimate": float(np.mean(values)), "ci_low": low, "ci_high": high,
            "confidence_level": .95, "material_threshold": .01,
            "ci_excludes_zero": low > 0 or high < 0,
            "ci_excludes_positive_0_01": high < .01,
            "ci_excludes_negative_0_01": low > -.01,
            "ci_entirely_within_plus_minus_0_01": low > -.01 and high < .01}


def summarize_means(rows, keep, values, cohort, policy):
    results = []
    strata = ("all", *sorted({r["target_domain"] for r in rows}), "CF_hit", "CF_miss")
    for stratum in strata:
        mask = keep.copy()
        if stratum in ("CF_hit", "CF_miss"):
            mask &= (values["hr10"]["C"] > 0) == (stratum == "CF_hit")
        elif stratum != "all":
            mask &= np.array([r["target_domain"] == stratum for r in rows])
        if not mask.any():
            continue
        for condition in CONDITIONS:
            results.append({"cohort": cohort, "policy": policy, "stratum": stratum,
                            "condition": condition, "n_users": int(mask.sum()),
                            "invalid_outputs": sum(not rows[i][condition + "_valid"] for i in np.flatnonzero(mask)),
                            **{metric: float(values[metric][condition][mask].mean()) for metric in METRICS}})
    return results


def analyze(rows):
    means, effects, integer_checks = [], [], []
    specs = [(metric, contrast) for metric in METRICS for contrast in CONTRASTS]
    for policy in POLICIES:
        interactions = {}
        for cohort in COHORTS:
            selected = [r for r in rows if r["cohort"] == cohort]
            keep, values = cohort_values(selected, policy)
            plans, n_users, n_components = make_plan(selected, keep, cohort)
            matrix = np.column_stack([sum(coefficient * values[metric][condition]
                                          for condition, coefficient in CONTRASTS[contrast].items())
                                      for metric, contrast in specs])
            distribution, hr_integer_sums = bootstrap_matrix(matrix, plans, cohort, n_users)
            for column, (metric, contrast) in enumerate(specs):
                role = "primary" if (cohort, policy, metric, contrast) == (
                    "IO", "cf_fallback", "hr10", "order_interaction") else "explanatory"
                if policy != "cf_fallback":
                    role = "sensitivity"
                effects.append({"cohort": cohort, "policy": policy, "metric": metric,
                                "contrast": contrast, "stratum": "all", "role": role,
                                "n_users": n_users, "n_components": n_components,
                                **interval(matrix[keep, column], distribution[:, column])})
                if contrast == "order_interaction":
                    interactions[(cohort, metric)] = (matrix[keep, column], distribution[:, column])
            means.extend(summarize_means(selected, keep, values, cohort, policy))
            if cohort == "CV":
                integer_checks.append({"cohort": cohort, "policy": policy, "contrast": "order_interaction",
                                       "integer_numerator_quantiles": np.quantile(hr_integer_sums[:, 0], [.025, .975]).tolist(),
                                       "denominator": n_users,
                                       "ci_high": interval(matrix[keep, 0], distribution[:, 0])["ci_high"]})
        for metric in METRICS:
            io_values, io_draws = interactions[("IO", metric)]
            cv_values, cv_draws = interactions[("CV", metric)]
            effects.append({"cohort": "CV_minus_IO", "policy": policy, "metric": metric,
                            "contrast": "cohort_difference_in_order_interaction", "stratum": "all",
                            "role": "explanatory" if policy == "cf_fallback" else "sensitivity",
                            "n_users": len(io_values) + len(cv_values),
                            **interval([float(cv_values.mean() - io_values.mean())], cv_draws - io_draws)})
    return means, effects, integer_checks


def verify_results(means, effects, expected):
    maximum, counts = 0., {}
    for label, actual_rows, expected_rows, keys, numeric in (
        ("means", means, expected["means"], ("cohort", "policy", "stratum", "condition"),
         ("hr10", "ndcg10")),
        ("effects", effects, expected["effects"], ("cohort", "policy", "metric", "contrast", "stratum"),
         ("estimate", "ci_low", "ci_high", "confidence_level", "material_threshold"))):
        actual_index = {tuple(r[k] for k in keys): r for r in actual_rows}
        expected_index = {tuple(r[k] for k in keys): r for r in expected_rows}
        if len(actual_index) != len(actual_rows) or set(actual_index) != set(expected_index):
            raise ValueError("Result identities differ: " + label)
        for key, reference in expected_index.items():
            result = actual_index[key]
            for field in numeric:
                maximum = max(maximum, abs(result[field] - reference[field]))
            for field in ("n_users", "n_components", "invalid_outputs", "role"):
                if field in reference and result.get(field) != reference[field]:
                    raise ValueError("Population or role mismatch: " + str(key) + " / " + field)
            if label == "effects":
                low, high = stable_endpoint(reference["ci_low"]), stable_endpoint(reference["ci_high"])
                if result["ci_excludes_zero"] != (low > 0 or high < 0):
                    raise ValueError("Zero-exclusion interpretation mismatch")
        counts[label + "_rows"] = len(actual_rows)
    return maximum, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for name, checksum in read_json(HERE / "MANIFEST.json")["files_sha256"].items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != checksum:
            raise ValueError("Artifact file checksum mismatch: " + name)
    spec = read_json(HERE / "data/order_statistical_specification.json")
    if (spec["seed"], spec["replicates"], spec["numeric_tolerance"]) != (SEED, N_BOOT, TOLERANCE):
        raise ValueError("Statistical specification differs from implementation")
    rows = load_rows()
    means, effects, integer_checks = analyze(rows)
    maximum, counts = verify_results(means, effects, read_json(HERE / "data/order_expected_results.json"))
    exact_check = next(r for r in integer_checks if r["policy"] == "cf_fallback")
    if exact_check["integer_numerator_quantiles"] != [-30., 0.] or exact_check["ci_high"] != 0.:
        raise ValueError("CV HR numerical erratum was not independently reproduced")
    result = {"status": "passed" if maximum <= TOLERANCE else "failed",
              "max_absolute_difference_from_retained_results": maximum,
              "numeric_tolerance": TOLERANCE, "users": len(rows), "cohort_users": {"IO": 840, "CV": 372},
              "policies": list(POLICIES), "condition_count_per_cohort": len(CONDITIONS), **counts,
              "bootstrap_replicates": N_BOOT, "numpy_version": np.__version__,
              "model_calls": 0, "network_calls": 0, "means": means, "effects": effects,
              "cv_hr_integer_checks": integer_checks,
              "scope": "Retained per-user metric aggregation; no prediction, ranking, or execution-provenance reconstruction",
              "cv_hr_interaction_note": "Upper CI endpoint is exactly zero; the frozen tiny negative float is not strict zero exclusion."}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("means", "effects")}, indent=2))
    if args.verify and result["status"] != "passed":
        raise SystemExit("Order results were not reproduced within tolerance")


if __name__ == "__main__":
    main()
