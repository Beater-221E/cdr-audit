#!/usr/bin/env python3
"""Recompute anonymous outcome aggregates and revision intervals without models.

Requires Python 3.10+ and NumPy. This checks retained per-user metrics and
component bootstrap aggregation; it does not regenerate model predictions.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent


def load_json(path):
    return json.loads(Path(path).read_text())


def flag(value):
    if value in (True, "True", "true", "1", 1):
        return True
    if value in (False, "False", "false", "0", 0):
        return False
    raise ValueError("Invalid Boolean value")


def load_rows():
    with (HERE / "data/per_user.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len({row["evaluation_id"] for row in rows}) == len(rows) == 840
    assert len({row["component_id"] for row in rows}) == 420
    for row in rows:
        for key in row:
            if key.endswith(("_ndcg10", "_hr10")):
                row[key] = float(row[key])
            elif key.endswith("_valid") or key == "own_summary_fallback":
                row[key] = flag(row[key])
    return rows


def mask_and_values(rows, effect):
    terms, metric, policy = effect["terms"], effect["metric"], effect["policy"]
    selected, values = [], []
    if policy not in {"cf_fallback", "strict_zero", "common_valid", "no_own_summary_fallback"}:
        raise ValueError("Unsupported policy: " + policy)
    for index, row in enumerate(rows):
        if policy == "common_valid" and not all(row[name + "_valid"] for name in terms):
            continue
        if policy == "no_own_summary_fallback" and row["own_summary_fallback"]:
            continue
        value = 0.
        for name, coefficient in terms.items():
            part = row[name + "_" + metric]
            if policy == "strict_zero" and not row[name + "_valid"]:
                part = 0.
            value += coefficient * part
        selected.append(index)
        values.append(value)
    return np.array(selected, dtype=np.int64), np.array(values, dtype=np.float64)


def bootstrap_plan(rows, selected, replicates=10000, seed=20261111):
    """Retain original CSV order within each stratum/component construction."""
    rng = np.random.default_rng(seed)
    plans = []
    for domain in sorted({rows[i]["target_domain"] for i in selected}):
        groups = {}
        for local, original in enumerate(selected):
            row = rows[original]
            if row["target_domain"] == domain:
                groups.setdefault(row["component_id"], []).append(local)
        members = [np.array(group, dtype=np.int64) for group in groups.values()]
        sizes = np.array([len(group) for group in members], dtype=np.int64)
        probabilities = np.full(len(members), 1. / len(members), dtype=np.float64)
        draws = np.empty((replicates, len(members)), dtype=np.int16)
        for begin in range(0, replicates, 250):
            count = min(250, replicates - begin)
            draws[begin:begin + count] = rng.multinomial(len(members), probabilities, size=count)
        # Both members of a retained component receive the same multiplicity.
        assert np.all(draws.sum(axis=1) == len(members))
        plans.append({"domain": domain, "members": members, "sizes": sizes,
                      "draws": draws, "weight": float(sizes.sum()) / len(selected)})
    assert abs(sum(p["weight"] for p in plans) - 1.) < 1e-12
    return plans


def estimate_effect(rows, effect, cache):
    selected, values = mask_and_values(rows, effect)
    key = tuple(selected.tolist())
    if key not in cache:
        cache[key] = bootstrap_plan(rows, selected)
    distribution = np.zeros(10000, dtype=np.float64)
    for plan in cache[key]:
        sums = np.array([values[group].sum() for group in plan["members"]], dtype=np.float64)
        # Explicit component-count aggregation, separate from the study analyzer.
        numerator = plan["draws"] @ sums
        denominator = plan["draws"] @ plan["sizes"]
        distribution += plan["weight"] * numerator / denominator
    confidence = effect["confidence_level"]
    alpha = (1. - confidence) / 2.
    low, high = np.quantile(distribution, [alpha, 1. - alpha])
    return {"contrast": effect["contrast"], "metric": effect["metric"],
            "policy": effect["policy"], "stratum": "all",
            "estimate": float(np.mean(values)), "ci_low": float(low), "ci_high": float(high),
            "confidence_level": confidence, "n_users": len(selected),
            "n_components": len({rows[i]["component_id"] for i in selected})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="fail on a mismatch against retained expected results")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = load_json(HERE / "MANIFEST.json")
    for relative, expected_sha in manifest["files_sha256"].items():
        actual = hashlib.sha256((HERE / relative).read_bytes()).hexdigest()
        if actual != expected_sha:
            raise RuntimeError("Artifact file checksum mismatch: " + relative)
    rows = load_rows()
    expected = load_json(HERE / "data/expected_results.json")
    means = []
    maximum = 0.
    for reference in expected["means"]:
        name = reference["condition"]
        result = {"condition": name, "n_users": len(rows),
                  "ndcg10": float(np.mean([row[name + "_ndcg10"] for row in rows])),
                  "hr10": float(np.mean([row[name + "_hr10"] for row in rows])),
                  "invalid_outputs": sum(not row[name + "_valid"] for row in rows)}
        for metric in ("ndcg10", "hr10"):
            maximum = max(maximum, abs(result[metric] - reference[metric]))
        if result["invalid_outputs"] != reference["invalid_outputs"]:
            raise RuntimeError("Invalid-output count mismatch: " + name)
        means.append(result)
    cache, effects = {}, []
    for reference in expected["effects"]:
        result = estimate_effect(rows, reference, cache)
        for field in ("estimate", "ci_low", "ci_high"):
            maximum = max(maximum, abs(result[field] - reference[field]))
        if result["n_users"] != reference["n_users"] or result["n_components"] != reference["n_components"]:
            raise RuntimeError("Bootstrap population mismatch")
        effects.append(result)
    result = {"status": "passed" if maximum <= 1e-12 else "failed",
              "max_absolute_difference_from_retained_results": maximum,
              "means": means, "effects": effects,
              "conditions": len(means), "users": len(rows),
              "unique_bootstrap_masks": len(cache), "numpy_version": np.__version__,
              "model_calls": 0, "network_calls": 0,
              "scope": "aggregation of retained per-user metrics; not model inference reproduction"}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in ("means", "effects")}, indent=2))
    if args.verify and result["status"] != "passed":
        raise SystemExit("Retained results were not reproduced within 1e-12")


if __name__ == "__main__":
    main()
