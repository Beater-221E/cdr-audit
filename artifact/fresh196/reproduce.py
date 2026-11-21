#!/usr/bin/env python3
"""Reproduce frozen fresh196 statistics offline from outcomes-only CSVs."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np

SEED = 20261117
ARMS = ["F", "N", "M1", "M3", "M4", "D1", "M1r"]
MODELS = {"Qwen": "Qwen2.5-7B-Instruct", "Mistral": "Mistral-7B-Instruct-v0.3"}
POLICIES = ["strict_zero", "common_valid", "no_writer_fallback_common_valid"]


# Verbatim statistical kernel from scripts/analyze_memory_independent_v1.py.
def interval(values,labels,level=.975):
    rng=np.random.default_rng(SEED); sims=np.zeros(10000); point=0.; sizes={}; counts={}
    domains=sorted({r['target_domain'] for r in labels.values()})
    for domain in domains:
        groups=defaultdict(list)
        for u,v in values.items():
            if labels[u]['target_domain']==domain:groups[labels[u]['donor_component_id']].append(float(v))
        if not groups:return {'status':'NOT_ESTIMABLE_MISSING_DOMAIN','n':len(values)}
        keys=sorted(groups);sums=np.array([sum(groups[k]) for k in keys]);ns=np.array([len(groups[k]) for k in keys])
        weight=1/len(domains)
        point+=weight*sums.sum()/ns.sum();sizes[domain]=int(ns.sum());counts[domain]=len(keys)
        ix=rng.integers(0,len(keys),size=(10000,len(keys)))
        sims+=weight*sums[ix].sum(axis=1)/ns[ix].sum(axis=1)
    lo,hi=np.quantile(sims,[(1-level)/2,1-(1-level)/2])
    return {'status':'ESTIMATED','n':len(values),'mean':float(point),'ci':[float(lo),float(hi)],
        'confidence':level,'n_by_domain':sizes,'components_by_domain':counts,'bootstrap_replicates':10000,
        'nonzero_user_contrasts':sum(float(v)!=0 for v in values.values()),
        'degenerate_bootstrap':bool(lo==hi),
        'precision_warning':'A degenerate empirical bootstrap interval is not evidence of population equivalence; rare discordances may remain unobserved.' if lo==hi else None}


def truth(value):
    if value not in {"True", "False", "1", "0"}:
        raise ValueError("Unexpected Boolean encoding")
    return value in {"True", "1"}


def read_data(folder):
    with (folder / "users.csv").open(newline="") as handle:
        labels = {r["user_id"]: r for r in csv.DictReader(handle)}
    assert len(labels) == 196
    for user, row in labels.items():
        for key in ("repeat_selected", "self_any_writer_fallback", "donor_any_writer_fallback"):
            row[key] = truth(row[key])
        for key in ("cf_hr", "cf_ndcg"):
            row[key] = float(row[key])
        row["cf_rank"] = int(row["cf_rank"]) if row["cf_rank"] else None
        donor = labels[row["donor_user_id"]]
        assert donor["donor_user_id"] == user
        assert donor["donor_component_id"] == row["donor_component_id"]
        assert donor["target_domain"] == row["target_domain"]
    metrics = {}
    with (folder / "outcomes.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["family"], row["model"], row["user_id"], row["arm"])
            assert key not in metrics
            assert row["target_domain"] == labels[row["user_id"]]["target_domain"]
            row["valid"] = truth(row["valid"])
            row["hr"], row["ndcg"] = float(row["hr"]), float(row["ndcg"])
            row["rank"] = int(row["rank"]) if row["rank"] else None
            metrics[key] = row
    assert len(metrics) == 3136
    errors = []
    for key, row in list(metrics.items()) + [(u, {"valid": True, "rank": r["cf_rank"], "hr": r["cf_hr"], "ndcg": r["cf_ndcg"]}) for u, r in labels.items()]:
        rank = row["rank"]
        assert rank is None or 1 <= rank <= 10
        hr = float(row["valid"] and rank is not None)
        ndcg = 1 / math.log2(rank + 1) if hr else 0.0
        if row["hr"] != hr or not math.isclose(row["ndcg"], ndcg, abs_tol=1e-14):
            errors.append(str(key))
    assert not errors, "Target-rank/metric inconsistency"
    return labels, metrics


def core_analysis(model, labels, metrics):
    def value(u, a):
        return metrics[("core", model, u, a)]
    result = {"n": 196, "policies": {}, "means": {}}
    result["direct_cf"] = {m: sum(r["cf_" + m] for r in labels.values()) / len(labels) for m in ("hr", "ndcg")}
    for arm in ARMS:
        xs = [value(u, arm) for u in labels]
        result["means"][arm] = {"n": len(xs), "valid": sum(x["valid"] for x in xs), **{m: sum(x[m] for x in xs) / len(xs) for m in ("hr", "ndcg")}}
    masks = []
    for policy in POLICIES:
        users = list(labels)
        if policy != "strict_zero":
            users = [u for u in users if all(value(u, a)["valid"] for a in ARMS[:-1])]
        if policy.startswith("no_writer"):
            users = [u for u in users if not labels[u]["self_any_writer_fallback"] and not labels[u]["donor_any_writer_fallback"]]
        repeat = [u for u in users if labels[u]["repeat_selected"]]
        if policy != "strict_zero":
            repeat = [u for u in repeat if value(u, "M1r")["valid"]]
        for u in labels:
            masks.append({"model": model, "policy": policy, "user_id": u, "utility_mask": int(u in users), "sensitivity_mask": int(u in repeat)})
        deltas, noises, variants = {}, [], []
        for u in repeat:
            h = [value(u, a)["hr"] for a in ("M1", "M3", "M4")]
            variant = sum(h[i] != h[j] for i in range(3) for j in range(i + 1, 3)) / 3
            noise = float(h[0] != value(u, "M1r")["hr"])
            deltas[u] = variant - noise
            variants.append(variant)
            noises.append(noise)
        summary = {
            "H1_M1_minus_D1": interval({u: value(u, "M1")["hr"] - value(u, "D1")["hr"] for u in users}, labels),
            "H2_variant_minus_repeat_disagreement": interval(deltas, labels),
            "repeat_n": len(repeat), "repeat_hit_changes": int(sum(noises)),
            "variant_pair_disagreement": sum(variants) / len(variants) if variants else None,
            "secondary": {},
        }
        if repeat and not sum(noises):
            summary["zero_repeat_binomial_upper95_descriptive"] = 1 - .05 ** (1 / len(repeat))
        for a, b in (("F", "M1"), ("M3", "M1"), ("M4", "M1"), ("M1", "N")):
            summary["secondary"][a + "-" + b] = {m: interval({u: value(u, a)[m] - value(u, b)[m] for u in users}, labels, .95) for m in ("hr", "ndcg")}
        for arm in ("F", "N", "M1"):
            summary["secondary"][arm + "-C"] = {m: interval({u: value(u, arm)[m] - labels[u]["cf_" + m] for u in users}, labels, .95) for m in ("hr", "ndcg")}
        result["policies"][policy] = summary
    return result, masks


def layout_analysis(labels, metrics):
    def value(u, a):
        return metrics[("layout", MODELS["Qwen"], u, a)]
    common = [u for u in labels if all(value(u, a)["valid"] for a in ("LINE", "PARAGRAPH"))]
    result = {"policies": {}}
    for policy, users in (("strict_zero", sorted(labels)), ("common_valid", sorted(common))):
        result["policies"][policy] = {
            "n": len(users),
            "means": {a: {m: sum(value(u, a)[m] for u in users) / len(users) for m in ("hr", "ndcg")} for a in ("LINE", "PARAGRAPH")},
            "PARAGRAPH_minus_LINE": {m: interval({u: value(u, "PARAGRAPH")[m] - value(u, "LINE")[m] for u in users}, labels, .95) for m in ("hr", "ndcg")},
            "hit_changes": sum(value(u, "PARAGRAPH")["hr"] != value(u, "LINE")["hr"] for u in users),
        }
    return result


def compare(actual, expected, path="", stats=None):
    if stats is None:
        stats = {"numeric_values_compared": 0, "max_absolute_difference": 0.0, "differences": []}
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            stats["differences"].append({"path": path, "reason": "key mismatch"})
        for key in expected.keys() & actual.keys():
            compare(actual[key], expected[key], path + "/" + key, stats)
    elif isinstance(expected, list):
        if len(actual) != len(expected):
            stats["differences"].append({"path": path, "reason": "length mismatch"})
        for i, (a, e) in enumerate(zip(actual, expected)):
            compare(a, e, path + "/" + str(i), stats)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        delta = abs(actual - expected)
        stats["numeric_values_compared"] += 1
        stats["max_absolute_difference"] = max(stats["max_absolute_difference"], delta)
        if delta > 1e-12:
            stats["differences"].append({"path": path, "actual": actual, "expected": expected})
    elif actual != expected:
        stats["differences"].append({"path": path, "actual": actual, "expected": expected})
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    folder = args.data_dir
    labels, metrics = read_data(folder)
    results, masks = {"models": {}, "layout": layout_analysis(labels, metrics)}, []
    for name, model in MODELS.items():
        results["models"][name], rows = core_analysis(model, labels, metrics)
        masks.extend(rows)
    expected = json.loads((folder / "expected_results.json").read_text())
    validation = compare(results, expected)
    validation.update({
        "passed": not validation["differences"], "absolute_tolerance": 1e-12,
        "users": len(labels), "donor_components": len({r["donor_component_id"] for r in labels.values()}),
        "outcome_rows": len(metrics), "rank_metric_consistency_checks": len(metrics) + len(labels),
        "seed": SEED, "bootstrap_replicates": 10000,
        "primary_intervals_reproduced": 12, "secondary_core_intervals_reproduced": 84,
        "layout_intervals_reproduced": 4,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "input_sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in ("users.csv", "outcomes.csv", "expected_results.json")},
        "scope": "Outcome-level statistical reconstruction only; no independent raw-response, meaning-preservation, serving, or physical-log verification.",
    })
    for name, data in (("recomputed_results.json", results), ("validation.json", validation)):
        (folder / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    with (folder / "analysis_masks.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(masks[0]))
        writer.writeheader()
        writer.writerows(masks)
    print(json.dumps(validation, indent=2))
    if not validation["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
