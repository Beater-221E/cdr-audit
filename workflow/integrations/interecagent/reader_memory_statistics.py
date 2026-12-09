"""User-paired exploratory statistics for controlled reader-memory experiments.

Pure Python; no model calls and no filtering of failed requests. A caller must
provide explicit strict/system outcomes and retain all frozen users and orders.
"""
import math
import random
import statistics
from collections import defaultdict


def ranking_metrics(ranking, target, valid=True, k=10):
    if not valid or target not in ranking[:k]:
        return {"ndcg_at_10": 0.0, "recall_at_10": 0.0}
    rank = ranking.index(target) + 1
    return {"ndcg_at_10": 1.0 / math.log2(rank + 1), "recall_at_10": 1.0}


def ndcg_decomposition(c, l, t):
    """Exact score decomposition relative to CF; not a causal mechanism claim."""
    below = min(t, c) - min(l, c)
    above = max(t - c, 0.0) - max(l - c, 0.0)
    terms = {
        "repair_below_cf": max(below, 0.0),
        "gain_above_cf": max(above, 0.0),
        "lose_above_cf": max(-above, 0.0),
        "worsen_below_cf": max(-below, 0.0),
    }
    reconstructed = (terms["repair_below_cf"] + terms["gain_above_cf"]
                     - terms["lose_above_cf"] - terms["worsen_below_cf"])
    if not math.isclose(t - l, reconstructed, rel_tol=0, abs_tol=1e-12):
        raise AssertionError("NDCG decomposition failed")
    return {**terms, "net": t - l}


def user_means(rows, value_key):
    grouped = defaultdict(list)
    for row in rows:
        value = float(row[value_key])
        if not math.isfinite(value):
            raise ValueError("Nonfinite analysis value")
        grouped[row["user_id"]].append(value)
    return {user: statistics.mean(values) for user, values in grouped.items()}


def quantile(values, probability):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("Empty quantile")
    index = (len(ordered) - 1) * probability
    lo, hi = math.floor(index), math.ceil(index)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def paired_user_interval(differences, replicates=5000, seed=20261110):
    """Bootstrap independent users, after averaging each user's repeated orders."""
    values = list(differences.values())
    if not values:
        raise ValueError("No paired users")
    rng = random.Random(seed)
    draws = [statistics.mean(rng.choices(values, k=len(values)))
             for _ in range(replicates)]
    return {
        "n_users": len(values), "mean_difference": statistics.mean(values),
        "ci95": [quantile(draws, .025), quantile(draws, .975)],
        "positive_users": sum(v > 1e-12 for v in values),
        "zero_users": sum(abs(v) <= 1e-12 for v in values),
        "negative_users": sum(v < -1e-12 for v in values),
        "bootstrap_replicates": replicates, "bootstrap_seed": seed,
        "scope": "Exploratory development estimate, not a confirmatory test.",
    }


def summarize_paired_queries(queries, arms=("C", "L0", "LF", "LS")):
    """Each query: user_id, request_id, order, and arm metric dictionaries.

    Call separately for strict invalid-as-zero and deployed CF-fallback metrics.
    Never discard an invalid query before constructing the supplied outcomes.
    """
    if not queries:
        raise ValueError("Empty query set")
    identity = [(q["request_id"], q["order"]) for q in queries]
    if len(set(identity)) != len(identity):
        raise ValueError("Duplicate paired request/order")
    if any(set(q["outcomes"]) != set(arms) for q in queries):
        raise ValueError("Incomplete paired arms")
    metrics = ("ndcg_at_10", "recall_at_10")
    aggregates = {}
    for arm in arms:
        aggregates[arm] = {}
        for metric in metrics:
            rows = [{"user_id": q["user_id"], "value": q["outcomes"][arm][metric]}
                    for q in queries]
            aggregates[arm][metric] = statistics.mean(user_means(rows, "value").values())
    contrasts = {}
    for treatment, control in (("LS", "L0"), ("LS", "C"), ("LF", "L0"),
                               ("LF", "C"), ("LS", "LF"), ("L0", "C")):
        contrasts[treatment + "-" + control] = {}
        for metric in metrics:
            rows = [{"user_id": q["user_id"],
                     "difference": q["outcomes"][treatment][metric] - q["outcomes"][control][metric]}
                    for q in queries]
            contrasts[treatment + "-" + control][metric] = paired_user_interval(user_means(rows, "difference"))
    cell_rows = defaultdict(list)
    decomposition_rows = []
    for q in queries:
        bits = "".join(str(int(q["outcomes"][a]["recall_at_10"])) for a in ("C", "L0", "LS"))
        for index in range(8):
            cell = format(index, "03b")
            cell_rows[cell].append({"user_id": q["user_id"], "value": float(bits == cell)})
        decomposition_rows.append({"user_id": q["user_id"], **ndcg_decomposition(
            *(q["outcomes"][a]["ndcg_at_10"] for a in ("C", "L0", "LS")))})
    cells = {cell: statistics.mean(user_means(rows, "value").values())
             for cell, rows in cell_rows.items()}
    recall_change = cells["001"] + cells["101"] - cells["010"] - cells["110"]
    expected = aggregates["LS"]["recall_at_10"] - aggregates["L0"]["recall_at_10"]
    if not math.isclose(recall_change, expected, rel_tol=0, abs_tol=1e-12):
        raise AssertionError("Hit transition identity failed")
    decomp = {key: statistics.mean(user_means(decomposition_rows, key).values())
              for key in decomposition_rows[0] if key != "user_id"}
    return {"users": len({q["user_id"] for q in queries}), "paired_queries": len(queries),
            "arms": aggregates, "paired_contrasts": contrasts,
            "hit_transition_cells": cells, "ndcg_decomposition": decomp,
            "interpretation": "Transitions and score identities describe outcomes; they do not identify a semantic or attention mechanism."}
