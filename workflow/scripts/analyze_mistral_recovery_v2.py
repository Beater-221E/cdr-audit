#!/usr/bin/env python3
"""Read-only analysis of the two frozen memory-boundary follow-up experiments.

This script never sends model requests.  It requires all 840 x 3 completed
records, checks their identities and validity, and refuses to overwrite its
output.  The confirmation cohort has already been inspected: these are
prospectively specified follow-ups on the same cohort, not a new holdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze_cross_domain_memory_use import evaluate_ranking


CONDITIONS = ("L0", "LF", "LM")
METRICS = ("ndcg10", "hr10")
EXPECTED_USERS = 840
REPLICATES = 10_000
SEED = 20261111
DELTA = 0.01


def canonical_bytes(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def episode_key(row):
    return hashlib.sha256(canonical_bytes({
        "user_id": row["user_id"], "request_id": row["request_id"],
    })).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(test, message):
    if not test:
        raise ValueError(message)


def checked_prepared(path):
    rows = read_json(path)
    require(isinstance(rows, list), f"Prepared data is not a list: {path}")
    require(len(rows) == EXPECTED_USERS,
            f"Expected {EXPECTED_USERS} prepared users, found {len(rows)}")
    by_key = {}
    user_ids = set()
    for row in rows:
        key = episode_key(row)
        require(key not in by_key, f"Duplicate prepared episode: {key}")
        require(row["user_id"] not in user_ids,
                f"More than one event for user {row['user_id']}")
        user_ids.add(row["user_id"])
        candidates = row["candidates"]
        require(len(candidates) == 50, f"Expected 50 candidates: {key}")
        aliases = [candidate["alias"] for candidate in candidates]
        item_ids = [candidate["item_id"] for candidate in candidates]
        require(len(set(aliases)) == 50 and len(set(item_ids)) == 50,
                f"Duplicate candidate alias or item: {key}")
        require(item_ids.count(row["target_item_id"]) == 1,
                f"Target is not a unique candidate: {key}")
        require(is_valid_ranking(row["cf_ranking"], aliases),
                f"Invalid prepared CF ranking: {key}")
        require(isinstance(row["target_domain"], str),
                f"Invalid target domain: {key}")
        by_key[key] = row
    return rows, by_key


def is_valid_ranking(ranking, aliases):
    return (
        isinstance(ranking, list)
        and len(ranking) == 10
        and all(isinstance(alias, str) for alias in ranking)
        and len(set(ranking)) == 10
        and set(ranking).issubset(set(aliases))
    )


def checked_records(directory, prepared, *, allow_donor):
    records = {}
    hashes = {}
    require(directory.is_dir(), f"Missing readers directory: {directory}")
    for path in sorted(directory.glob("*.json")):
        record = read_json(path)
        require(isinstance(record, dict), f"Reader record is not an object: {path}")
        condition = record.get("condition")
        if allow_donor and condition == "LD":
            continue
        require(condition in CONDITIONS, f"Unexpected reader condition: {path}")
        key = record.get("episode_key")
        require(key in prepared, f"Unknown or missing episode key: {path}")
        row = prepared[key]
        require(record.get("user_id") == row["user_id"],
                f"User ID mismatch: {path}")
        require(record.get("request_id") == row["request_id"],
                f"Request ID mismatch: {path}")
        require(episode_key(record) == key, f"Episode key mismatch: {path}")
        for field in ("valid", "own_summary_fallback", "donor_summary_fallback",
                      "physical_usage_known"):
            require(type(record.get(field)) is bool,
                    f"Missing or non-boolean {field}: {path}")
        require("transport_error" in record and record["transport_error"] is None,
                f"Transport failure or missing transport audit: {path}")
        require(record["physical_usage_known"],
                f"Physical request usage remains unresolved: {path}")
        require("ranking" in record, f"Missing ranking field: {path}")
        aliases = [candidate["alias"] for candidate in row["candidates"]]
        if record["valid"]:
            require(is_valid_ranking(record["ranking"], aliases),
                    f"Valid flag contradicts ranking content: {path}")
        else:
            require(record["ranking"] == row["cf_ranking"],
                    f"Invalid response does not contain prescribed CF fallback: {path}")
        record_key = (key, condition)
        require(record_key not in records,
                f"Duplicate episode/condition record: {path}")
        records[record_key] = record
        hashes[path.name] = sha256_file(path)
    expected = {(key, condition) for key in prepared for condition in CONDITIONS}
    require(set(records) == expected,
            f"Incomplete records in {directory}: found {len(records)}, "
            f"expected {len(expected)}, missing {len(expected - set(records))}")
    return records, {
        "directory": str(directory.resolve()), "records": len(records),
        "file_hash_manifest_sha256": hashlib.sha256(canonical_bytes(hashes)).hexdigest(),
    }


def checked_components(path, prepared):
    donors = read_json(path)
    require(isinstance(donors, dict), "Donor data must be an object")
    require(set(donors) == set(prepared), "Donor/prepared episode sets differ")
    groups = defaultdict(list)
    for key, row in prepared.items():
        donor = donors[key]
        component = donor["donor_component_id"]
        require(isinstance(component, (str, int)), f"Invalid component: {key}")
        donor_key = donor["donor_episode_key"]
        require(donor_key in prepared and donor_key != key,
                f"Invalid donor episode: {key}")
        require(donors[donor_key]["donor_component_id"] == component,
                f"Donor is outside component: {key}")
        require(donor["source_domain"] == row["source_domain"],
                f"Donor source-domain mismatch: {key}")
        require(prepared[donor_key]["source_domain"] == row["source_domain"],
                f"Cross-source-domain donor: {key}")
        groups[str(component)].append(key)
    for component, keys in groups.items():
        require(len({prepared[key]["target_domain"] for key in keys}) == 1,
                f"Component crosses target domains: {component}")
        for key in keys:
            require(donors[key]["component_size"] == len(keys),
                    f"Donor component-size mismatch: {key}")
    return {key: str(donors[key]["donor_component_id"]) for key in prepared}


def paired_bootstrap(values, components, domains, names,
                     replicates=REPLICATES, seed=SEED):
    """Paired domain-stratified component bootstrap, with fixed domain shares.

    Whole components are sampled multinomially within each target domain.
    The numerator and denominator both reflect sampled component sizes.
    Every contrast uses the same resamples.  No independent-row bootstrap is
    substituted for this procedure, including in restricted sensitivities.
    """
    values = np.asarray(values, dtype=float)
    require(values.ndim == 2 and values.shape[1] == len(names),
            "Bootstrap value/name shape mismatch")
    require(values.shape[0] > 0, "Cannot bootstrap an empty population")
    require(len(components) == len(domains) == values.shape[0],
            "Bootstrap population lengths differ")
    require(np.isfinite(values).all(), "Non-finite bootstrap input")
    rng = np.random.default_rng(seed)
    draws = np.zeros((replicates, len(names)), dtype=float)
    domain_array = np.asarray(domains)
    for domain in sorted(set(domains)):
        indices = np.flatnonzero(domain_array == domain)
        group_indices = defaultdict(list)
        for index in indices:
            group_indices[components[index]].append(index)
        ordered_groups = [group_indices[key] for key in sorted(group_indices)]
        sums = np.asarray([values[group].sum(axis=0) for group in ordered_groups])
        sizes = np.asarray([len(group) for group in ordered_groups], dtype=float)
        cluster_count = len(ordered_groups)
        probabilities = np.full(cluster_count, 1.0 / cluster_count)
        weight = len(indices) / len(values)
        for start in range(0, replicates, 250):
            end = min(start + 250, replicates)
            counts = rng.multinomial(cluster_count, probabilities, size=end - start)
            draws[start:end] += weight * (counts @ sums) / (counts @ sizes)[:, None]
    estimates = values.mean(axis=0)
    bounds = np.quantile(draws, [0.025, 0.975, 0.0125, 0.9875], axis=0)
    return {
        name: {
            "estimate": float(estimates[index]),
            "ci95": [float(bounds[0, index]), float(bounds[1, index])],
            "ci97_5": [float(bounds[2, index]), float(bounds[3, index])],
        }
        for index, name in enumerate(names)
    }


def metrics_for_record(row, record, strict_zero=False):
    if strict_zero and not record["valid"]:
        return {metric: 0.0 for metric in METRICS}
    values = evaluate_ranking(row, record["ranking"])
    require(all(metric in values and np.isfinite(values[metric]) for metric in METRICS),
            "Original evaluator returned invalid metrics")
    return {metric: float(values[metric]) for metric in METRICS}


def metric_arrays(keys, prepared, original, current, *, strict_zero=False):
    result = {}
    result["C"] = np.asarray([
        [evaluate_ranking(prepared[key], prepared[key]["cf_ranking"])[metric]
         for metric in METRICS] for key in keys
    ], dtype=float)
    for prefix, records in (("original", original), ("current", current)):
        for condition in CONDITIONS:
            result[f"{prefix}_{condition}"] = np.asarray([
                [values[metric] for metric in METRICS]
                for key in keys
                for values in [metrics_for_record(
                    prepared[key], records[key, condition], strict_zero=strict_zero,
                )]
            ], dtype=float)
    return result


def contrast_arrays(arrays):
    contrasts = {}
    for prefix in ("current", "original"):
        for condition in CONDITIONS:
            contrasts[f"{prefix}_{condition}_minus_C"] = (
                arrays[f"{prefix}_{condition}"] - arrays["C"]
            )
        for condition in ("LF", "LM"):
            contrasts[f"{prefix}_{condition}_minus_L0"] = (
                arrays[f"{prefix}_{condition}"] - arrays[f"{prefix}_L0"]
            )
        contrasts[f"{prefix}_LM_minus_LF"] = (
            arrays[f"{prefix}_LM"] - arrays[f"{prefix}_LF"]
        )
    for condition in CONDITIONS:
        contrasts[f"current_minus_original_{condition}"] = (
            arrays[f"current_{condition}"] - arrays[f"original_{condition}"]
        )
    for comparison in ("LM_minus_LF", "LM_minus_L0", "LF_minus_L0"):
        contrasts[f"interaction_{comparison}"] = (
            contrasts[f"current_{comparison}"] - contrasts[f"original_{comparison}"]
        )
    return contrasts


def describe_differences(delta):
    improved = delta > 0
    worsened = delta < 0
    unchanged = delta == 0
    return {
        "improved": int(improved.sum()), "worsened": int(worsened.sum()),
        "unchanged": int(unchanged.sum()),
        "mean_improvement_when_improved": float(delta[improved].mean()) if improved.any() else None,
        "mean_change_when_worsened": float(delta[worsened].mean()) if worsened.any() else None,
    }


def hit_transition(first, second):
    return {
        "gained": int(((first == 1) & (second == 0)).sum()),
        "lost": int(((first == 0) & (second == 1)).sum()),
        "both_hit": int(((first == 1) & (second == 1)).sum()),
        "both_miss": int(((first == 0) & (second == 0)).sum()),
    }


def analyze_subset(keys, prepared, original, current, components, *, strict_zero=False):
    if not keys:
        return {"n_users": 0, "estimable": False}
    arrays = metric_arrays(keys, prepared, original, current, strict_zero=strict_zero)
    contrasts = contrast_arrays(arrays)
    names = [f"{comparison}/{metric}" for comparison in contrasts for metric in METRICS]
    values = np.column_stack([
        contrasts[comparison][:, metric_index]
        for comparison in contrasts for metric_index in range(len(METRICS))
    ])
    intervals = paired_bootstrap(
        values, [components[key] for key in keys],
        [prepared[key]["target_domain"] for key in keys], names,
    )
    means = {
        condition: {metric: float(value[:, index].mean())
                    for index, metric in enumerate(METRICS)}
        for condition, value in arrays.items()
    }
    comparisons = {
        comparison: {metric: intervals[f"{comparison}/{metric}"] for metric in METRICS}
        for comparison in contrasts
    }
    distributions = {
        comparison: describe_differences(contrasts[comparison][:, 0])
        for comparison in ("current_LM_minus_LF", "current_LM_minus_L0",
                           "original_LM_minus_LF", "interaction_LM_minus_LF")
    }
    transitions = {
        "current_LM_vs_LF": hit_transition(arrays["current_LM"][:, 1], arrays["current_LF"][:, 1]),
        "current_LF_vs_L0": hit_transition(arrays["current_LF"][:, 1], arrays["current_L0"][:, 1]),
        "current_LM_vs_L0": hit_transition(arrays["current_LM"][:, 1], arrays["current_L0"][:, 1]),
    }
    return {
        "n_users": len(keys), "estimable": True,
        "target_domain_counts": dict(Counter(prepared[key]["target_domain"] for key in keys)),
        "means": means, "comparisons": comparisons,
        "ndcg_change_distributions": distributions, "hit_transitions": transitions,
    }


def record_audit(keys, records):
    return {
        condition: {
            "records": len(keys),
            "invalid_outputs": sum(not records[key, condition]["valid"] for key in keys),
            "own_summary_fallback": sum(records[key, condition]["own_summary_fallback"] for key in keys),
            "donor_summary_fallback": sum(records[key, condition]["donor_summary_fallback"] for key in keys),
            "transport_errors": sum(records[key, condition]["transport_error"] is not None for key in keys),
            "physical_usage_unknown": sum(not records[key, condition]["physical_usage_known"] for key in keys),
        }
        for condition in CONDITIONS
    }


def per_user_records(keys, prepared, original, current, components):
    rows = []
    arrays = metric_arrays(keys, prepared, original, current)
    contrasts = contrast_arrays(arrays)
    for index, key in enumerate(keys):
        row = prepared[key]
        rows.append({
            "episode_key": key, "user_id": row["user_id"], "request_id": row["request_id"],
            "source_domain": row["source_domain"], "target_domain": row["target_domain"],
            "donor_component_id": components[key],
            "cf_hit": bool(arrays["C"][index, 1]),
            "natural_cf_top50_contains_target": row.get("metadata", {}).get("natural_cf_top50_contains_target"),
            "metrics": {name: {metric: float(values[index, j]) for j, metric in enumerate(METRICS)}
                        for name, values in arrays.items()},
            "contrasts": {name: {metric: float(values[index, j]) for j, metric in enumerate(METRICS)}
                          for name, values in contrasts.items()},
            "record_status": {
                prefix: {
                    condition: {
                        field: records[key, condition][field]
                        for field in ("valid", "own_summary_fallback", "donor_summary_fallback",
                                      "transport_error", "physical_usage_known")
                    }
                    for condition in CONDITIONS
                }
                for prefix, records in (("original", original), ("current", current))
            },
            "ordered_top10_changed_LM_vs_LF": (
                current[key, "LM"]["ranking"] != current[key, "LF"]["ranking"]
            ),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True,
                        choices=("p1_reader_replication", "p2_cf_fields"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    original_root = root / "runs/cross_domain_memory_use_v1"
    supplement_root = root / "runs/memory_boundary_supplement_v1/p1_reader_replication/recovery_v2/execution"
    experiment_root = supplement_root / args.experiment
    output = experiment_root / "analysis.json"
    require(not output.exists(), f"Refusing to overwrite existing analysis: {output}")
    prepared_path = original_root / "prepared/confirmation.json"
    donors_path = original_root / "reader/confirmation/donors.json"
    _, prepared = checked_prepared(prepared_path)
    keys = sorted(prepared)
    components = checked_components(donors_path, prepared)
    original, original_manifest = checked_records(
        original_root / "reader/confirmation/readers", prepared, allow_donor=True,
    )
    current, current_manifest = checked_records(
        experiment_root / "readers", prepared, allow_donor=False,
    )
    reconciliation_path = experiment_root / "server_reconciliation.json"
    run_config_path = experiment_root / "run_config.json"
    freeze_path = supplement_root / "FREEZE.json"
    reconciliation = read_json(reconciliation_path)
    require(isinstance(reconciliation, dict), "Server reconciliation must be an object")
    require(reconciliation.get("passed") is True,
            "Independent server-log reconciliation has not passed")
    expected_records = EXPECTED_USERS * len(CONDITIONS)
    require(type(reconciliation.get("physical_completions")) is int
            and reconciliation["physical_completions"] == expected_records,
            "Server physical-completion count does not match the fixed experiment size")
    require(type(reconciliation.get("client_records")) is int
            and reconciliation["client_records"] == len(current) == expected_records,
            "Reconciled client-record count does not match checked reader records")
    require(isinstance(reconciliation.get("run_id"), str) and reconciliation["run_id"],
            "Missing reconciliation run ID")
    require(isinstance(reconciliation.get("server_log"), str) and reconciliation["server_log"],
            "Missing reconciled server-log path")
    require(run_config_path.is_file(), f"Missing frozen run configuration: {run_config_path}")
    require(freeze_path.is_file(), f"Missing supplement freeze manifest: {freeze_path}")
    reconciliation_sha256 = sha256_file(reconciliation_path)
    run_config_sha256 = sha256_file(run_config_path)
    freeze_sha256 = sha256_file(freeze_path)
    common_valid = [
        key for key in keys
        if all(records[key, condition]["valid"]
               for records in (original, current) for condition in CONDITIONS)
    ]
    no_summary_fallback = [
        key for key in keys
        if not any(records[key, condition][field]
                   for records in (original, current) for condition in CONDITIONS
                   for field in ("own_summary_fallback", "donor_summary_fallback"))
    ]
    cf_hits = [key for key in keys
               if evaluate_ranking(prepared[key], prepared[key]["cf_ranking"])["hr10"] == 1]
    cf_hit_set = set(cf_hits)
    cf_misses = [key for key in keys if key not in cf_hit_set]
    primary_name = ("current_LM_minus_LF" if args.experiment == "p1_reader_replication"
                    else "interaction_LM_minus_LF")
    main_result = analyze_subset(keys, prepared, original, current, components)
    result = {
        "schema_version": 1, "experiment": args.experiment,
        "study_status": "Prespecified follow-up on an already analyzed cohort; not a new holdout",
        "n_users": len(keys), "expected_current_records": EXPECTED_USERS * len(CONDITIONS),
        "integrity": {"complete": True, "transport_failures": 0,
                      "physical_usage_unknown": 0,
                      "server_global_logs_independently_reconciled": True,
                      "server_reconciliation_sha256": reconciliation_sha256,
                      "run_config_sha256": run_config_sha256,
                      "freeze_manifest_sha256": freeze_sha256,
                      "summary_factuality_independently_human_verified": False},
        "statistical_protocol": {
            "primary_metric": "ndcg10", "auxiliary_metric": "hr10",
            "primary_comparison": primary_name,
            "practical_increment_threshold_ndcg10": DELTA,
            "bootstrap": "Paired donor-component multinomial within target domain; fixed domain shares",
            "replicates": REPLICATES, "seed": SEED,
            "intervals": {"ci95": [0.025, 0.975], "ci97_5": [0.0125, 0.9875]},
            "multiplicity_note": "97.5% marginal intervals can support a Bonferroni family of the two prespecified primary comparisons; other comparisons remain explanatory.",
            "common_valid_definition": "All six original/current L0/LF/LM records are valid",
            "no_summary_fallback_definition": "Neither own nor donor summary fallback in any of six original/current records",
            "strict_zero_definition": "Invalid original and current reader outputs score zero; direct CF unchanged",
            "main_definition": "All 840 users; invalid reader outputs use frozen CF fallback",
            "restricted_subset_note": "Restricted sensitivities use their own target-domain shares and surviving component members; they estimate different populations.",
            "original_interval_note": "Original contrasts are recomputed under this joint resampling schedule. Small Monte Carlo differences from the frozen original report are possible; the frozen report is not modified.",
        },
        "input_provenance": {
            "prepared": {"path": str(prepared_path), "sha256": sha256_file(prepared_path)},
            "donors": {"path": str(donors_path), "sha256": sha256_file(donors_path)},
            "original_reader_records": original_manifest,
            "current_reader_records": current_manifest,
            "server_reconciliation": {
                "path": str(reconciliation_path), "sha256": reconciliation_sha256,
                "run_id": reconciliation["run_id"],
                "server_log": reconciliation["server_log"],
                "physical_completions": reconciliation["physical_completions"],
                "client_records": reconciliation["client_records"],
            },
            "run_config": {"path": str(run_config_path), "sha256": run_config_sha256},
            "freeze_manifest": {"path": str(freeze_path), "sha256": freeze_sha256},
            "analysis_script_sha256": sha256_file(Path(__file__)),
            "original_evaluator_script_sha256": sha256_file(root / "scripts/analyze_cross_domain_memory_use.py"),
        },
        "format_audit": {"original": record_audit(keys, original),
                         "current": record_audit(keys, current)},
        "primary_result": main_result["comparisons"][primary_name]["ndcg10"],
        "main": main_result,
        "sensitivities": {
            "strict_zero": analyze_subset(keys, prepared, original, current, components, strict_zero=True),
            "common_valid": analyze_subset(common_valid, prepared, original, current, components),
            "no_summary_fallback": analyze_subset(no_summary_fallback, prepared, original, current, components),
        },
        "cf_hit_strata": {
            "interpretation": "Descriptive post-hoc strata; different room for gains/losses, not causal evidence of anchoring",
            "hit": analyze_subset(cf_hits, prepared, original, current, components),
            "miss": analyze_subset(cf_misses, prepared, original, current, components),
        },
        "by_target_domain": {
            domain: analyze_subset(
                [key for key in keys if prepared[key]["target_domain"] == domain],
                prepared, original, current, components,
            )
            for domain in sorted({prepared[key]["target_domain"] for key in keys})
        },
        "per_user": per_user_records(keys, prepared, original, current, components),
    }
    protocol_path = supplement_root / "protocol.json"
    if protocol_path.is_file():
        result["input_provenance"]["supplement_protocol"] = {
            "path": str(protocol_path), "sha256": sha256_file(protocol_path),
        }
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    # Publish a fully written file without an overwrite window.  A killed writer
    # can leave a temporary file, but never a partial analysis.json.
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=experiment_root,
            prefix=".analysis-", suffix=".tmp", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(json.dumps({"output": str(output), "n_users": len(keys),
                      "primary_comparison": primary_name,
                      "primary_result": result["primary_result"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
