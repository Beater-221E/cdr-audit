#!/usr/bin/env python3
"""Offline, completion-gated analysis for the frozen memory revision suite.

This module makes no model/network calls.  Readiness checks do not calculate
ranking metrics; the inferential entry point refuses partial-suite analysis.
The three new primary estimands are E, H, and P (familywise alpha = .05).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/memory_revision_v1"
REPORT = ROOT / "reports/memory_revision_v1"
ORIGINAL = ROOT / "runs/cross_domain_memory_use_v1"
SEED = 20261111
N_BOOT = 10000
PRIMARY_LEVEL = 1.0 - 0.05 / 3.0
CONDITIONS = ("LF_hard5", "LM_hard5", "LDF")
SUCCESS = {"complete", "completed", "passed", "ok", "success", "ready"}


def read_json(path):
    with Path(path).open(encoding="utf-8") as stream:
        return json.load(stream)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                               allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def object_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def records(value):
    if isinstance(value, list):
        return value
    for key in ("rows", "records", "requests", "episodes", "users"):
        if isinstance(value, dict) and isinstance(value.get(key), list):
            return value[key]
    raise ValueError("Expected a list of records or a named record-list container")


def unique_index(rows, key):
    result = {}
    for row in rows:
        identity = str(row[key])
        if identity in result:
            raise ValueError(f"Duplicate {key}: {identity}")
        result[identity] = row
    return result


def marker_passed(path):
    data = read_json(path)
    if not isinstance(data, dict):
        return False
    if data.get("status") in SUCCESS:
        return True
    return data.get("passed") is True or data.get("complete") is True


def metric(ranking, target):
    """One-positive NDCG@10 and HR@10, independently recomputed."""
    try:
        rank = list(ranking)[:10].index(target)
    except ValueError:
        return {"ndcg10": 0.0, "hr10": 0.0}
    return {"ndcg10": 1.0 / math.log2(rank + 2), "hr10": 1.0}


def valid_ranking(ranking, aliases):
    return (isinstance(ranking, list) and len(ranking) == 10
            and len(set(ranking)) == 10 and set(ranking) <= set(aliases))


def reader_ranking(record):
    for key in ("ranking", "parsed_ranking", "ranked_aliases"):
        if isinstance(record.get(key), list):
            return record[key]
    raise ValueError("Reader record has no supported ranking field")


def reader_valid(record):
    if isinstance(record.get("valid"), bool):
        return record["valid"]
    raise ValueError("Reader validity must be an explicit boolean")


def candidate_aliases(episode):
    return [candidate["alias"] for candidate in episode["candidates"]]


def target_alias(episode):
    if "target_alias" in episode:
        return episode["target_alias"]
    target = episode.get("target_item_id", episode.get("target_item"))
    if target is not None:
        matches = [c["alias"] for c in episode["candidates"]
                   if str(c.get("item_id")) == str(target)]
        if len(matches) == 1:
            return matches[0]
    raise ValueError("Episode has no unambiguous target alias")


def cf_ranking(episode):
    if isinstance(episode.get("cf_ranking"), list):
        return episode["cf_ranking"][:10]
    ordered = sorted(episode["candidates"],
                     key=lambda c: (int(c["cf_rank"]), str(c["item_id"])))
    return [c["alias"] for c in ordered[:10]]


def independent_rrf(episode, dense_scores, weight):
    candidates = episode["candidates"]
    aliases = candidate_aliases(episode)
    if set(dense_scores) != set(aliases):
        raise ValueError("Dense scores do not cover exactly the frozen candidates")
    if not all(math.isfinite(float(v)) for v in dense_scores.values()):
        raise ValueError("Nonfinite dense score")
    dense_order = sorted(candidates,
                         key=lambda c: (-float(dense_scores[c["alias"]]),
                                        str(c["item_id"])))
    ranks = {c["alias"]: rank for rank, c in enumerate(dense_order, 1)}
    fused = sorted(candidates, key=lambda c: (
        -((1.0 - weight) / (60.0 + int(c["cf_rank"]))
          + weight / (60.0 + ranks[c["alias"]])), str(c["item_id"])))
    return [c["alias"] for c in fused[:10]]


def check_server_receipt(record, request, physical_cache):
    """Compare stored response, prepared request, and one indexed physical log."""
    receipt = record["server_receipt"]
    if record["server_receipt_hash"] != object_digest(receipt):
        raise ValueError("Physical receipt hash mismatch")
    if record["payload_hash"] != request["prompt_hash"]:
        raise ValueError("Stored payload hash differs from prepared request")
    if object_digest(record["request_payload"]) != request["prompt_hash"]:
        raise ValueError("Stored payload does not hash to the frozen prepared payload")
    if record["request_payload"] != request["payload"]:
        raise ValueError("Stored payload differs from prepared payload")
    expected = {
        "request_id": record["response_id"], "client_call_id": record["request_id"],
        "client_run_id": "memory_revision_v1", "record_type": "physical_completion",
        "requested": record["request_payload"], "returned_content": record["raw_output"],
        "usage": record["usage"], "finish_reason": record["finish_reason"], "status": "ok",
    }
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f"Physical receipt disagrees with record field {key}")
    path = Path(record["physical_server_log"])
    if not path.is_absolute():
        path = ROOT / path
    if str(path) not in physical_cache:
        entries = defaultdict(list)
        calls = defaultdict(list)
        with path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    raise ValueError("Physical server log has an incomplete final line")
                entry = json.loads(line)
                if entry.get("record_type") == "physical_completion":
                    entries[str(entry.get("request_id"))].append((offset, entry))
                    calls[(entry.get("client_run_id"), entry.get("client_call_id"))].append(entry)
        physical_cache[str(path)] = {"by_response": entries, "by_client_call": calls}
    indexed = physical_cache[str(path)]
    matches = indexed["by_response"].get(str(record["response_id"]), [])
    if len(matches) != 1:
        raise ValueError("Physical response id is absent or not unique in server log")
    if len(indexed["by_client_call"].get(("memory_revision_v1", record["request_id"]), [])) != 1:
        raise ValueError("Formal request has absent or duplicate physical completions")
    offset, entry = matches[0]
    if entry != receipt:
        raise ValueError("Stored receipt differs from physical server-log row")
    declared_offset = record.get("physical_server_log_offset", record.get("server_log_offset"))
    if declared_offset is not None and offset < int(declared_offset):
        raise ValueError("Physical response precedes recorded request start offset")
    return str(record["response_id"])


def readiness(run=RUN):
    """Check only completion, identity, and output structure; no effect estimates."""
    run = Path(run)
    failures = []
    required = [
        "prepared/DONE.json", "prepared/preflight.json",
        "encoder/preflight.json", "encoder/technical_result.json",
        "encoder/confirmation/completion.json", "reader/completion.json",
    ]
    marker_states = {}
    for relative in required:
        path = run / relative
        try:
            passed = path.is_file() and marker_passed(path)
        except (OSError, ValueError, TypeError):
            passed = False
        marker_states[relative] = passed
        if not passed:
            failures.append(f"Missing or unsuccessful completion/check: {relative}")
    reader_marker = run / "reader/completion.json"
    if reader_marker.is_file() and read_json(reader_marker).get("server_reconciliation_passed") is not True:
        failures.append("Reader completion does not certify physical server reconciliation")
    requests = []
    request_path = run / "prepared/requests.json"
    if not request_path.is_file():
        failures.append("Missing prepared/requests.json")
    else:
        try:
            requests = records(read_json(request_path))
            unique_index(requests, "request_id")
            counts = Counter(r["condition"] for r in requests)
            if counts != Counter({condition: 840 for condition in CONDITIONS}):
                failures.append(f"Unexpected request counts: {dict(counts)}")
        except (ValueError, KeyError, TypeError) as exc:
            failures.append(f"Invalid request manifest: {exc}")
    verified = Counter()
    physical_cache, response_ids = {}, set()
    for request in requests:
        try:
            path = (run / "reader/records" / request["condition"]
                    / f"{request['request_id']}.json")
            record = read_json(path)
            for key in ("request_id", "condition", "user_id"):
                if str(record[key]) != str(request[key]):
                    raise ValueError(f"Identity mismatch in {key}")
            ranking = reader_ranking(record)
            valid = reader_valid(record)
            if not valid_ranking(ranking, request["candidate_aliases"]):
                raise ValueError("Stored final ranking is not ten valid unique aliases")
            if not valid and ranking != request["fallback_ranking"][:10]:
                raise ValueError("Invalid-output fallback differs from frozen CF")
            if "prompt_hash" in record and record["prompt_hash"] != request["prompt_hash"]:
                raise ValueError("Prompt hash mismatch")
            if "fallback_used" in record and bool(record["fallback_used"]) == valid:
                raise ValueError("Fallback and validity flags disagree")
            response_id = check_server_receipt(record, request, physical_cache)
            if response_id in response_ids:
                raise ValueError("Same physical response reused for multiple formal requests")
            response_ids.add(response_id)
            verified[request["condition"]] += 1
        except (OSError, ValueError, KeyError, TypeError) as exc:
            failures.append(f"Record {request.get('request_id', '?')}: {exc}")
    expected_paths = {str(run / "reader/records" / r["condition"] / f"{r['request_id']}.json")
                      for r in requests}
    actual_paths = {str(p) for p in (run / "reader/records").glob("*/*.json")}
    if actual_paths != expected_paths:
        failures.append(f"Reader record file set mismatch: {len(expected_paths - actual_paths)} missing; "
                        f"{len(actual_paths - expected_paths)} unexpected")
    fusion_path = run / "encoder/fusion_confirmation.json"
    try:
        fusion = records(read_json(fusion_path))
        unique_index(fusion, "user_id")
        if len(fusion) != 840:
            failures.append(f"Expected 840 fusion records, found {len(fusion)}")
        marker_path = run / "encoder/confirmation/completion.json"
        if marker_path.is_file():
            declared = read_json(marker_path).get("fusion_sha256")
            if not declared or declared != sha256(fusion_path):
                failures.append("Encoder completion hash does not match fusion file")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        failures.append(f"Fusion output missing/incomplete: {exc}")
    if not (run / "encoder/competitive_freeze.json").is_file():
        failures.append("Missing frozen development fusion selection")
    return {"schema_version": 1, "checked_at_utc": utc_now(),
            "status": "ready" if not failures else "not_ready",
            "ready_for_full_analysis": not failures,
            "effect_estimates_computed": False,
            "marker_states": marker_states,
            "expected_reader_records": 2520,
            "verified_reader_records_by_condition": dict(verified),
            "failure_count": len(failures), "failures": failures}


def bootstrap_effect(values, rows, mask, level, plans=None):
    """Paired donor-component bootstrap, stratified by target domain.

    A component is sampled as a unit; all retained users in it travel together.
    Sensitivity analyses retain the original component IDs, dropping components
    with no retained user.  The point estimate is the retained user mean.
    """
    import numpy as np
    values = np.asarray(values, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if len(values) != len(rows) or len(mask) != len(rows):
        raise ValueError("Bootstrap rows, mask, and effect vector are misaligned")
    if not np.isfinite(values).all() or not mask.any():
        raise ValueError("Bootstrap received nonfinite effects or an empty subset")
    groups = defaultdict(lambda: defaultdict(list))
    component_domains = defaultdict(set)
    for index, row in enumerate(rows):
        component_domains[str(row["donor_component_id"])].add(row["target_domain"])
        if mask[index]:
            groups[row["target_domain"]][str(row["donor_component_id"])].append(index)
    if any(len(domains) != 1 for domains in component_domains.values()):
        raise ValueError("A donor component crosses target strata; protocol clarification required")
    key = hashlib.sha256(mask.tobytes()).hexdigest()
    if plans is None:
        plans = {}
    if key not in plans:
        rng = np.random.default_rng(SEED)
        strata = []
        for domain in sorted(groups):
            components = groups[domain]
            # Preserve the original prepared-row/component first-occurrence order.
            ordered = list(components.values())
            if len(ordered) < 2:
                raise ValueError("Insufficient retained donor components in a stratum")
            counts = np.empty((N_BOOT, len(ordered)), dtype=np.int16)
            for start in range(0, N_BOOT, 250):
                counts[start:start + 250] = rng.multinomial(
                    len(ordered), np.ones(len(ordered)) / len(ordered),
                    size=min(250, N_BOOT - start))
            if not (counts.sum(axis=1) == len(ordered)).all():
                raise AssertionError("Bootstrap component draw count changed")
            strata.append({"domain": domain, "component_ids": list(components),
                           "indices": ordered, "counts": counts,
                           "n_users": sum(map(len, ordered))})
        plans[key] = {"strata": strata, "n_users": int(mask.sum()),
                      "mask": mask.copy(), "independent_aggregate_max_error": 0.0}
    plan = plans[key]
    replicates = np.zeros(N_BOOT, dtype=float)
    independently_aggregated = np.zeros(N_BOOT, dtype=float)
    for stratum in plan["strata"]:
        ordered = stratum["indices"]
        counts = stratum["counts"]
        sums = np.array([values[indices].sum() for indices in ordered])
        sizes = np.array([len(indices) for indices in ordered])
        domain_weight = stratum["n_users"] / plan["n_users"]
        replicates += domain_weight * (counts @ sums) / (counts @ sizes)
        # Separate scalar component accumulation of the saved common draws.
        # This checks aggregation, not an independently generated RNG sequence.
        alternate_sum = np.zeros(N_BOOT)
        alternate_size = np.zeros(N_BOOT)
        for index, indices in enumerate(ordered):
            component_sum = math.fsum(float(values[i]) for i in indices)
            alternate_sum += counts[:, index] * component_sum
            alternate_size += counts[:, index] * len(indices)
        independently_aggregated += domain_weight * alternate_sum / alternate_size
    error = float(np.max(np.abs(replicates - independently_aggregated)))
    if error > 1e-12:
        raise AssertionError(f"Independent bootstrap aggregation differs: {error}")
    plan["independent_aggregate_max_error"] = max(
        error, plan["independent_aggregate_max_error"])
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(replicates, [tail, 1.0 - tail])
    independently_sorted = sorted(float(v) for v in independently_aggregated)
    independent_limits = []
    for quantile in (tail, 1.0 - tail):
        position = quantile * (N_BOOT - 1)
        left = int(math.floor(position))
        right = min(left + 1, N_BOOT - 1)
        fraction = position - left
        independent_limits.append((1 - fraction) * independently_sorted[left]
                                  + fraction * independently_sorted[right])
    if max(abs(float(low) - independent_limits[0]),
           abs(float(high) - independent_limits[1])) > 1e-12:
        raise AssertionError("Independent percentile interpolation differs")
    return {"estimate": float(values[mask].mean()), "ci_low": float(low),
            "ci_high": float(high), "confidence_level": level,
            "n_users": int(mask.sum()),
            "n_components": sum(len(v) for v in groups.values()),
            "domain_counts": dict(Counter(row["target_domain"] for i, row in enumerate(rows) if mask[i])),
            "bootstrap_plan_key": key,
            "independent_shared_draw_aggregation_max_error": error,
            "independent_percentile_interpolation_checked": True,
            "resamples": N_BOOT, "seed": SEED,
            "material_positive_threshold": 0.01,
            "ci_excludes_material_positive": bool(high < 0.01),
            "ci_excludes_zero": bool(low > 0.0 or high < 0.0)}


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty results table")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def independent_metric(ranking, target):
    # Separate enumerate/sum implementation, used for every actual metric value.
    relevance = [float(alias == target) for alias in ranking[:10]]
    return {"ndcg10": math.fsum(rel / math.log(index + 2, 2)
                               for index, rel in enumerate(relevance)),
            "hr10": float(any(relevance))}


def metric_fixtures():
    aliases = [f"X{i:03d}" for i in range(1, 51)]
    top = aliases[:10]
    assert metric(top, aliases[0]) == {"ndcg10": 1.0, "hr10": 1.0}
    assert abs(metric(top, aliases[9])["ndcg10"] - 1 / math.log2(11)) < 1e-15
    assert metric(top, aliases[10]) == {"ndcg10": 0.0, "hr10": 0.0}
    assert not valid_ranking([aliases[0]] * 10, aliases)
    assert not valid_ranking(top[:9], aliases)
    assert not valid_ranking(top[:9] + ["not-a-candidate"], aliases)
    for target in aliases:
        for name, value in metric(top, target).items():
            assert abs(value - independent_metric(top, target)[name]) < 1e-15
    return {"passed": True, "rank_1_10_11_and_absent": True,
            "duplicate_unknown_and_short_output_rejected": True}


def load_original():
    rows = records(read_json(ORIGINAL / "prepared/confirmation.json"))
    by_user = unique_index(rows, "user_id")
    reader = {}
    for path in sorted((ORIGINAL / "reader/confirmation/readers").glob("*.json")):
        record = read_json(path)
        key = (str(record["user_id"]), record["condition"])
        if key in reader:
            raise ValueError(f"Duplicate original reader record: {key}")
        reader[key] = record
    expected = {(uid, condition) for uid in by_user for condition in ("L0", "LF", "LM", "LD")}
    if len(rows) != 840 or set(reader) != expected:
        raise ValueError("Original population/reader coverage does not match frozen 840 users")
    fusion_path = ORIGINAL / "embeddings/fusion_confirmation.json"
    fusion = unique_index(records(read_json(fusion_path)), "user_id")
    if set(fusion) != set(by_user):
        raise ValueError("Legacy fusion does not cover exactly original users")
    for row in rows:
        uid = str(row["user_id"])
        ref = reader[uid, "LM"]
        row["donor_component_id"] = ref["donor_component_id"]
        row["own_summary_fallback"] = ref["own_summary_fallback"]
        for condition in ("L0", "LF", "LM", "LD"):
            record = reader[uid, condition]
            if (record["request_id"] != row["request_id"]
                    or record["donor_component_id"] != row["donor_component_id"]):
                raise ValueError("Original reader identity/component mismatch")
            if not valid_ranking(reader_ranking(record), candidate_aliases(row)):
                raise ValueError("Invalid stored original final ranking")
            if not reader_valid(record) and reader_ranking(record) != cf_ranking(row):
                raise ValueError("Original invalid-output fallback is not CF")
    if len({r["donor_component_id"] for r in rows}) != 420:
        raise ValueError("Expected the original 420 donor components")
    return rows, reader, fusion


def analyze(run=RUN, report=REPORT):
    import numpy as np
    run, report = Path(run), Path(report)
    state = readiness(run)
    if not state["ready_for_full_analysis"]:
        raise RuntimeError("Entire suite is not complete and checked; refusing effect analysis")
    fixture_result = metric_fixtures()
    rows, old_reader, legacy_fusion = load_original()
    users = [str(r["user_id"]) for r in rows]
    requests = records(read_json(run / "prepared/requests.json"))
    request_by_key = {(str(r["user_id"]), r["condition"]): r for r in requests}
    if set(request_by_key) != {(u, c) for u in users for c in CONDITIONS}:
        raise ValueError("New requests are not the exact frozen original population")
    hard = unique_index(records(read_json(run / "prepared/hard5.json")), "user_id")
    donor_facts = unique_index(records(read_json(run / "prepared/donor_facts.json")), "user_id")
    new_fusion = unique_index(records(read_json(run / "encoder/fusion_confirmation.json")), "user_id")
    if any(set(index) != set(users) for index in (hard, donor_facts, new_fusion)):
        raise ValueError("Prepared/fusion populations do not match original confirmation")
    selection_path = run / "encoder/competitive_freeze.json"
    selection = read_json(selection_path)
    chosen = selection["chosen_lambda"]
    if any(chosen[k] not in [0, .25, .5, .75, 1] for k in ("F", "M")):
        raise ValueError("Competitive lambda is outside the frozen grid")
    new_reader = {(uid, condition): read_json(run / "reader/records" / condition /
                  f"{request_by_key[uid, condition]['request_id']}.json")
                  for uid in users for condition in CONDITIONS}
    rankings, validity = {}, {}
    rrf_checks = 0
    for i, row in enumerate(rows):
        uid = users[i]
        pool = row["candidates"]
        if (len(pool) != 50 or len({c["item_id"] for c in pool}) != 50
                or len(set(candidate_aliases(row))) != 50):
            raise ValueError("Malformed original candidate pool")
        for condition in CONDITIONS:
            request = request_by_key[uid, condition]
            selected_row = hard[uid] if condition.endswith("hard5") else row
            if (request["target_alias"] != target_alias(selected_row)
                    or set(request["candidate_aliases"]) != set(candidate_aliases(selected_row))
                    or request["donor_component_id"] != row["donor_component_id"]):
                raise ValueError("Derived request target/candidate/component mismatch")
            if request["fallback_ranking"][:10] != cf_ranking(selected_row):
                raise ValueError("Derived request uses wrong candidate-pool CF fallback")
        if donor_facts[uid]["candidates"] != row["candidates"]:
            raise ValueError("Donor-facts candidates changed")
        if (hard[uid]["target_item_id"] != row["target_item_id"]
                or len(set(c["item_id"] for c in pool) &
                       set(c["item_id"] for c in hard[uid]["candidates"])) != 45):
            raise ValueError("Hard-five target/pool overlap changed")
        nf, lf = new_fusion[uid], legacy_fusion[uid]
        if nf["source_hashes"] != lf["source_hashes"]:
            raise ValueError("Encoder correction changed source texts")
        for representation in ("F", "M", "D"):
            for weight in (0, .25, .5, .75, 1):
                grid = nf["rankings_by_lambda"][representation]
                key = next((k for k in grid if float(k) == weight), None)
                expected = independent_rrf(row, nf["dense_scores"][representation], weight)
                if key is None or grid[key] != expected:
                    raise ValueError("Independent corrected-encoder RRF mismatch")
                rrf_checks += 1
            if nf["B" + representation] != independent_rrf(row, nf["dense_scores"][representation], .5):
                raise ValueError("Fixed-half fusion differs from independent RRF")
        for representation in ("F", "M"):
            if nf["B" + representation + "_competitive"] != independent_rrf(
                    row, nf["dense_scores"][representation], chosen[representation]):
                raise ValueError("Competitive fusion differs from frozen lambda")
        user_rankings = {"C": cf_ranking(row), "C_hard5": cf_ranking(hard[uid])}
        user_validity = {"C": True, "C_hard5": True}
        for condition in ("L0", "LF", "LM", "LD"):
            user_rankings[condition] = reader_ranking(old_reader[uid, condition])
            user_validity[condition] = reader_valid(old_reader[uid, condition])
        for condition in CONDITIONS:
            user_rankings[condition] = reader_ranking(new_reader[uid, condition])
            user_validity[condition] = reader_valid(new_reader[uid, condition])
        for condition in ("BF", "BM", "BD", "BF_competitive", "BM_competitive"):
            user_rankings[condition + "_end"] = nf[condition]
            user_rankings[condition + "_legacy"] = lf[condition]
            user_validity[condition + "_end"] = True
            user_validity[condition + "_legacy"] = True
        rankings[uid], validity[uid] = user_rankings, user_validity
    methods = list(rankings[users[0]])
    values = {name: {m: np.empty(len(rows)) for m in ("ndcg10", "hr10")}
              for name in methods}
    checked_values = 0
    for i, row in enumerate(rows):
        uid = users[i]
        for method in methods:
            selected_row = hard[uid] if method.endswith("hard5") else row
            ranking = rankings[uid][method]
            if not valid_ranking(ranking, candidate_aliases(selected_row)):
                raise ValueError(f"Invalid final ranking in {method}")
            first = metric(ranking, target_alias(selected_row))
            second = independent_metric(ranking, target_alias(selected_row))
            for name in first:
                if abs(first[name] - second[name]) > 1e-12:
                    raise AssertionError("Independent per-user metric mismatch")
                values[method][name][i] = first[name]
                checked_values += 1
    baseline_report = read_json(ORIGINAL / "analysis/confirmation.json")
    baseline_users = unique_index(baseline_report["per_user"], "user_id")
    baseline_checks = 0
    for i, uid in enumerate(users):
        for method in ("C", "L0", "LF", "LM", "LD", "BF", "BM", "BD"):
            current = method + "_legacy" if method in ("BF", "BM", "BD") else method
            for name in ("ndcg10", "hr10"):
                if abs(values[current][name][i] - baseline_users[uid]["methods"][method]["fallback"][name]) > 1e-12:
                    raise AssertionError("Reused baseline metric differs from original record")
                baseline_checks += 1
    independent_check = {"status": "passed", "passed": True,
        "checked_at_utc": utc_now(), "all_new_conditions_complete_before_analysis": True,
        "metric_values_checked": checked_values, "metric_mismatches": 0,
        "original_per_user_values_verified": baseline_checks,
        "corrected_rrf_grid_rankings_independently_checked": rrf_checks,
        "fixtures": fixture_result,
        "original_global_server_log_reconciliation": "not established by this metric audit"}
    primary_terms = {
        "E": {"BM_end": 1, "BM_legacy": -1},
        "H": {"LM_hard5": 1, "LF_hard5": -1, "LM": -1, "LF": 1},
        "P": {"LF": 1, "LDF": -1},
    }
    secondary_terms = {
        "J_end": {"LM": 1, "L0": -1, "BM_end": -1, "C": 1},
        "I_end": {"LM": 1, "LF": -1, "BM_end": -1, "BF_end": 1},
        "J_legacy_recomputed": {"LM": 1, "L0": -1, "BM_legacy": -1, "C": 1},
        "I_legacy_recomputed": {"LM": 1, "LF": -1, "BM_legacy": -1, "BF_legacy": 1},
        "BF_end-C": {"BF_end": 1, "C": -1},
        "BM_end-C": {"BM_end": 1, "C": -1},
        "BM_end-BF_end": {"BM_end": 1, "BF_end": -1},
        "BM_end-BD_end": {"BM_end": 1, "BD_end": -1},
        "BF_competitive_end-C": {"BF_competitive_end": 1, "C": -1},
        "BM_competitive_end-C": {"BM_competitive_end": 1, "C": -1},
        "LM_hard5-LF_hard5": {"LM_hard5": 1, "LF_hard5": -1},
        "LM_hard5-C_hard5": {"LM_hard5": 1, "C_hard5": -1},
        "LF_hard5-C_hard5": {"LF_hard5": 1, "C_hard5": -1},
        "LDF-L0": {"LDF": 1, "L0": -1}, "LF-L0": {"LF": 1, "L0": -1},
        "LM-LF": {"LM": 1, "LF": -1}, "LM-LD": {"LM": 1, "LD": -1},
        "D_personal": {"LF": 1, "LDF": -1, "LM": -1, "LD": 1},
    }
    full = np.ones(len(rows), dtype=bool)
    no_own_fallback = np.array([not row["own_summary_fallback"] for row in rows])
    valid_arrays = {method: np.array([validity[u][method] for u in users]) for method in methods}
    plans, effects = {}, []

    def estimate(name, terms, metric_name, mask, policy, role, level, stratum="all"):
        vector = np.zeros(len(rows))
        for method, coefficient in terms.items():
            arm = values[method][metric_name]
            if policy == "strict_zero":
                arm = np.where(valid_arrays[method], arm, 0.0)
            vector += coefficient * arm
        result = bootstrap_effect(vector, rows, mask, level, plans)
        if metric_name != "ndcg10":
            result.pop("material_positive_threshold")
            result.pop("ci_excludes_material_positive")
        result.update({"contrast": name, "terms": terms, "metric": metric_name,
                       "policy": policy, "role": role, "stratum": stratum})
        effects.append(result)

    for name, terms in primary_terms.items():
        estimate(name, terms, "ndcg10", full, "cf_fallback", "revision_primary", PRIMARY_LEVEL)
        if name in ("E", "H"):
            estimate(name, terms, "ndcg10", no_own_fallback, "no_own_summary_fallback",
                     "primary_sensitivity", PRIMARY_LEVEL)
        if name in ("H", "P"):
            estimate(name, terms, "ndcg10", full, "strict_zero", "primary_sensitivity", PRIMARY_LEVEL)
            common = np.logical_and.reduce([valid_arrays[m] for m in terms])
            estimate(name, terms, "ndcg10", common, "common_valid", "primary_sensitivity", PRIMARY_LEVEL)
        estimate(name, terms, "hr10", full, "cf_fallback", "explanatory", .95)
    for name, terms in secondary_terms.items():
        for metric_name in ("ndcg10", "hr10"):
            estimate(name, terms, metric_name, full, "cf_fallback", "explanatory", .95)
    strata = {"target_domain=" + d: np.array([r["target_domain"] == d for r in rows])
              for d in sorted({r["target_domain"] for r in rows})}
    strata.update({"original_CF_hit": values["C"]["hr10"] > 0,
                   "original_CF_miss": values["C"]["hr10"] == 0,
                   "hard5_CF_hit": values["C_hard5"]["hr10"] > 0,
                   "hard5_CF_miss": values["C_hard5"]["hr10"] == 0})
    for stratum, mask in strata.items():
        for name, terms in {**primary_terms,
                            "LM_hard5-LF_hard5": secondary_terms["LM_hard5-LF_hard5"],
                            "D_personal": secondary_terms["D_personal"]}.items():
            if mask.any():
                estimate(name, terms, "ndcg10", mask, "cf_fallback", "exploratory_stratum", .95, stratum)
    means = [{"condition": method, "n_users": len(rows),
              "ndcg10": float(values[method]["ndcg10"].mean()),
              "hr10": float(values[method]["hr10"].mean()),
              "invalid_outputs": int((~valid_arrays[method]).sum())} for method in methods]
    transitions = []
    for first, second in (("LM_hard5", "LF_hard5"), ("LF", "LDF"),
                          ("LM", "LF"), ("BM_end", "BM_legacy")):
        delta = values[first]["ndcg10"] - values[second]["ndcg10"]
        a, b = values[first]["hr10"], values[second]["hr10"]
        transitions.append({"first": first, "second": second,
            "ndcg_improved": int((delta > 0).sum()), "ndcg_worsened": int((delta < 0).sum()),
            "ndcg_unchanged": int((delta == 0).sum()),
            "mean_improvement_when_positive": float(delta[delta > 0].mean()) if (delta > 0).any() else None,
            "mean_decline_when_negative": float(delta[delta < 0].mean()) if (delta < 0).any() else None,
            "hits_gained": int(((a > 0) & (b == 0)).sum()),
            "hits_lost": int(((a == 0) & (b > 0)).sum())})
    report.mkdir(parents=True, exist_ok=True)
    bootstrap_manifest = []
    for key, plan in plans.items():
        path = report / "bootstrap" / f"{key}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, mask=plan["mask"], **{
            f"counts_{i}": stratum["counts"] for i, stratum in enumerate(plan["strata"])})
        bootstrap_manifest.append({"key": key, "path": str(path.relative_to(report)),
            "sha256": sha256(path), "n_users": plan["n_users"],
            "strata": [{k: v for k, v in s.items() if k != "counts"} for s in plan["strata"]],
            "independent_aggregate_max_error": plan["independent_aggregate_max_error"]})
    independent_check["bootstrap_structure_checked"] = True
    independent_check["bootstrap_independent_shared_draw_aggregation"] = True
    independent_check["bootstrap_independent_rng_implementation"] = False
    dump_json(report / "INDEPENDENT_CHECK.json", independent_check)
    input_paths = [ORIGINAL / "prepared/confirmation.json", ORIGINAL / "embeddings/fusion_confirmation.json",
                   ORIGINAL / "analysis/confirmation.json", run / "prepared/requests.json",
                   run / "encoder/fusion_confirmation.json", selection_path, run / "protocol.json"]
    result = {"schema": "memory-revision-analysis-v1", "status": "complete", "created_utc": utc_now(),
        "model_calls": 0, "n_users": len(rows), "n_components": 420,
        "primary_family": {"names": ["E", "H", "P"], "confidence_level": PRIMARY_LEVEL,
                           "family_alpha": .05, "method": "Bonferroni percentile bootstrap"},
        "original_primary_unchanged": "J; original stored interval retained in original analysis artifact",
        "means": means, "effects": effects, "transitions": transitions,
        "bootstrap": {"replicates": N_BOOT, "seed": SEED,
                      "unit": "paired original donor components within target domain",
                      "stratum_weights": "actual retained user proportions fixed within each subset",
                      "draws_shared_across_related_conditions": True, "plans": bootstrap_manifest},
        "inputs": {str(p.relative_to(ROOT)): sha256(p) for p in input_paths},
        "analysis_script_sha256": sha256(__file__), "independent_check": independent_check,
        "limits": ["Conditional positive-injected candidate ranking, not natural retrieval.",
                   "Uncertain intervals do not establish equivalence or absence of information.",
                   "Own-minus-donor may reflect donor interference; also inspect source-minus-no-source.",
                   "D_personal and all domain/CF strata are explanatory, not additional primary tests.",
                   "Historical original global server-log reconciliation remains incomplete."]}
    dump_json(report / "analysis.json", result)
    write_csv(report / "means.csv", means)
    write_csv(report / "effects.csv", [{k: json.dumps(v, sort_keys=True) if isinstance(v, dict) else v
                                      for k, v in effect.items()} for effect in effects])
    write_csv(report / "hit_transitions.csv", transitions)
    per_user = [{"user_id": uid, "target_domain": rows[i]["target_domain"],
                 "donor_component_id": rows[i]["donor_component_id"],
                 "own_summary_fallback": rows[i]["own_summary_fallback"],
                 **{f"{method}_{name}": float(values[method][name][i])
                    for method in methods for name in ("ndcg10", "hr10")},
                 **{f"{method}_valid": bool(valid_arrays[method][i]) for method in methods}}
                for i, uid in enumerate(users)]
    write_csv(report / "per_user.csv", per_user)
    return {"status": "complete", "users": len(rows), "components": 420,
            "primary_family_size": 3, "model_calls": 0, "report": str(report / "analysis.json")}


def historical_audit(report=REPORT):
    """Repackage only already-completed historical evidence; no new outcomes."""
    report = Path(report)
    report.mkdir(parents=True, exist_ok=True)
    stage_rows, sources = [], {}
    historical_roots = [ORIGINAL, ROOT / "runs/memory_boundary_supplement_v1",
                        ROOT / "runs/memory_horizontal_v1"]
    all_call_ids = Counter()
    for base in historical_roots:
        directories = sorted({p for name in ("writers", "readers")
                              for p in base.rglob(name) if p.is_dir()})
        for directory in directories:
            stage_records = []
            files = sorted(directory.glob("*.json"))
            provenance = hashlib.sha256()
            for path in files:
                record = read_json(path)
                if not isinstance(record, dict) or "raw_output" not in record:
                    continue
                stage_records.append(record)
                provenance.update(f"{path.name}\t{sha256(path)}\n".encode())
                if record.get("call_id"):
                    all_call_ids[str(record["call_id"])] += 1
            if not stage_records:
                continue
            row = {"records_directory": str(directory.relative_to(ROOT)),
                   "stage": directory.name, "record_count": len(stage_records),
                   "unique_call_ids": len({r["call_id"] for r in stage_records if r.get("call_id")}),
                   "records_without_call_id": sum(not r.get("call_id") for r in stage_records),
                   "invalid_outputs": sum(r.get("valid") is False for r in stage_records),
                   "fallback_outputs": sum(r.get("fallback_used") is True for r in stage_records),
                   "condition_counts": dict(Counter(r.get("condition", "writer") for r in stage_records)),
                   "models": sorted({r.get("model", "unknown") for r in stage_records}),
                   "record_files_manifest_sha256": provenance.hexdigest(),
                   "physical_execution_count": None,
                   "count_scope": "stored record files; not a global physical-call reconstruction"}
            stage_rows.append(row)
    horizontal_path = ROOT / "reports/memory_horizontal_v1/INDEPENDENT_METRIC_CHECK.json"
    horizontal = read_json(horizontal_path)
    reconciled = []
    for experiment, payload in horizontal["experiments"].items():
        for stage in ("writer", "reader"):
            data = payload[stage]
            reconciled.append({"experiment": experiment, "stage": stage,
                               "stored_records": data["records"],
                               "physical_completions": data["server"]["physical_completions"],
                               "server_reconciliation_passed": data["server"]["passed"],
                               "source": str(horizontal_path.relative_to(ROOT))})
    physical_total = sum(r["physical_completions"] for r in reconciled)
    if physical_total != 3168 or horizontal["metric_values_checked"] != 11376:
        raise ValueError("Historical published audit accounting changed; investigate before reporting")
    source_paths = [horizontal_path,
        ROOT / "reports/memory_boundary_supplement_v1/independent_completed_audit.json",
        ROOT / "reports/cross_domain_memory_use_v1/independent_metric_check.json",
        ROOT / "reports/cross_domain_memory_use_v1/claim_assessment.json"]
    for path in source_paths:
        if path.exists():
            sources[str(path.relative_to(ROOT))] = sha256(path)
    ledger = {"schema": "memory-revision-historical-ledger-v1", "created_utc": utc_now(),
        "model_calls": 0, "stored_record_stages": stage_rows,
        "call_id_occurrences_across_directories": sum(all_call_ids.values()),
        "unique_stored_call_ids": len(all_call_ids),
        "call_ids_repeated_across_directories": sum(n > 1 for n in all_call_ids.values()),
        "horizontal_physically_reconciled_subset": reconciled,
        "horizontal_subset_physical_completions": physical_total,
        "original_confirmation_expected_unique_calls": {"writer": 840, "reader": 3360, "total": 4200},
        "historical_metric_audit": {
            "metric_values_checked": horizontal["metric_values_checked"],
            "metric_mismatches": horizontal["metric_mismatches"],
            "unit": "one scalar metric for one user and one evaluated condition; not a model call or unique user",
            "reused_original_reader_records": horizontal["reused_original"]["reader_records"],
            "reused_original_writer_records": horizontal["reused_original"]["writer_records"],
            "original_global_server_logs_independently_reconciled":
                horizontal["reused_original"]["original_global_server_logs_independently_reconciled"],
            "source_bootstrap_limitation": horizontal["bootstrap_note"]},
        "sources": sources,
        "limitations": ["The 3,168 figure covers only alternate-writer and new-domain writer/reader stages.",
                        "Stored records do not establish the number of all retries, aborted or unassigned physical calls.",
                        "No new call substitutes for missing historical evidence.",
                        "Unreconciled original global server records remain partial."]}
    dump_json(report / "historical_call_ledger.json", ledger)
    write_csv(report / "historical_record_stages.csv", [{k: json.dumps(v, sort_keys=True)
              if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in stage_rows])
    write_csv(report / "historical_reconciled_call_subset.csv", reconciled)
    ai_base = ROOT / "reports/memory_boundary_supplement_v1/ai_review"
    protocol = read_json(ai_base / "AI_REVIEW_PROTOCOL.json")
    validation = read_json(ai_base / "VALIDATION.json")
    if validation.get("passed") is not True:
        raise ValueError("Historical AI-review validation has not passed")
    a = unique_index(records(read_json(ai_base / "reviewer_A.json")), "review_id")
    b = unique_index(records(read_json(ai_base / "reviewer_B.json")), "review_id")
    if set(a) != set(b) or len(a) != 95:
        raise ValueError("Expected two complete historical reviews of the same 95 cases")
    labels = ("unsupported_claim", "factual_contradiction", "omitted_product_or_brand",
              "omitted_model_or_specification", "omitted_rating", "omitted_date")
    categories = ("0", "1", "U")
    tables, ai_stats, examples = [], [], []
    for label in labels:
        matrix = {left: {right: 0 for right in categories} for left in categories}
        for identity in a:
            left, right = str(a[identity][label]), str(b[identity][label])
            if left not in categories or right not in categories:
                raise ValueError("AI label must be 0/1/U; no silent recoding")
            matrix[left][right] += 1
        n = len(a)
        agree = sum(matrix[c][c] for c in categories)
        marg_a = {c: sum(matrix[c].values()) for c in categories}
        marg_b = {c: sum(matrix[left][c] for left in categories) for c in categories}
        expected = sum(marg_a[c] * marg_b[c] for c in categories) / n ** 2
        kappa = (agree / n - expected) / (1 - expected) if expected < 1 else None
        ai_stats.append({"label": label, "n_cases": n, "agreement_count": agree,
                         "agreement_fraction": agree / n, "disagreement_count": n - agree,
                         "both_clear_present": matrix["1"]["1"],
                         "reviewer_A_uncertain_fraction": marg_a["U"] / n,
                         "reviewer_B_uncertain_fraction": marg_b["U"] / n,
                         "kappa_U_as_third_category": kappa})
        for left in categories:
            for right in categories:
                tables.append({"label": label, "reviewer_A": left, "reviewer_B": right,
                               "count": matrix[left][right]})
        # Fixed hash selection over cases with a reported finding of this type;
        # the selection never uses recommendation outcomes or agreement.
        candidates = [identity for identity in a if any(f.get("type") == label
                      for f in a[identity].get("findings", []) + b[identity].get("findings", []))]
        ordered = sorted(candidates, key=lambda identity: hashlib.sha256(
            json.dumps([SEED, "revision_ai_example", identity, label], separators=(",", ":")).encode()).hexdigest())
        for identity in ordered[:2]:
            examples.append({"label": label, "review_id": identity,
                "reviewer_A_label": a[identity][label], "reviewer_B_label": b[identity][label],
                "reviewer_A_findings": [f for f in a[identity].get("findings", []) if f.get("type") == label],
                "reviewer_B_findings": [f for f in b[identity].get("findings", []) if f.get("type") == label]})
    original_summary = read_json(ai_base / "summary.json")
    for stats in ai_stats:
        old = original_summary["agreement"][stats["label"]]
        if old["same_label"] != stats["agreement_count"] or old["both_clear_present"] != stats["both_clear_present"]:
            raise AssertionError("Recomputed AI agreement differs from retained labels")
    ai_report = {"schema": "memory-revision-ai-review-report-v1", "created_utc": utc_now(),
        "model_calls": 0, "n_cases": 95, "reviewers": 2, "human_annotation": False,
        "reviewer_model_and_version": "not recorded in the retained review files; not inferred",
        "labels": ai_stats, "cross_tabulation": tables,
        "sample_interpretation": protocol["sample_interpretation"],
        "sampling_and_outcome_strata_source": "retained AI summary; outcomes joined after both reviews",
        "outcome_strata_descriptive_only": original_summary["outcome_strata_descriptive_only"],
        "blinding": protocol["blinding"], "discarded_attempt": protocol.get("discarded_attempt"),
        "fixed_hash_examples": examples,
        "limits": original_summary["limits"] + [
            "U is a third category for kappa; imbalanced label prevalence affects kappa.",
            "Agreement is not accuracy, human validation, or evidence for a causal ranking mechanism."],
        "sources": {str((ai_base / name).relative_to(ROOT)): sha256(ai_base / name) for name in
                    ("AI_REVIEW_PROTOCOL.json", "reviewer_A.json", "reviewer_B.json", "VALIDATION.json", "summary.json")}}
    dump_json(report / "ai_review_report.json", ai_report)
    write_csv(report / "ai_review_3x3_tables.csv", tables)
    write_csv(report / "ai_review_agreement.csv", ai_stats)
    dump_json(report / "ai_review_fixed_examples.json", examples)
    return {"status": "complete", "model_calls": 0,
            "historical_stage_directories": len(stage_rows), "AI_cases": 95,
            "new_confirmation_outcomes_read": False,
            "original_global_server_reconciliation": "partial"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-ready", action="store_true")
    action.add_argument("--analyze", action="store_true")
    action.add_argument("--historical-audit", action="store_true")
    action.add_argument("--self-test", action="store_true")
    parser.add_argument("--run-root", type=Path, default=RUN)
    parser.add_argument("--report-root", type=Path, default=REPORT)
    args = parser.parse_args()
    try:
        if args.check_ready:
            result = readiness(args.run_root)
            dump_json(args.report_root / "readiness.json", result)
            # The complete failure list is in the artifact; keep status output compact.
            print(json.dumps({k: v for k, v in result.items() if k != "failures"}, indent=2))
            return 0 if result["ready_for_full_analysis"] else 2
        if args.historical_audit:
            result = historical_audit(args.report_root)
        elif args.self_test:
            result = self_test()
        else:
            result = analyze(args.run_root, args.report_root)
        print(json.dumps(result, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error_type": type(exc).__name__,
                          "error": str(exc), "model_calls": 0}), file=sys.stderr)
        return 1


def self_test():
    import copy
    import tempfile
    import numpy as np
    fixtures = metric_fixtures()
    rows = [{"target_domain": domain, "donor_component_id": f"{domain}-{i // 2}"}
            for domain in ("A", "B") for i in range(6)]
    vector = np.arange(12, dtype=float) / 100
    plans = {}
    first = bootstrap_effect(vector, rows, np.ones(12, bool), PRIMARY_LEVEL, plans)
    second = bootstrap_effect(2 * vector, rows, np.ones(12, bool), PRIMARY_LEVEL, plans)
    assert first["bootstrap_plan_key"] == second["bootstrap_plan_key"]
    assert abs(second["ci_low"] - 2 * first["ci_low"]) < 1e-12
    assert abs(second["ci_high"] - 2 * first["ci_high"]) < 1e-12
    mask = np.ones(12, bool)
    mask[0] = False  # Keep its donor partner in the same original component.
    subset = bootstrap_effect(vector, rows, mask, PRIMARY_LEVEL, plans)
    assert subset["n_components"] == 6 and subset["n_users"] == 11
    assert subset["domain_counts"] == {"A": 5, "B": 6}
    assert math.isclose(first["estimate"], .055)
    pool = [{"alias": f"X{i:03d}", "item_id": f"item-{i:03d}", "cf_rank": i}
            for i in range(1, 51)]
    episode = {"candidates": pool}
    dense = {c["alias"]: float(c["cf_rank"]) for c in pool}
    assert independent_rrf(episode, dense, 0) == [c["alias"] for c in pool[:10]]
    assert independent_rrf(episode, dense, 1) == [c["alias"] for c in reversed(pool[-10:])]
    tied = {c["alias"]: 0.0 for c in pool}
    assert independent_rrf(episode, tied, .5) == [c["alias"] for c in pool[:10]]
    with tempfile.TemporaryDirectory(prefix="memory_revision_receipt_fixture_") as temp:
        path = Path(temp) / "physical.jsonl"
        payload = {"model": "fixture-only-no-model-call", "messages": []}
        output = json.dumps({"ranking": [c["alias"] for c in pool[:10]]})
        receipt = {"request_id": "fixture-response", "client_call_id": "fixture-request",
                   "client_run_id": "memory_revision_v1", "record_type": "physical_completion",
                   "requested": payload, "returned_content": output, "usage": {},
                   "finish_reason": "stop", "status": "ok", "effective": {},
                   "generated_token_ids": [], "raw_generated_text": output}
        record = {"server_receipt": receipt, "server_receipt_hash": object_digest(receipt),
                  "request_id": "fixture-request", "response_id": "fixture-response",
                  "payload_hash": object_digest(payload), "request_payload": payload,
                  "raw_output": output, "usage": {}, "finish_reason": "stop",
                  "physical_server_log": str(path), "physical_server_log_offset": 0}
        request = {"prompt_hash": object_digest(payload), "payload": payload}

        def fixture_log(entries):
            path.write_text("".join(json.dumps(e) + "\n" for e in entries))

        def must_reject(candidate):
            try:
                check_server_receipt(candidate, request, {})
            except ValueError:
                return
            raise AssertionError("A corrupted physical receipt fixture was accepted")

        fixture_log([receipt])
        assert check_server_receipt(record, request, {}) == "fixture-response"
        bad = copy.deepcopy(record)
        bad["payload_hash"] = "wrong"
        must_reject(bad)
        fixture_log([receipt, receipt])
        must_reject(record)
        extra = copy.deepcopy(receipt)
        extra["request_id"] = "second-physical-response-for-same-request"
        fixture_log([receipt, extra])
        must_reject(record)
        changed = copy.deepcopy(receipt)
        changed["effective"] = {"tampered": True}
        fixture_log([changed])
        must_reject(record)
    return {"status": "passed", "model_calls": 0, "metric_fixtures": fixtures,
            "common_draw_linear_contrasts": True,
            "retained_donor_partner_is_not_reclustered": True,
            "independent_bootstrap_aggregation": True,
            "rrf_lambda_boundaries_and_tie_break": True,
            "physical_receipt_positive_and_negative_fixtures": True}


if __name__ == "__main__":
    raise SystemExit(main())
