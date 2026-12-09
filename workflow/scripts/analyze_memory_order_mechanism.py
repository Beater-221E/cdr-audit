#!/usr/bin/env python3
"""Completion-gated, offline analysis of the frozen candidate-order experiment.

No inference or network calls.  The only primary test is the IO HR interaction
(M_hash-F_hash)-(M_cf-F_cf).  Other effects, CV, and the cohort interaction are
explanatory; sensitivity analyses do not redefine the primary population.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "memory_order_mechanism_v1"
SEED = 20261111
N_BOOT = 10000
LEVEL = .95
MARGIN = .01
COHORTS = ("IO", "CV")
EXPECTED = {"IO": 840, "CV": 372}
CONDITIONS = ("C", "LF_cf", "LM_cf", "LF_hash", "LM_hash")
READER_CONDITIONS = CONDITIONS[1:]
METRICS = ("hr10", "ndcg10")
POLICIES = ("cf_fallback", "strict_zero", "common_valid", "no_summary_fallback")
SUCCESS = {"passed", "ready", "complete", "completed", "ok", "success"}
CONTRASTS = {
    "order_interaction": {"LM_hash": 1, "LF_hash": -1, "LM_cf": -1, "LF_cf": 1},
    "summary_minus_facts_hash": {"LM_hash": 1, "LF_hash": -1},
    "summary_minus_facts_cf": {"LM_cf": 1, "LF_cf": -1},
    "summary_order_change": {"LM_hash": 1, "LM_cf": -1},
    "facts_order_change": {"LF_hash": 1, "LF_cf": -1},
    "summary_hash_minus_cf_ranker": {"LM_hash": 1, "C": -1},
    "facts_hash_minus_cf_ranker": {"LF_hash": 1, "C": -1},
}


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refusing to write an empty result table")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def record_list(value):
    if isinstance(value, list):
        return value
    for key in ("episodes", "requests", "rows", "records"):
        if isinstance(value, dict) and isinstance(value.get(key), list):
            return value[key]
    raise ValueError("Expected record list")


def passed(value):
    return (value.get("status") in SUCCESS or value.get("passed") is True
            or value.get("complete") is True)


def aliases(episode):
    return [candidate["alias"] for candidate in episode["candidates"]]


def target_alias(episode):
    if "target_alias" in episode:
        return episode["target_alias"]
    target = str(episode["target_item_id"])
    matches = [c["alias"] for c in episode["candidates"] if str(c["item_id"]) == target]
    if len(matches) != 1:
        raise ValueError("Target does not occur exactly once in candidate pool")
    return matches[0]


def cf_ranking(episode):
    expected = [c["alias"] for c in sorted(episode["candidates"],
                key=lambda c: (int(c["cf_rank"]), str(c["item_id"])))[:10]]
    if "cf_ranking" in episode and episode["cf_ranking"][:10] != expected:
        raise ValueError("Prepared CF ranking disagrees with candidate CF ranks")
    return expected


def valid_ranking(ranking, allowed):
    return (isinstance(ranking, list) and len(ranking) == 10
            and len(set(ranking)) == 10 and set(ranking) <= set(allowed))


def metric(ranking, target):
    try:
        rank = ranking[:10].index(target) + 1
    except ValueError:
        return {"hr10": 0., "ndcg10": 0.}
    return {"hr10": 1., "ndcg10": 1. / math.log2(rank + 1)}


def independent_metric(ranking, target):
    relevance = [int(alias == target) for alias in ranking[:10]]
    return {"hr10": float(sum(relevance) > 0),
            "ndcg10": math.fsum(value / (math.log(index + 2) / math.log(2))
                                for index, value in enumerate(relevance))}


def verify_order_only(baseline_payload, new_payload, expected_old_order, expected_new_order):
    """Independent construct check: all payload values except list order agree."""
    old_outer = {key: value for key, value in baseline_payload.items() if key != "messages"}
    new_outer = {key: value for key, value in new_payload.items() if key != "messages"}
    if old_outer != new_outer:
        raise ValueError("Order intervention changed decoding/model payload fields")
    old_messages, new_messages = baseline_payload["messages"], new_payload["messages"]
    if len(old_messages) != len(new_messages):
        raise ValueError("Order intervention changed message count")
    candidate_messages = 0
    for old, new in zip(old_messages, new_messages):
        if old.get("role") != "user":
            if old != new:
                raise ValueError("Order intervention changed non-user message")
            continue
        if {k: v for k, v in old.items() if k != "content"} != {
                k: v for k, v in new.items() if k != "content"}:
            raise ValueError("Order intervention changed user-message attributes")
        old_content, new_content = json.loads(old["content"]), json.loads(new["content"])
        old_candidates, new_candidates = old_content.pop("candidates"), new_content.pop("candidates")
        if old_content != new_content:
            raise ValueError("Order intervention changed source evidence or target-domain input")
        if sorted(old_candidates, key=lambda c: c["alias"]) != sorted(new_candidates, key=lambda c: c["alias"]):
            raise ValueError("Order intervention changed candidate attributes/CF scores/ranks")
        if [c["alias"] for c in old_candidates] != expected_old_order:
            raise ValueError("Baseline candidate order differs from frozen CF candidate sequence")
        if [c["alias"] for c in new_candidates] != expected_new_order:
            raise ValueError("New candidate order differs from frozen hash sequence")
        candidate_messages += 1
    if candidate_messages != 1:
        raise ValueError("Expected exactly one user candidate message")


def physical_index(paths):
    """Index this run only; do not retain unrelated historical payloads."""
    result = {}
    needle = RUN_ID.encode()
    for path in sorted(paths):
        by_call = defaultdict(list)
        with resolve(path).open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if needle not in line:
                    continue
                if not line.endswith(b"\n"):
                    raise ValueError("Incomplete physical log line for this run")
                entry = json.loads(line)
                if (entry.get("record_type") == "physical_completion"
                        and entry.get("client_run_id") == RUN_ID):
                    by_call[str(entry.get("client_call_id"))].append((offset, entry))
        result[path] = by_call
    return result


def reconcile(record, request, index):
    for key in ("request_id", "condition", "user_id", "cohort", "episode_key"):
        if str(record.get(key)) != str(request.get(key)):
            raise ValueError(f"Record/request identity mismatch: {key}")
    if record.get("formal") is not True:
        raise ValueError("Formal result not marked formal")
    payload = request["payload"]
    if object_hash(payload) != request["prompt_hash"]:
        raise ValueError("Prepared payload hash mismatch")
    if (record.get("payload_hash") != request["prompt_hash"]
            or record.get("request_payload") != payload):
        raise ValueError("Result payload differs from prepared request")
    receipt = record["server_receipt"]
    if record.get("server_receipt_hash") != object_hash(receipt):
        raise ValueError("Physical receipt hash mismatch")
    expected = {
        "request_id": record["response_id"], "client_call_id": request["request_id"],
        "client_run_id": RUN_ID, "record_type": "physical_completion", "status": "ok",
        "requested": payload, "returned_content": record["raw_output"],
        "usage": record["usage"], "finish_reason": record["finish_reason"],
    }
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise ValueError(f"Physical receipt differs at {key}")
    matches = index[record["physical_server_log"]].get(request["request_id"], [])
    if len(matches) != 1:
        raise ValueError("Formal call absent or duplicated in physical server log")
    offset, entry = matches[0]
    if entry != receipt:
        raise ValueError("Copied receipt differs from physical log")
    lower_bound = record.get("physical_log_offset", record.get("physical_server_log_offset"))
    if lower_bound is not None and offset < int(lower_bound):
        raise ValueError("Physical completion precedes request-start log offset")
    return record["response_id"]


def readiness(run):
    """No effect calculation, even when only part of the suite exists."""
    run = Path(run)
    failures, verified, provenance = [], Counter(), {}
    request_rows, episode_rows, loaded = [], [], {}
    for name in ("protocol.json", "FREEZE.json", "inputs.json",
                 "prepared/episodes.json", "prepared/requests.json",
                 "prepared/preflight.json", "technical/result.json", "reader/DONE.json"):
        path = run / name
        if not path.is_file():
            failures.append(f"Missing {name}")
        else:
            provenance[str(path.relative_to(ROOT))] = file_hash(path)
    if failures:
        return {"status": "not_ready", "ready_for_full_analysis": False,
                "effect_estimates_computed": False, "failures": failures,
                "checked_at_utc": now()}
    try:
        freeze = read_json(run / "FREEZE.json")
        if freeze.get("formal_reader_budget") != 2424:
            raise ValueError("Frozen formal budget is not 2424")
        for field in ("source_sha256", "metadata_sha256"):
            for name, digest in freeze[field].items():
                if file_hash(resolve(name)) != digest:
                    raise ValueError(f"Frozen {field} changed: {name}")
        for name, digest in read_json(run / "inputs.json")["files"].items():
            if file_hash(resolve(name)) != digest:
                raise ValueError(f"Frozen source input changed: {name}")
        if not passed(read_json(run / "prepared/preflight.json")):
            raise ValueError("Prepared preflight did not pass")
        technical = read_json(run / "technical/result.json")
        if not passed(technical):
            raise ValueError("Technical replay gate did not pass")
        if (technical.get("n_calls") != 6 or len(technical.get("checks", [])) != 6
                or technical.get("freeze_sha256") != file_hash(run / "FREEZE.json")):
            raise ValueError("Technical replay count/freeze mismatch")
        for check in technical["checks"]:
            expected_fields = {"raw_output", "ranking", "usage", "finish_reason",
                               "server_identity", "valid", "response_model"}
            if (set(check.get("equal", {})) != expected_fields
                    or not all(value is True for value in check["equal"].values())):
                raise ValueError("Technical replay did not reproduce every required baseline field")
        done = read_json(run / "reader/DONE.json")
        if not passed(done) or done.get("n_calls") != 2424:
            raise ValueError("Reader suite is not complete")
        if done.get("all_records_reconciled_in_runner") is not True:
            raise ValueError("Runner has not reconciled all formal physical calls")
        if done.get("freeze_sha256") != file_hash(run / "FREEZE.json"):
            raise ValueError("Reader completion uses another freeze")
        episode_rows = record_list(read_json(run / "prepared/episodes.json"))
        request_rows = record_list(read_json(run / "prepared/requests.json"))
        if Counter(x["cohort"] for x in episode_rows) != Counter(EXPECTED):
            raise ValueError("Unexpected episode cohort counts")
        expected_counts = Counter({(cohort, condition): count for cohort, count in EXPECTED.items()
                                   for condition in ("LF_hash", "LM_hash")})
        if Counter((x["cohort"], x["condition"]) for x in request_rows) != expected_counts:
            raise ValueError("Unexpected request cohort/condition counts")
        if len({x["request_id"] for x in request_rows}) != len(request_rows):
            raise ValueError("Duplicate request IDs")
        episode_ids = {(e["cohort"], e["episode_key"]) for e in episode_rows}
        if len(episode_ids) != len(episode_rows):
            raise ValueError("Duplicate cohort/episode key")
        request_keys = {(q["cohort"], q["episode_key"], q["condition"]) for q in request_rows}
        expected_keys = {(cohort, key, condition) for cohort, key in episode_ids
                         for condition in ("LF_hash", "LM_hash")}
        if request_keys != expected_keys or len(request_keys) != len(request_rows):
            raise ValueError("Requests do not cover every episode exactly twice")
        users = {cohort: {e["user_id"] for e in episode_rows if e["cohort"] == cohort}
                 for cohort in COHORTS}
        if any(len(users[c]) != EXPECTED[c] for c in COHORTS):
            raise ValueError("Repeated user within a cohort")
        if users["IO"] & users["CV"]:
            raise ValueError("Shared cross-cohort users invalidate frozen independent-cohort bootstrap")
        expected_paths = {run / "reader/records" / q["condition"] / f"{q['request_id']}.json"
                          for q in request_rows}
        actual_paths = set((run / "reader/records").glob("*/*.json"))
        if actual_paths != expected_paths:
            raise ValueError(f"Record set mismatch: {len(expected_paths-actual_paths)} missing; "
                             f"{len(actual_paths-expected_paths)} extra")
        loaded = {q["request_id"]: read_json(run / "reader/records" / q["condition"] /
                                           f"{q['request_id']}.json") for q in request_rows}
        index = physical_index({r["physical_server_log"] for r in loaded.values()})
        response_ids = set()
        for request in request_rows:
            record = loaded[request["request_id"]]
            if not isinstance(record.get("valid"), bool):
                raise ValueError("Missing explicit validity flag")
            if not valid_ranking(record.get("ranking"), request["candidate_aliases"]):
                raise ValueError("Stored final ranking is not ten unique valid aliases")
            if (not record["valid"] and record["ranking"] != request["fallback_ranking"][:10]):
                raise ValueError("Invalid result did not use frozen CF fallback")
            if bool(record.get("fallback_used")) == record["valid"]:
                raise ValueError("Validity and fallback flags disagree")
            response = reconcile(record, request, index)
            if response in response_ids:
                raise ValueError("Physical response reused by multiple formal calls")
            response_ids.add(response)
            verified[f"{request['cohort']}:{request['condition']}"] += 1
        formal_ids = set(loaded)
        physical_formal_counts = Counter()
        technical_counts = Counter()
        for log_path, calls in index.items():
            for call_id, entries in calls.items():
                if call_id in formal_ids:
                    physical_formal_counts[call_id] += len(entries)
                elif call_id.startswith("mo1-technical-"):
                    technical_counts[call_id] += len(entries)
                else:
                    raise ValueError(f"Unexpected call under this run id: {call_id}")
        if physical_formal_counts != Counter({key: 1 for key in formal_ids}):
            raise ValueError("Formal physical call count differs across all used server logs")
        if sum(technical_counts.values()) != 6 or any(n != 1 for n in technical_counts.values()):
            raise ValueError("Expected six unique physical technical replays")
        provenance["formal_record_manifest_sha256"] = object_hash({
            str((run / "reader/records" / q["condition"] / f"{q['request_id']}.json").relative_to(ROOT)):
            file_hash(run / "reader/records" / q["condition"] / f"{q['request_id']}.json")
            for q in request_rows})
    except (OSError, ValueError, KeyError, TypeError) as exc:
        failures.append(str(exc))
    return {"schema_version": 1, "checked_at_utc": now(),
            "status": "ready" if not failures else "not_ready",
            "ready_for_full_analysis": not failures, "effect_estimates_computed": False,
            "failures": failures, "verified_formal_calls": dict(verified),
            "formal_call_budget": 2424, "technical_call_budget": 6,
            "source_and_metadata_hashes_verified": not failures,
            "provenance": provenance,
            "original_global_server_log_reconciliation_complete": False}


def load_rows(run):
    episodes = record_list(read_json(run / "prepared/episodes.json"))
    requests = record_list(read_json(run / "prepared/requests.json"))
    request_map = {(q["cohort"], q["episode_key"], q["condition"]): q for q in requests}
    rows, n_values, mismatches, max_error = [], 0, [], 0.
    for episode in episodes:
        target, allowed, cf = target_alias(episode), aliases(episode), cf_ranking(episode)
        row = {key: episode[key] for key in ("user_id", "cohort", "episode_key", "target_domain")}
        row["donor_component_id"] = (str(episode["donor_component_id"])
                                     if row["cohort"] == "IO" else str(row["user_id"]))
        row["own_summary_fallback"] = bool(episode["own_summary_fallback"])
        row["target_alias"] = target
        row["rankings"], row["valid"], row["metrics"] = {"C": cf}, {"C": True}, {}
        for base in ("LF", "LM"):
            record = read_json(resolve(episode["baseline_records"][base]))
            if str(record["user_id"]) != str(episode["user_id"]):
                raise ValueError("Baseline identity mismatch")
            if record["condition"] != base or record["target_domain"] != episode["target_domain"]:
                raise ValueError("Baseline condition/target mismatch")
            row["rankings"][base + "_cf"] = record["ranking"]
            row["valid"][base + "_cf"] = record["valid"]
            request = request_map[(row["cohort"], row["episode_key"], base + "_hash")]
            if (request["target_alias"] != target or set(request["candidate_aliases"]) != set(allowed)
                    or request["fallback_ranking"][:10] != cf):
                raise ValueError("New request changed evaluation target, candidates, or CF fallback")
            verify_order_only(record["request_payload"], request["payload"], allowed,
                              episode["hash_ranking"])
            new = read_json(run / "reader/records" / request["condition"] /
                            f"{request['request_id']}.json")
            if new.get("server_identity") != record.get("server_identity"):
                raise ValueError("New server identity differs from the frozen baseline record")
            row["rankings"][base + "_hash"] = new["ranking"]
            row["valid"][base + "_hash"] = new["valid"]
        for condition in CONDITIONS:
            ranking = row["rankings"][condition]
            if not valid_ranking(ranking, allowed) or not isinstance(row["valid"][condition], bool):
                raise ValueError("Invalid stored baseline/final ranking or validity flag")
            if not row["valid"][condition] and ranking != cf:
                raise ValueError("Baseline fallback changed from CF")
            values = metric(ranking, target)
            independent = independent_metric(ranking, target)
            for name in METRICS:
                difference = abs(values[name] - independent[name])
                n_values += 1
                max_error = max(max_error, difference)
                if difference > 1e-12:
                    mismatches.append((row["cohort"], row["episode_key"], condition, name))
            row["metrics"][condition] = values
        rows.append(row)
    if mismatches:
        raise ValueError(f"Independent metric discrepancies: {mismatches[:5]}")
    return rows, {"status": "passed", "n_metric_scalars": n_values,
                  "n_rows": len(rows), "n_conditions_including_cf": len(CONDITIONS),
                  "discrepancies": 0, "max_absolute_difference": max_error,
                  "independent_order_only_payload_checks": len(rows) * 2,
                  "method": "index/log2 versus enumerate/relevance/math.log implementation",
                  "scope": "Saved final rankings, including old baselines; not new model inference"}


def bootstrap_plan(rows, mask, cohort):
    import numpy as np
    groups = defaultdict(lambda: defaultdict(list))
    component_domains = defaultdict(set)
    for index, row in enumerate(rows):
        component_domains[row["donor_component_id"]].add(row["target_domain"])
        if mask[index]:
            groups[row["target_domain"]][row["donor_component_id"]].append(index)
    if any(len(value) != 1 for value in component_domains.values()):
        raise ValueError("A bootstrap component crosses target-domain strata")
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(2)[COHORTS.index(cohort)])
    strata = []
    n_users = int(sum(mask))
    if not n_users:
        raise ValueError("Empty sensitivity subset")
    for domain in sorted(groups):
        components = groups[domain]
        # Preserve frozen prepared-order first occurrence within each domain.
        ordered = list(components.values())
        if len(ordered) < 2:
            raise ValueError("Fewer than two retained bootstrap units in a stratum")
        counts = rng.multinomial(len(ordered), np.full(len(ordered), 1. / len(ordered)), size=N_BOOT)
        strata.append({"domain": domain, "indices": ordered,
                       "counts": counts.astype(np.int16), "n_users": sum(map(len, ordered))})
    return {"strata": strata, "n_users": n_users,
            "n_components": sum(len(s["indices"]) for s in strata),
            "mask": np.asarray(mask, bool),
            "key": object_hash({"cohort": cohort, "retained": [r["episode_key"] for i, r in enumerate(rows) if mask[i]]})}


def bootstrap_matrix(values, plan):
    """Shared draws for all paired contrasts; separate scalar aggregation check."""
    import numpy as np
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite metric/effect vector")
    replicates = np.zeros((N_BOOT, values.shape[1]))
    check = np.zeros_like(replicates)
    for stratum in plan["strata"]:
        groups, counts = stratum["indices"], stratum["counts"]
        sums = np.stack([values[indices].sum(axis=0) for indices in groups])
        sizes = np.array([len(indices) for indices in groups])
        weight = stratum["n_users"] / plan["n_users"]
        replicates += weight * (counts @ sums) / (counts @ sizes)[:, None]
        # An alternate explicit component accumulation uses the same saved draws.
        # It checks arithmetic, not an independently generated RNG implementation.
        alt_num, alt_den = np.zeros_like(replicates), np.zeros(N_BOOT)
        for j, indices in enumerate(groups):
            scalar_sums = np.array([math.fsum(float(values[i, k]) for i in indices)
                                    for k in range(values.shape[1])])
            alt_num += counts[:, j, None] * scalar_sums
            alt_den += counts[:, j] * len(indices)
        check += weight * alt_num / alt_den[:, None]
    error = float(np.max(np.abs(replicates - check)))
    if error > 1e-12:
        raise AssertionError(f"Independent bootstrap aggregation mismatch: {error}")
    return replicates, error


def interval(values, replicates):
    import numpy as np
    low, high = np.quantile(replicates, [.025, .975])
    # Independent linear percentile interpolation on sorted scalar values.
    ordered = sorted(float(value) for value in replicates)
    limits = []
    for q in (.025, .975):
        position = q * (len(ordered) - 1)
        left = int(position)
        limits.append(ordered[left] * (1 - position + left)
                      + ordered[min(left + 1, len(ordered) - 1)] * (position - left))
    if max(abs(limits[0] - low), abs(limits[1] - high)) > 1e-12:
        raise AssertionError("Independent percentile interpolation mismatch")
    return {"estimate": float(np.mean(values)), "ci_low": float(low), "ci_high": float(high),
            "confidence_level": LEVEL, "material_threshold": MARGIN,
            "ci_excludes_zero": bool(low > 0 or high < 0),
            "ci_excludes_positive_0_01": bool(high < MARGIN),
            "ci_excludes_negative_0_01": bool(low > -MARGIN),
            "ci_entirely_within_plus_minus_0_01": bool(low > -MARGIN and high < MARGIN)}


def decompose(a_ndcg, b_ndcg):
    n = len(a_ndcg)
    both = [i for i, (a, b) in enumerate(zip(a_ndcg, b_ndcg)) if a > 0 and b > 0]
    gained = [i for i, (a, b) in enumerate(zip(a_ndcg, b_ndcg)) if a > 0 and b == 0]
    lost = [i for i, (a, b) in enumerate(zip(a_ndcg, b_ndcg)) if a == 0 and b > 0]
    both_diff = math.fsum(a_ndcg[i] - b_ndcg[i] for i in both)
    gained_sum = math.fsum(a_ndcg[i] for i in gained)
    lost_sum = math.fsum(b_ndcg[i] for i in lost)
    base_hits = len(both) + len(lost)
    return {"n_users": n, "both_hit": len(both), "gained_hits": len(gained),
            "lost_hits": len(lost), "neither_hit": n - len(both) - len(gained) - len(lost),
            "baseline_hits_at_risk": base_hits, "baseline_misses_at_risk": n - base_hits,
            "loss_rate_given_baseline_hit": len(lost) / base_hits if base_hits else None,
            "gain_rate_given_baseline_miss": len(gained) / (n - base_hits) if n > base_hits else None,
            "common_hit_cohort_weighted_ndcg_contribution": both_diff / n,
            "common_hit_conditional_ndcg_difference": both_diff / len(both) if both else None,
            "gained_hit_cohort_weighted_ndcg_contribution": gained_sum / n,
            "lost_hit_cohort_weighted_ndcg_contribution": -lost_sum / n,
            "total_ndcg_difference": (both_diff + gained_sum - lost_sum) / n,
            "total_hr_difference": (len(gained) - len(lost)) / n,
            "common_hit_rank_improved": sum(a_ndcg[i] > b_ndcg[i] for i in both),
            "common_hit_rank_worsened": sum(a_ndcg[i] < b_ndcg[i] for i in both),
            "common_hit_rank_unchanged": sum(a_ndcg[i] == b_ndcg[i] for i in both),
            "scope": "Descriptive post-treatment hit decomposition, not causal mediation"}


def analyse(run, output):
    import numpy as np
    gate = readiness(run)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "READINESS.json", gate)
    if not gate["ready_for_full_analysis"]:
        raise RuntimeError("Full analysis blocked: " + "; ".join(gate["failures"]))
    rows, metric_check = load_rows(run)
    means, effects, decompositions, per_user, bootstrap_errors = [], [], [], [], []
    joint_hit_patterns = []
    all_interactions = {}
    for row in rows:
        flat = {key: row[key] for key in ("cohort", "user_id", "episode_key", "target_domain",
                                         "donor_component_id", "own_summary_fallback")}
        for condition in CONDITIONS:
            for metric_name in METRICS:
                flat[f"{condition}_{metric_name}"] = row["metrics"][condition][metric_name]
            flat[f"{condition}_valid"] = row["valid"][condition]
        per_user.append(flat)
    for policy in POLICIES:
        policy_interactions = {}
        for cohort in COHORTS:
            selected = [r for r in rows if r["cohort"] == cohort]
            mask = np.array([not r["own_summary_fallback"] if policy == "no_summary_fallback"
                             else all(r["valid"][c] for c in READER_CONDITIONS)
                             if policy == "common_valid" else True for r in selected])
            values = {name: {c: np.array([0. if policy == "strict_zero" and not r["valid"][c]
                                         else r["metrics"][c][name] for r in selected])
                            for c in CONDITIONS} for name in METRICS}
            joint_counts = Counter(tuple(int(values["hr10"][condition][i])
                                         for condition in READER_CONDITIONS)
                                   for i in np.flatnonzero(mask))
            for cell in range(16):
                flags = tuple((cell >> (3 - j)) & 1 for j in range(4))
                joint_hit_patterns.append({
                    "cohort": cohort, "policy": policy, "stratum": "all",
                    **{f"{condition}_hit": flags[j] for j, condition in enumerate(READER_CONDITIONS)},
                    "n_users": joint_counts[flags], "population_n": int(mask.sum()),
                    "proportion": joint_counts[flags] / int(mask.sum()),
                })
            plan = bootstrap_plan(selected, mask, cohort)
            specs = [(name, contrast) for name in METRICS for contrast in CONTRASTS]
            matrix = np.column_stack([sum(weight * values[name][condition]
                                           for condition, weight in CONTRASTS[contrast].items())
                                      for name, contrast in specs])
            replicates, error = bootstrap_matrix(matrix, plan)
            bootstrap_errors.append(error)
            for column, (name, contrast) in enumerate(specs):
                result = {"cohort": cohort, "policy": policy, "metric": name,
                          "contrast": contrast, "stratum": "all",
                          "role": "primary" if (cohort, policy, name, contrast) ==
                          ("IO", "cf_fallback", "hr10", "order_interaction") else "explanatory",
                          "n_users": plan["n_users"], "n_components": plan["n_components"],
                          "bootstrap_plan_key": plan["key"],
                          **interval(matrix[mask, column], replicates[:, column])}
                if policy != "cf_fallback":
                    result["role"] = "sensitivity"
                effects.append(result)
                if contrast == "order_interaction":
                    policy_interactions[(cohort, name)] = (matrix[mask, column], replicates[:, column])
            for stratum in ("all", *sorted({r["target_domain"] for r in selected}), "CF_hit", "CF_miss"):
                submask = mask.copy()
                if stratum in ("CF_hit", "CF_miss"):
                    submask &= (values["hr10"]["C"] > 0) == (stratum == "CF_hit")
                elif stratum != "all":
                    submask &= np.array([r["target_domain"] == stratum for r in selected])
                indices = np.flatnonzero(submask)
                if not len(indices):
                    continue
                for condition in CONDITIONS:
                    means.append({"cohort": cohort, "policy": policy, "stratum": stratum,
                                  "condition": condition, "n_users": len(indices),
                                  "invalid_outputs": sum(not selected[i]["valid"][condition] for i in indices),
                                  "hr10": float(values["hr10"][condition][submask].mean()),
                                  "ndcg10": float(values["ndcg10"][condition][submask].mean())})
                for a, b in (("LM_cf", "LF_cf"), ("LM_hash", "LF_hash"),
                             ("LM_hash", "LM_cf"), ("LF_hash", "LF_cf")):
                    decomposition = decompose(values["ndcg10"][a][submask].tolist(),
                                              values["ndcg10"][b][submask].tolist())
                    expected_difference = float((values["ndcg10"][a]-values["ndcg10"][b])[submask].mean())
                    if abs(decomposition["total_ndcg_difference"] - expected_difference) > 1e-12:
                        raise AssertionError("Hit decomposition does not sum to total NDCG difference")
                    decompositions.append({"cohort": cohort, "policy": policy, "stratum": stratum,
                                           "comparison": f"{a}-{b}", **decomposition})
        for name in METRICS:
            io_values, io_reps = policy_interactions[("IO", name)]
            cv_values, cv_reps = policy_interactions[("CV", name)]
            # Independent RNG streams are legitimate only because the cohorts share no users.
            result = {"cohort": "CV_minus_IO", "policy": policy, "metric": name,
                      "contrast": "cohort_difference_in_order_interaction", "stratum": "all",
                      "role": "explanatory" if policy == "cf_fallback" else "sensitivity",
                      "n_users": len(io_values) + len(cv_values),
                      **interval([float(cv_values.mean() - io_values.mean())], cv_reps - io_reps)}
            effects.append(result)
        all_interactions[policy] = {f"{c}:{m}": float(v[0].mean())
                                    for (c, m), v in policy_interactions.items()}
    metric_check.update({"bootstrap_shared_draw_aggregation_max_error": max(bootstrap_errors),
                         "independent_percentile_interpolation_passed": True,
                         "independent_random_number_generator_checked": False})
    primary = next(e for e in effects if e["role"] == "primary")
    def find_effect(cohort, contrast, name="hr10"):
        return next(e for e in effects if e["cohort"] == cohort and e["contrast"] == contrast
                    and e["metric"] == name and e["policy"] == "cf_fallback")
    claims = claim_assessment(primary, find_effect)
    summary = {
        "schema_version": 1, "created_at_utc": now(), "status": "complete",
        "primary": primary, "claim_assessment": claims,
        "cohort_counts": EXPECTED, "shared_users_across_cohorts": 0,
        "formal_reader_calls": 2424, "technical_reader_calls": 6, "new_writer_calls": 0,
        "bootstrap": {"root_seed": SEED, "resamples": N_BOOT, "level": LEVEL,
                      "rng": "numpy SeedSequence(root_seed).spawn(2), IO child0 / CV child1",
                      "IO_unit": "original donor component", "CV_unit": "user",
                      "stratification": "target domain, original frozen-row component order",
                      "stratum_weight": "retained user share; size-normalized component resampling",
                      "sensitivity": "original component IDs retained after masking"},
        "metric_check": metric_check, "readiness": gate,
        "effects": effects, "means": means,
        "limitations": [
            "One fixed hash permutation per episode; no inference over all possible candidate permutations.",
            "IO is the discovery cohort; existing CV is explanatory and previously showed no established summary deficit.",
            "Order interaction does not identify an internal LLM anchoring mechanism.",
            "A positive interaction can arise from facts deteriorating; inspect both absolute arm changes.",
            "Hit decompositions and CF-hit/miss strata are descriptive, not causal mediation.",
            "Intervals crossing zero are unresolved; threshold exclusion is reported separately for HR and NDCG.",
            "All formal new calls are physically reconciled; original global call reconciliation remains incomplete.",
            "Positive-injected candidate pools limit conclusions to conditional ranking, not end-to-end retrieval.",
            "No claim of human summary-factuality verification is made.",
        ],
        "analysis_code_sha256": file_hash(Path(__file__)),
    }
    write_csv(output / "per_user.csv", per_user)
    write_csv(output / "means.csv", means)
    write_csv(output / "effects.csv", effects)
    write_csv(output / "hit_transitions_and_decomposition.csv", decompositions)
    write_csv(output / "joint_hit_patterns.csv", joint_hit_patterns)
    write_json(output / "INDEPENDENT_CHECK.json", metric_check)
    write_json(output / "claim_assessment.json", claims)
    write_json(output / "analysis.json", summary)
    (output / "claim_assessment.txt").write_text(claim_text(claims), encoding="utf-8")
    write_json(output / "DONE.json", {"status": "complete", "completed_at_utc": now(),
                                      "analysis_sha256": file_hash(output / "analysis.json"),
                                      "primary_estimate": primary["estimate"]})
    return summary


def claim_assessment(primary, lookup):
    summary_change = lookup("IO", "summary_order_change")
    facts_change = lookup("IO", "facts_order_change")
    if primary["ci_low"] > 0:
        status = "positive_order_interaction_supported"
        interpretation = "IO中摘要相对facts的HR差距受候选顺序影响；不能据此识别内部锚定机制。"
    elif primary["ci_high"] < 0:
        status = "negative_order_interaction_supported"
        interpretation = "随机顺序使IO摘要相对facts的HR差距变得更负，与预期的顺序修复方向相反。"
    else:
        status = "order_interaction_unresolved"
        interpretation = "IO顺序交互的区间跨零；当前实验没有确认候选顺序解释，也不能据此认定严格无效。"
    repair = (primary["ci_low"] > 0 and summary_change["ci_low"] > 0)
    return {"status": status, "interpretation": interpretation, "primary_IO_HR_interaction": primary,
            "IO_summary_absolute_order_change": summary_change,
            "IO_facts_absolute_order_change": facts_change,
            "summary_absolute_improvement_supported": summary_change["ci_low"] > 0,
            "positive_interaction_and_absolute_summary_improvement": repair,
            "material_HR_recovery_0_01_excluded": primary["ci_high"] < .01,
            "CV_HR_interaction": lookup("CV", "order_interaction"),
            "IO_NDCG_interaction": lookup("IO", "order_interaction", "ndcg10"),
            "CV_NDCG_interaction": lookup("CV", "order_interaction", "ndcg10"),
            "cautions": ["正交互若仅由facts下降导致，不能称摘要得到修复。",
                         "未显著不等于无效；CI与0.01的比较必须保留。",
                         "HR与NDCG的0.01具有不同含义，不能互换。",
                         "CV为既有队列的解释性机制比较，不是新抽样的跨域劣势复验。",
                         "相同输出/指标仍可能包含无法由本实验区分的内容、格式与模型交互。"]}


def claim_text(claims):
    def display(name, effect):
        return (f"{name}: {effect['estimate']:+.6f}, 95% CI "
                f"[{effect['ci_low']:+.6f}, {effect['ci_high']:+.6f}]\n")
    text = "候选呈现顺序机制实验：完成后结论审计\n\n" + claims["interpretation"] + "\n\n"
    for name, key in (("唯一primary IO HR交互", "primary_IO_HR_interaction"),
                      ("IO摘要自身变化", "IO_summary_absolute_order_change"),
                      ("IO facts自身变化", "IO_facts_absolute_order_change"),
                      ("CV HR交互（解释性）", "CV_HR_interaction"),
                      ("IO NDCG交互（辅助）", "IO_NDCG_interaction"),
                      ("CV NDCG交互（辅助）", "CV_NDCG_interaction")):
        text += display(name, claims[key])
    text += "\nCI是否排除至少+0.01 HR恢复: " + str(claims["material_HR_recovery_0_01_excluded"]) + "\n"
    text += "同时支持正交互与摘要绝对改善: " + str(claims["positive_interaction_and_absolute_summary_improvement"]) + "\n\n"
    return text + "\n".join(claims["cautions"]) + "\n"


def self_check():
    """Small analytic fixtures verify scientific identities, not implementation mirroring."""
    allowed = [f"X{i:03}" for i in range(50)]
    assert metric(allowed[:10], allowed[0]) == {"hr10": 1., "ndcg10": 1.}
    assert metric(allowed[:10], allowed[10]) == {"hr10": 0., "ndcg10": 0.}
    assert abs(metric(allowed[:10], allowed[9])["ndcg10"] - 1 / math.log2(11)) < 1e-15
    assert not valid_ranking([allowed[0]] * 10, allowed)
    example = decompose([1., 0., .5, 0.], [.5, 1., 0., 0.])
    assert example["both_hit"] == example["gained_hits"] == example["lost_hits"] == 1
    assert abs(example["total_ndcg_difference"]) < 1e-15
    assert example["common_hit_cohort_weighted_ndcg_contribution"] == .125
    assert example["common_hit_conditional_ndcg_difference"] == .5
    assert example["loss_rate_given_baseline_hit"] == .5
    import numpy as np
    rows = [{"target_domain": domain, "donor_component_id": f"{domain}:{unit}",
             "episode_key": f"{domain}:{unit}:{member}"}
            for domain in ("A", "B") for unit in range(2) for member in range(2)]
    plan = bootstrap_plan(rows, np.ones(len(rows), bool), "IO")
    replicates, error = bootstrap_matrix(np.tile([1., 0., -.25], (len(rows), 1)), plan)
    assert np.max(np.abs(replicates - np.array([1., 0., -.25]))) < 1e-12
    assert error < 1e-12
    result = interval(np.ones(len(rows)), replicates[:, 0])
    assert result["estimate"] == result["ci_low"] == result["ci_high"] == 1.
    return {"status": "passed", "network_or_model_calls": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=ROOT / "runs" / RUN_ID)
    parser.add_argument("--output-root", type=Path, default=ROOT / "reports" / RUN_ID)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    args.run_root = args.run_root.resolve()
    args.output_root = args.output_root.resolve()
    if args.self_check:
        print(json.dumps(self_check()))
        return
    if args.check_only:
        result = readiness(args.run_root)
        write_json(args.output_root / "READINESS.json", result)
        print(json.dumps(result, ensure_ascii=False))
        raise SystemExit(0 if result["ready_for_full_analysis"] else 2)
    result = analyse(args.run_root, args.output_root)
    print(json.dumps({"status": result["status"], "primary": result["primary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
