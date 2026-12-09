#!/usr/bin/env python3
"""Freeze v7 confirmation size from final-checkpoint pilot variances only.

No pilot quality means, contrast signs, p-values or favorable slices are emitted.
Only replicate zero enters planning. Requires NumPy; never calls an API.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("full_none", "full_facts", "full_summary", "masked_none", "masked_facts", "masked_summary")
PRIMARY = {
    "P1": {"masked_facts": 1, "masked_none": -1, "full_facts": -1, "full_none": 1},
    "P2": {"masked_facts": 1, "masked_none": -1},
}
OLD_CHECKPOINT = "6075e9b9959d27bc7d938f80df26481d9de27e246b6297d9b44f2e307c07ab5d"
CONFIRM_SEED = "coverage-v7-confirm-20261107"
BOOTSTRAP_SEED = 2026110707


def ensure(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rows(path):
    text = Path(path).read_text(encoding="utf-8")
    rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    ensure(isinstance(rows, list) and all(isinstance(row, dict) for row in rows), f"Expected row objects: {path}")
    return rows


def load_terminal_ledger(path):
    """A call has one adopted terminal result; retries belong in calls.jsonl."""
    rows = load_rows(path)
    ensure(all(isinstance(r.get('call_id'), str) and r['call_id'] for r in rows),
           'Terminal ledger is missing call identities')
    result = {r['call_id']: r for r in rows}
    ensure(len(result) == len(rows), 'Duplicate terminal call ID')
    return result


def validate_call_link(row, call_results, checkpoint_hash, writer=False):
    """Verify a logical result against its adopted physical call, including failures.

    An unavailable writer borrows the same-state none reader, so its reader call
    identity deliberately names that none cell. The writer is checked separately.
    """
    prefix = 'writer_' if writer else ''
    call_id = row.get(prefix + 'call_id')
    ensure(call_results is not None and call_id in call_results,
           'Missing adopted terminal call: ' + str(call_id))
    call = call_results[call_id]
    identity = call.get('identity')
    ensure(isinstance(identity, dict), 'Terminal call lacks frozen identity')
    method = 'B_summary' if writer else row['method']
    if not writer and row.get('reader_call_executed') is False:
        ensure(row['method'].endswith('_summary') and row.get('writer_valid') is False
               and row.get('fallback_policy') == 'unavailable_summary_uses_own_state_cached_none',
               'Unexpected logical reader reuse')
        method = row['method'].replace('_summary', '_none')
        ensure(row.get('fallback_source_method') == method, 'Wrong cached-none source')
    expected = dict(phase=row['phase'], request_id=row['request_id'], user_id=row['user_id'],
                    domain=domain(row), stage='writer' if writer else 'reader',
                    method=method, replicate_id=0 if writer else row['replicate_id'])
    for key, value in expected.items():
        ensure(call.get(key) == identity.get(key) == value,
               'Terminal identity mismatch: ' + str((call_id, key)))
    ensure(identity.get('checkpoint_sha256') == checkpoint_hash, 'Terminal checkpoint mismatch')
    for key in ('protocol_sha256', 'config_sha256', 'request_sha256'):
        ensure(isinstance(row.get(key), str) and identity.get(key) == row[key],
               'Terminal identity hash mismatch: ' + key)
    ensure(not call.get('quarantined') and not call.get('configuration_deviation'),
           'Quarantined terminal call')
    if not writer:
        ensure(row.get('canonical_payload_sha256') == call.get('request_sha256')
               and row.get('payload_sha256') == call.get('wire_payload_sha256'),
               'Adopted reader payload mismatch')
        for key in ('api_model_returned', 'system_fingerprint', 'finish_reason'):
            ensure(row.get(key) == call.get(key), 'Adopted reader field mismatch: ' + key)
    for key in ('input_tokens', 'output_tokens', 'reasoning_tokens'):
        value = row.get(prefix + key)
        ensure(value is None or (type(value) in (int, float) and math.isfinite(value) and value >= 0),
               'Invalid token usage: ' + prefix + key)
        ensure(value == call.get(key), 'Adopted token usage mismatch: ' + prefix + key)
    reasoning = call.get('reasoning_tokens')
    if call.get('response_path') is None:
        ensure(call.get('status') == 'api_error' and reasoning is None
               and call.get('input_tokens') is None and call.get('output_tokens') is None
               and row.get('writer_valid' if writer else 'valid') is False,
               'Missing response is not a proven transport failure')
    else:
        ensure(reasoning == 0, 'Response reasoning is unknown or nonzero')
        ensure(call.get('status') in ('ok', 'empty_content'), 'Unknown terminal response status')
    if row.get('writer_valid' if writer else 'valid') is True:
        ensure(call.get('status') == 'ok' and call.get('finish_reason') in ('stop', 'length'),
               'Valid result lacks a successful adopted response')
    return call


def req_id(q):
    return q.get("request_id", q.get("id"))


def domain(q):
    return q.get("domain", q.get("target_domain"))


def target(q):
    return q.get("target_id", q.get("target"))


def candidates(q):
    raw = q.get("candidates", q.get("candidate_ids"))
    ensure(isinstance(raw, list), f"Missing candidates: {req_id(q)}")
    return [c.get("item_id", c.get("id")) if isinstance(c, dict) else c for c in raw]


def validate_requests(requests):
    ensure(requests, "Empty request set")
    ensure(len({req_id(q) for q in requests}) == len(requests), "Duplicate request ID")
    ensure(len({q["user_id"] for q in requests}) == len(requests), "Multiple requests for one native user")
    for q in requests:
        ensure(req_id(q) and domain(q) and target(q), "Missing request identity/domain/target")
        pool = candidates(q)
        ensure(len(pool) == 50 and len(set(pool)) == 50 and None not in pool, f"Expected unique sampled50: {req_id(q)}")
        ensure(target(q) in pool, f"Target absent from sampled50: {req_id(q)}")


def ranking_metrics(ranking, held_out):
    try:
        rank = ranking[:10].index(held_out) + 1
        return 1.0 / math.log2(rank + 1), 1.0
    except ValueError:
        return 0.0, 0.0


def validate_predictions(requests, rows, phase, checkpoint_hash, call_results=None, protocol_hash=None):
    """Return complete six-cell replicate-zero index and recomputed metrics."""
    validate_requests(requests)
    ensure(checkpoint_hash != OLD_CHECKPOINT, "The old v5 CF checkpoint is not the final v7 checkpoint")
    expected = {req_id(q): q for q in requests}
    index = {}
    ignored_repetitions = 0
    for row in rows:
        if row.get("method") not in METHODS:
            continue
        ensure(row.get("phase") == phase, f"Mixed or absent phase: {row.get('request_id')}")
        ensure(row.get("checkpoint_sha256") == checkpoint_hash, "Mixed, old or absent checkpoint hash")
        if protocol_hash is not None:
            ensure(row.get('protocol_sha256') == protocol_hash, 'Prediction protocol hash mismatch')
        rid = row.get("request_id", row.get("id"))
        ensure(rid in expected, f"Unexpected user/request in prediction file: {rid}")
        rep = row.get("replicate_id")
        ensure(type(rep) is int and rep >= 0, "Missing/invalid replicate_id")
        if rep != 0:
            ensure(phase == "development", "Confirmation must contain only replicate zero")
            ignored_repetitions += 1
            continue
        key = (rid, row["method"])
        ensure(key not in index, f"Duplicate replicate-zero result: {key}")
        q = expected[rid]
        ensure(row.get("user_id") == q["user_id"] and domain(row) == domain(q), f"Prediction identity mismatch: {key}")
        ensure(target(row) == target(q), f"Prediction target mismatch: {key}")
        ensure(isinstance(row.get("valid"), bool), f"Missing valid flag: {key}")
        validate_call_link(row, call_results, checkpoint_hash)
        if row['method'].endswith('_summary'):
            ensure(isinstance(row.get('writer_valid'), bool), 'Missing writer validity')
            validate_call_link(row, call_results, checkpoint_hash, writer=True)
        ensure(not row.get("quarantined") and not row.get("configuration_deviation"), f"Quarantined prediction: {key}")
        ranking = row.get("ranking")
        ensure(isinstance(ranking, list) and len(ranking) == 10 and len(set(ranking)) == 10,
               f"Expected ten unique ranked IDs including operational fallback: {key}")
        ensure(set(ranking) <= set(candidates(q)), f"Ranking outside frozen sampled50: {key}")
        computed = ranking_metrics(ranking, target(q))
        for name, value in zip(("ndcg_at_10", "recall_at_10"), computed):
            if row.get(name) is not None:
                ensure(abs(float(row[name]) - value) < 1e-12, f"Cached metric mismatch: {key}, {name}")
        index[key] = dict(row, ndcg_at_10=computed[0], recall_at_10=computed[1])
    ensure(len(index) == len(requests) * len(METHODS), f"Incomplete six-cell cohort: {len(index)}/{len(requests) * 6}")
    ensure(all((rid, method) in index for rid in expected for method in METHODS), "Missing paired condition")
    ensure(len({r['config_sha256'] for r in index.values()}) == 1, 'Mixed reader configurations')
    return index, ignored_repetitions


def contrast_values(requests, index, coefficients, metric="ndcg_at_10"):
    import numpy as np
    return np.asarray([math.fsum(weight * index[req_id(q), method][metric]
                                for method, weight in coefficients.items()) for q in requests], dtype=np.float64)


def largest_remainder(counts, total):
    ensure(0 <= total <= sum(counts.values()), "Invalid sample allocation size")
    denom = sum(counts.values())
    result = {d: total * count // denom for d, count in counts.items()}
    ordering = sorted(counts, key=lambda d: (-(total * counts[d] % denom), d))
    for d in ordering[:total - sum(result.values())]:
        result[d] += 1
    ensure(sum(result.values()) == total and all(result[d] <= counts[d] for d in counts), "Allocation failed")
    return result


def sigma_upper(values, domains, weights, rng, replicates=10000):
    import numpy as np
    groups = {d: values[np.asarray(domains) == d] for d in sorted(weights)}
    ensure(all(len(v) >= 2 for v in groups.values()), "At least two pilot users per confirmation domain required")
    observed_variances = {d: float(np.var(v, ddof=1)) for d, v in groups.items()}
    observed = math.sqrt(math.fsum(weights[d] * observed_variances[d] for d in weights))
    variances = np.zeros(replicates, dtype=np.float64)
    for d, v in groups.items():
        draws = v[rng.integers(0, len(v), size=(replicates, len(v)))]
        variances += weights[d] * np.var(draws, axis=1, ddof=1)
    upper = float(np.quantile(np.sqrt(variances), .9))
    return {"domain_paired_variances": observed_variances,
            "sigma_effective": observed, "sigma_effective_bootstrap_90pct_upper": upper,
            "bootstrap_replicates": replicates}


def token_audit(index):
    result = {}
    for method in METHODS:
        rows = [row for (_, m), row in index.items() if m == method]
        info = {"requests": len(rows), "invalid_reader_outputs": sum(not r["valid"] for r in rows)}
        for key in ("input_tokens", "output_tokens", "writer_input_tokens", "writer_output_tokens"):
            observed = [r[key] for r in rows if isinstance(r.get(key), (int, float)) and r[key] >= 0]
            info[key + "_known_total"] = math.fsum(observed)
            info[key + "_unknown_requests"] = len(rows) - len(observed)
            info[key + "_mean_when_known"] = math.fsum(observed) / len(observed) if observed else None
        result[method] = info
    return result


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def file_record(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": sha256(path)}


def save_outputs(args, selected, result):
    if args.selection_output.exists():
        ensure(load_rows(args.selection_output) == selected, "Existing confirmation selection differs; refuse overwrite")
    write_json(args.selection_output, selected)
    result["confirmation_requests"] = file_record(args.selection_output)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "sample_size_plan.json", result)
    stats = result['variance_only_planning']
    body = ''.join(f'<tr><td>{name}</td><td>{stats[name]["sigma_effective"]:.6f}</td>'
                   f'<td>{stats[name]["sigma_effective_bootstrap_90pct_upper"]:.6f}</td>'
                   f'<td>{stats[name]["n_power"]}</td><td>{stats[name]["n_precision"]}</td></tr>' for name in PRIMARY)
    document = f'''<!doctype html><meta charset="utf-8"><title>V7 variance-only sample plan</title>
    <style>body{{font:16px system-ui;max-width:1000px;margin:3em auto}}td,th{{border:1px solid #ccc;padding:.6em}}table{{border-collapse:collapse}}</style>
    <h1>V7：基于最终模型的方差规划</h1><p>开发用户 96；只使用每条件第 0 次生成。不披露开发集效应均值、方向或显著性。</p>
    <table><tr><th>检验</th><th>有效 SD</th><th>SD 90% 上界</th><th>功效所需 N</th><th>精度所需 N</th></tr>{body}</table>
    <p>需求：{result['required_n_before_caps']}；实际冻结：{result['selected_n']}；可用全池：{result['available_pool_n']}；上限：2000；不足：{result['sample_shortfall']}。</p>
    <p>分域名额：{html.escape(json.dumps(result['domain_allocation'],ensure_ascii=False))}。每项 80% 功效为近似规划目标，不保证两项同时显著。</p>
    <p>确认阶段使用一次生成，不用重复子集平均值缩小规划方差。来源、代码 hash、token 及输出格式统计见 <a href="sample_size_plan.json">冻结 JSON</a>。</p>'''
    (args.output / "index.html").write_text(document, encoding="utf-8")
    print(json.dumps({"status": result["status"], "selected_n": result['selected_n'],
                      "required_n": result['required_n_before_caps'], "precision_limited": result["precision_limited"],
                      "output": str(args.output.resolve())}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-requests", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--pool-requests", type=Path, required=True)
    parser.add_argument("--pool-weights", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--call-results", type=Path, required=True, help="Frozen adopted-call ledger, including transport failures")
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/evidence_coverage_v7_protocol.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/evidence_coverage_v7/power")
    parser.add_argument("--selection-output", type=Path, default=ROOT / "runs/evidence_coverage_v7/prepared/confirmation/requests.json")
    args = parser.parse_args()
    import numpy as np
    protocol = json.loads(args.protocol.read_text())
    ensure(protocol["version"].startswith("evidence-coverage-v7-design-"), "Unexpected protocol")
    ensure([x["method"] for x in protocol["cells"]] == list(METHODS), "Primary cells changed; review analysis code")
    pilot, pool = load_rows(args.pilot_requests), load_rows(args.pool_requests)
    validate_requests(pilot)
    validate_requests(pool)
    ensure(len(pilot) == 96 and sorted(Counter(domain(q) for q in pilot).values()) == [48, 48], "Expected final 96-user, 48/domain development pilot")
    ensure(not ({q["user_id"] for q in pilot} & {q["user_id"] for q in pool}), "Pilot users leak into fresh pool")
    ensure(all("dev" in str(q.get("cohort_split", "")).lower() for q in pilot), "Pilot request provenance missing")
    ensure(all(any(k in str(q.get("cohort_split", "")).lower() for k in ("fresh", "confirm")) for q in pool), "Fresh-pool provenance missing")
    checkpoint_hash = sha256(args.checkpoint)
    terminals=load_terminal_ledger(args.call_results)
    index, ignored = validate_predictions(pilot, load_rows(args.predictions), "development", checkpoint_hash,terminals,sha256(args.protocol))
    counts = dict(sorted(Counter(domain(q) for q in pool).items()))
    weights = json.loads(args.pool_weights.read_text())
    ensure(set(weights) == set(counts), "Pool weights domains mismatch")
    ensure(all(abs(weights[d] - counts[d] / len(pool)) < 1e-12 for d in counts), "Weights do not describe complete frozen pool")
    stats = {}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for name, coefficients in PRIMARY.items():
        stats[name] = sigma_upper(contrast_values(pilot, index, coefficients), [domain(q) for q in pilot], weights, rng)
        upper = stats[name]["sigma_effective_bootstrap_90pct_upper"]
        stats[name]["n_power"] = math.ceil(((2.2414027276 + .8416212336) * upper / .02) ** 2)
        stats[name]["n_precision"] = math.ceil((1.9599639845 * upper / .015) ** 2)
    requirement = max(400, *(r[key] for r in stats.values() for key in ("n_power", "n_precision")))
    selected_n = min(requirement, 2000, len(pool))
    allocation = largest_remainder(counts, selected_n)
    selected = []
    for d in counts:
        group = []
        for q in pool:
            if domain(q) != d:
                continue
            digest = hashlib.sha256(f"{CONFIRM_SEED}|{q['user_id']}".encode()).hexdigest()
            ensure(q.get("confirmation_selection_sha256") == digest, "Pool confirmation hash/order provenance mismatch")
            group.append(q)
        group.sort(key=lambda q: (q["confirmation_selection_sha256"], q["user_id"]))
        selected.extend(dict(q, cohort_split="v7_confirmation", phase="confirmation") for q in group[:allocation[d]])
    ensure(len(selected) == selected_n, "Selected confirmation size mismatch")
    sources = {name: file_record(getattr(args, name)) for name in
               ("pilot_requests", "predictions", "call_results", "pool_requests", "pool_weights", "checkpoint", "protocol")}
    analysis_files = [Path(__file__), ROOT / "scripts/report_evidence_coverage.py"]
    ensure(all(p.exists() for p in analysis_files), "Freeze report implementation before confirmation selection")
    code = {p.name: file_record(p) for p in analysis_files}
    result = {
        "status": "confirmation_size_and_users_frozen_from_variance_only",
        "created_utc": datetime.now(timezone.utc).isoformat(), "protocol_version": protocol["version"],
        "checkpoint_sha256": checkpoint_hash, "development_users": 96,
        "replicate_ids_used_for_power": [0], "other_replication_rows_ignored": ignored,
        "bootstrap_seed": BOOTSTRAP_SEED, "domain_pool_counts": counts, "domain_pool_weights": weights,
        "variance_only_planning": stats, "required_n_before_caps": requirement,
        "selected_n": selected_n, "domain_allocation": allocation,
        "cap": 2000, "available_pool_n": len(pool),
        "precision_limited": selected_n < requirement, "sample_shortfall": max(0, requirement - selected_n),
        "planning_difference_ndcg": .02, "target_marginal_ci_halfwidth": .015,
        "power_target_per_test": .8, "power_is_not_joint_guarantee": True,
        "pilot_quality_means_signs_and_pvalues_not_reported": True,
        "method_usage_and_format": token_audit(index), "sources": sources,
        "analysis_code_frozen_before_confirmation": code,
        "selection_rule": "fixed user hash prefix within domain; proportional largest-remainder allocation",
        "confirmation_results_observed_at_selection": False,
        "limitations": ["Variance bootstrap and normal-approximation sample size are planning heuristics.",
                        "Zero-variance pilot contrasts do not establish absence of a population effect.",
                        "All eligible reserved identities remain training-excluded regardless of selected N."]}
    save_outputs(args, selected, result)


if __name__ == "__main__":
    main()
