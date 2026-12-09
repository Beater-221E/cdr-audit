#!/usr/bin/env python3
"""Append-only, zero-model-call audit of the frozen SRES experiment.

This script never imports the execution runner and never sends network requests.
It reconstructs the historical hybrid analysis, documents its provenance, and
adds explicitly labelled offline statistical corrections and sensitivities.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "runs/memory_summary_replication_v1"
V5 = ROOT / "runs/memory_mechanism_full_v1/reader/formal"
OUT = ROOT / "reports/memory_summary_replication_revision_v2"
ARMS = ("L0", "N", "F", "M1", "M2", "M3", "M4", "D", "E", "M1r")
BASELINE = {"L0": "L0", "N": "N", "F": "F", "M1": "M", "M2": "M2", "E": "E"}
SEED = 20261111


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def csv_dump(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def records(directory, keep=None):
    result, duplicates = {}, []
    for path in sorted(Path(directory).glob("*.json")):
        rec = read(path)
        if keep and not keep(rec):
            continue
        rec = dict(rec, _path=str(path.relative_to(ROOT)))
        key = (rec["user_id"], rec["arm"])
        if key in result:
            duplicates.append({"user_id": key[0], "arm": key[1], "first": result[key]["_path"], "second": rec["_path"]})
        result[key] = rec
    return result, duplicates


def metric(rec, target, strict=False):
    if rec is None:
        return None
    if not rec.get("valid"):
        return (0.0, 0.0) if strict else None
    ranking = rec.get("ranking") or []
    if target not in ranking[:10]:
        return (0.0, 0.0)
    rank = ranking[:10].index(target) + 1
    return (1.0, 1.0 / math.log2(rank + 1))


def bootstrap(rows, confidence=0.975, draws=10000, fixed_weights=None):
    """Resample users within target domain; observed proportions by default.

    The PAP specifies domain-stratified user bootstrap but not weighting after
    invalid-case filtering. Observed complete-case stratum proportions are used
    for the correction, and original cohort weights are a separate sensitivity.
    This does not account for dependence through donor text shared across users.
    """
    if not rows:
        return {"n": 0, "estimate": None, "ci": None}
    groups = collections.defaultdict(list)
    for _, domain, value in rows:
        groups[domain].append(float(value))
    if fixed_weights is None:
        weights = {domain: len(vals) / len(rows) for domain, vals in groups.items()}
    else:
        if any(domain not in groups for domain in fixed_weights):
            raise ValueError("Cannot standardize an absent domain")
        weights = fixed_weights
    rng = np.random.default_rng(SEED)
    samples = np.zeros(draws)
    for domain in sorted(groups):
        vals = np.asarray(groups[domain], dtype=float)
        # Bounded memory even when the audit is run alongside GPU experiments.
        for start in range(0, draws, 250):
            size = min(250, draws - start)
            indices = rng.integers(0, len(vals), size=(size, len(vals)))
            samples[start:start + size] += weights[domain] * vals[indices].mean(axis=1)
    alpha = 1.0 - confidence
    bounds = np.quantile(samples, [alpha / 2, 1 - alpha / 2], method="linear")
    return {"n": len(rows), "estimate": float(sum(weights[d] * np.mean(v) for d, v in groups.items())),
            "ci": [float(x) for x in bounds], "confidence": confidence, "draws": draws,
            "seed": SEED, "rng": "numpy.default_rng.PCG64", "quantile": "linear",
            "domain_counts": {d: len(v) for d, v in sorted(groups.items())}, "domain_weights": weights,
            "unit": "user within target domain", "donor_dependency_adjusted": False}


def normal_ci(rows):
    vals = np.asarray([x[2] for x in rows], float)
    if len(vals) < 2:
        return None
    mean = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / math.sqrt(len(vals)))
    return {"n": len(vals), "mean": mean, "se": se, "lo": mean - 1.96 * se, "hi": mean + 1.96 * se}


def payload_user(rec):
    payload = rec.get("payload") or rec.get("request_payload") or {}
    for message in reversed(payload.get("messages", [])):
        if message.get("role") == "user":
            try:
                return json.loads(message["content"])
            except (json.JSONDecodeError, TypeError):
                return None
    return None


def extract_ranking(raw):
    if isinstance(raw, dict):
        if "ranking" in raw:
            return raw["ranking"]
        choices = raw.get("choices", [])
        if choices:
            return extract_ranking(choices[0].get("message", {}).get("content"))
        return None
    if isinstance(raw, str):
        try:
            return extract_ranking(json.loads(raw))
        except json.JSONDecodeError:
            return None
    return None


def graph_components(mapping):
    graph = collections.defaultdict(set)
    for user, donor in mapping.items():
        graph[user].add(donor)
        graph[donor].add(user)
    seen, components = set(), []
    for user in sorted(graph):
        if user in seen:
            continue
        stack, component = [user], []
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            component.append(node)
            stack.extend(graph[node] - seen)
        components.append(sorted(component))
    return components


def run(draws):
    OUT.mkdir(parents=True, exist_ok=True)
    print("SRES audit: loading frozen records", flush=True)
    users_raw = read(SOURCE / "users.json")
    users = [x["user_id"] if isinstance(x, dict) else x for x in users_raw]
    design = read(SOURCE / "design.json")
    labels = {x["user_id"]: x for x in design["labels"]}
    original_counts = collections.Counter(labels[u]["target_domain"] for u in users)
    original_weights = {d: n / len(users) for d, n in original_counts.items()}
    fresh, fresh_duplicates = records(SOURCE / "reader_records")
    v5, v5_duplicates = records(V5, lambda r: r.get("cohort") == "IO" and r.get("arm") in set(BASELINE.values()))
    if fresh_duplicates or v5_duplicates:
        dump(OUT / "duplicate_records.json", {"fresh": fresh_duplicates, "v5": v5_duplicates})
        raise ValueError("Duplicate user-arm records; explicit adjudication required before statistics")
    hybrid, stable_reuse, provenance = {}, {}, []
    for u in users:
        for arm in ARMS:
            new = fresh.get((u, arm))
            old = v5.get((u, BASELINE[arm])) if arm in BASELINE else None
            chosen = new
            reason = "fresh" if new else "missing"
            if (new is None or not new.get("valid")) and old is not None:
                chosen = old
                reason = "v5_after_fresh_invalid" if new else "v5_no_fresh_record"
            if chosen is not None:
                hybrid[(u, arm)] = chosen
            stable = old if old is not None else new
            if stable is not None:
                stable_reuse[(u, arm)] = stable
            provenance.append({"user_id": u, "target_domain": labels[u]["target_domain"], "arm": arm,
                "fresh_path": new.get("_path") if new else None, "fresh_valid": bool(new.get("valid")) if new else None,
                "v5_path": old.get("_path") if old else None, "v5_valid": bool(old.get("valid")) if old else None,
                "historical_selected_source": reason, "historical_selected_path": chosen.get("_path") if chosen else None,
                "historical_valid": bool(chosen.get("valid")) if chosen else None})
    csv_dump(OUT / "record_provenance.csv", provenance)
    print("SRES audit: reconstructing paired estimates and stratified intervals", flush=True)

    def values(source, u, arms, strict=False, ndcg=False):
        result = [metric(source.get((u, a)), labels[u]["target_alias"], strict) for a in arms]
        return None if any(x is None for x in result) else [x[1 if ndcg else 0] for x in result]

    def h1_rows(source, strict=False, cohort=users):
        result = []
        for u in cohort:
            v = values(source, u, ("M1", "M3", "M4", "D"), strict)
            if v is not None:
                result.append((u, labels[u]["target_domain"], sum(v[:3]) / 3 - v[3]))
        return result

    def pair_rows(source, a, b, strict=False, ndcg=False, cohort=users):
        result = []
        for u in cohort:
            v = values(source, u, (a, b), strict, ndcg)
            if v is not None:
                result.append((u, labels[u]["target_domain"], v[0] - v[1]))
        return result

    repeat_users = [u for u in users if (u, "M1r") in fresh]

    def h2_rows(source, strict=False):
        result, detail = [], []
        for u in repeat_users:
            v = values(source, u, ("M1", "M3", "M4", "M1r"), strict)
            if v is None:
                continue
            dispersion = sum(v[a] != v[b] for a, b in ((0, 1), (0, 2), (1, 2))) / 3
            repeat = float(v[0] != v[3])
            result.append((u, labels[u]["target_domain"], dispersion - repeat))
            r1, rr = source[(u, "M1")], source[(u, "M1r")]
            detail.append({"user_id": u, "target_domain": labels[u]["target_domain"], "summary_pairwise_hit_disagreement": dispersion,
                           "repeat_hit_disagreement": repeat, "difference": dispersion - repeat,
                           "repeat_ordered_top10_disagreement": float(r1.get("ranking") != rr.get("ranking")),
                           "M1_source": r1["_path"], "M1r_source": rr["_path"]})
        return result, detail

    h1 = h1_rows(hybrid)
    h2, h2_detail = h2_rows(hybrid)
    csv_dump(OUT / "h2_matched_repeat_users.csv", h2_detail)
    corrected = {"H1_own3_minus_donor": bootstrap(h1, draws=draws),
                 "H2_summary_minus_repeat_disagreement_same_users": bootstrap(h2, draws=draws),
                 "H1_original_domain_weight_sensitivity": bootstrap(h1, draws=draws, fixed_weights=original_weights),
                 "H2_interpretation": "Matched-repeat-subset estimand made explicit after results; not a new prospective confirmation.",
                 "H1_interpretation": "Average of three own variants minus donor M1; not a same-version user-identity intervention.",
                 "both_primary_confidence": 0.975,
                 "historical_PAP_deviation": "Original runner used unstratified 95% bootstrap and did not estimate the H2 difference directly."}
    dump(OUT / "corrected_primary.json", corrected)
    print("SRES audit: primary correction saved", flush=True)

    pairs = [("M1", "D"), ("M3", "D"), ("M4", "D"), ("M1", "M3"), ("M1", "M4"), ("M3", "M4"),
             ("M2", "M1"), ("E", "M1"), ("F", "M1"), ("F", "E"), ("M1", "N"), ("M1", "L0")]
    historical_contrasts = read(SOURCE / "contrasts.json")
    contrasts, provenance_comparison = {}, []
    for a, b in pairs:
        key = f"{a}-{b}"
        rows = pair_rows(hybrid, a, b)
        contrasts[key] = {"hr": bootstrap(rows, confidence=0.95, draws=draws),
                          "ndcg": bootstrap(pair_rows(hybrid, a, b, ndcg=True), confidence=0.95, draws=draws)}
        normal = normal_ci(rows)
        saved = historical_contrasts.get(key, {})
        provenance_comparison.append({"contrast": key, "recomputed_normal95": normal, "historical_json": saved,
            "normal95_max_abs_difference": max((abs(normal[k] - saved[k]) for k in ("mean", "se", "lo", "hi") if k in saved), default=None)})
    dump(OUT / "exploratory_contrasts.json", {"status": "Exploratory, unadjusted 95%; not added to the two-comparison primary family", "contrasts": contrasts})
    dump(OUT / "historical_contrast_provenance.json", {"comparison": provenance_comparison,
        "current_script_sha256": sha(SOURCE / "contrasts.py"), "historical_json_sha256": sha(SOURCE / "contrasts.json"),
        "finding": "Saved JSON includes se and normal-approximation intervals; current contrasts.py implements bootstrap and no se. Numerical reconstruction does not identify the original generator version."})

    sensitivity = {}
    common = [u for u in users if values(hybrid, u, ARMS[:-1]) is not None]
    for name, source, strict, cohort in [
            ("historical_hybrid_strict_zero", hybrid, True, users),
            ("historical_hybrid_common_valid_9arms", hybrid, False, common),
            ("fresh_only_valid", fresh, False, users),
            ("fresh_only_strict_zero", fresh, True, users),
            ("always_v5_baselines_valid", stable_reuse, False, users),
            ("always_v5_baselines_strict_zero", stable_reuse, True, users)]:
        h2s, _ = h2_rows(source, strict)
        sensitivity[name] = {"H1": bootstrap(h1_rows(source, strict, cohort), draws=draws),
            "M1_minus_D": bootstrap(pair_rows(source, "M1", "D", strict, cohort=cohort), confidence=0.95, draws=draws),
            "F_minus_M1": bootstrap(pair_rows(source, "F", "M1", strict, cohort=cohort), confidence=0.95, draws=draws),
            "H2_same_repeat_users": bootstrap([r for r in h2s if r[0] in set(cohort)], draws=draws)}
    dump(OUT / "sensitivity.json", {"analyses": sensitivity,
        "limitations": "Fresh-only subset was not randomly selected. Hybrid strict-zero retains historical source selection; always-v5 removes fresh-validity selection. Missing records are excluded, never silently scored zero."})

    means, metric_checks = {}, []
    old_means = read(SOURCE / "analysis.json")["means"]
    for arm in ARMS:
        vals = [metric(hybrid.get((u, arm)), labels[u]["target_alias"]) for u in users]
        vals = [v for v in vals if v is not None]
        means[arm] = {"n": len(vals), "hr": float(np.mean([v[0] for v in vals])) if vals else None,
                      "ndcg": float(np.mean([v[1] for v in vals])) if vals else None}
        saved = old_means.get(arm, {})
        metric_checks.append({"arm": arm, "matches_saved_mean": all(abs(means[arm][k] - saved[k]) < 1e-12 for k in ("n", "hr", "ndcg") if k in saved)})
    dump(OUT / "means_recomputed.json", {"means": means, "historical_mean_checks": metric_checks})

    donor = read(SOURCE / "donor.json")
    mapping = donor if isinstance(donor, dict) and all(isinstance(v, str) for v in donor.values()) else None
    if mapping is None:
        raise ValueError("Unknown donor.json schema; explicit inspection required")
    components = graph_components(mapping)
    donor_audit = {"users": len(mapping), "self_donors": sum(u == d for u, d in mapping.items()),
                   "same_target_domain": sum(labels[u]["target_domain"] == labels[d]["target_domain"] for u, d in mapping.items()),
                   "donor_unique_count": len(set(mapping.values())), "component_sizes": sorted(map(len, components)),
                   "component_count": len(components), "recipient_time_check": "not yet evaluated",
                   "bootstrap_limitation": "The prescribed user bootstrap ignores shared-text dependence. One donor component per domain supplies no within-domain cluster replication; component bootstrap cannot solve this by producing a degenerate interval."}
    prepared_path = ROOT / "runs/cross_domain_memory_use_v1/prepared/confirmation.json"
    prepared = {r["user_id"]: r for r in read(prepared_path)}
    chronology, time_eligible = [], []
    for u, d in mapping.items():
        recipient, donor_row = prepared[u], prepared[d]
        times = [e["timestamp"] for e in donor_row["source_evidence"]]
        violations = sum(t >= recipient["target_timestamp"] for t in times)
        chronology.append({"user_id": u, "donor_user_id": d,
            "recipient_target_timestamp": recipient["target_timestamp"],
            "donor_target_timestamp": donor_row["target_timestamp"],
            "donor_fact_count": len(times), "donor_facts_not_strict_before_recipient": violations,
            "time_eligible": violations == 0})
        if violations == 0:
            time_eligible.append(u)
    donor_audit["recipient_time_check"] = {"source": str(prepared_path.relative_to(ROOT)),
        "recipients_with_nonprior_donor_facts": sum(not r["time_eligible"] for r in chronology),
        "nonprior_donor_facts": sum(r["donor_facts_not_strict_before_recipient"] for r in chronology),
        "time_eligible_users": len(time_eligible),
        "meaning": "Chronology of facts underlying donor M1, not proof each late fact is expressed in the generated summary."}
    donor_audit["time_eligible_exploratory_M1_minus_D"] = bootstrap(pair_rows(hybrid, "M1", "D", cohort=time_eligible), confidence=0.95, draws=draws)
    csv_dump(OUT / "donor_chronology.csv", chronology)
    dump(OUT / "donor_audit.json", donor_audit)
    print("SRES audit: donor graph and chronology saved", flush=True)
    csv_dump(OUT / "donor_components.csv", [{"component": i, "user_id": u, "donor_user_id": mapping[u]} for i, comp in enumerate(components) for u in comp])

    # Count local records and their match to frozen request inventories. This is
    # deliberately not labelled an independent physical-server reconciliation.
    ledger = {"physical_server_log_reconciliation": False, "scope": "Local frozen requests and saved record files only", "stages": {}}
    for stage in ("writer", "reader"):
        request = read(SOURCE / f"{stage}_requests.json")
        request_map = {r["call_id"]: r for r in request}
        saved = [read(p) for p in sorted((SOURCE / f"{stage}_records").glob("*.json"))]
        ids = [r.get("call_id") for r in saved]
        ledger["stages"][stage] = {"planned_request_count": len(request), "saved_records": len(saved),
            "by_arm": dict(collections.Counter(r["arm"] for r in saved)),
            "invalid_by_arm": dict(collections.Counter(r["arm"] for r in saved if not r.get("valid"))),
            "unique_saved_call_ids": len(set(ids)), "duplicate_saved_call_ids": len(ids) - len(set(ids)),
            "unknown_saved_call_ids": sum(i not in request_map for i in ids)}
    exec_requests = read(SOURCE / "reader_requests_exec.json")
    ledger["reader_exec_requests"] = {"count": len(exec_requests), "by_arm": dict(collections.Counter(r["arm"] for r in exec_requests))}
    ledger["fresh_reader_new_arm_subtotal"] = sum(1 for (_, a) in fresh if a in {"M3", "M4", "D", "M1r"})
    ledger["fresh_reader_baseline_subtotal"] = sum(1 for (_, a) in fresh if a in BASELINE)
    ledger["provenance_by_arm"] = {a: dict(collections.Counter(r["historical_selected_source"] for r in provenance if r["arm"] == a)) for a in ARMS}
    dump(OUT / "call_ledger.json", ledger)

    original_reader_requests = read(SOURCE / "reader_requests.json")
    original_request_by = {(r["user_id"], r["arm"]): r for r in original_reader_requests}
    writer_records, writer_duplicates = records(SOURCE / "writer_records")
    assert not writer_duplicates, "Duplicate writer records require explicit adjudication"
    writer_checks = []
    for u in users:
        original_m1 = payload_user(original_request_by[(u, "M1")])["source_evidence"]
        for arm in ("M3", "M4"):
            wr = writer_records[(u, arm)]
            actual = payload_user(fresh[(u, arm)])["source_evidence"]
            expected = wr.get("summary") or original_m1
            writer_checks.append({"user_id": u, "arm": arm, "writer_valid": bool(wr.get("valid")),
                "raw_response_present": wr.get("raw_response") is not None,
                "finish_reason": wr.get("finish_reason"), "transport_error": wr.get("error"),
                "validation_error": wr.get("validation_error"), "fallback_expected": not bool(wr.get("summary")),
                "reader_payload_matches_expected": actual == expected,
                "reader_text_equals_M1": actual == original_m1})
    no_fallback_users = [u for u in users if all(writer_records[(u, a)].get("summary") for a in ("M3", "M4"))]
    no_fallback_h2, _ = h2_rows(hybrid)
    writer_audit = {"records": len(writer_records), "by_arm": {},
        "no_fallback_user_count": len(no_fallback_users),
        "no_fallback_exploratory_H1": bootstrap(h1_rows(hybrid, cohort=no_fallback_users), draws=draws),
        "no_fallback_exploratory_H2": bootstrap([r for r in no_fallback_h2 if r[0] in set(no_fallback_users)], draws=draws),
        "no_fallback_exploratory_M1_minus_M4": bootstrap(pair_rows(hybrid, "M1", "M4", cohort=no_fallback_users), confidence=0.95, draws=draws),
        "interpretation": "No-fallback subset is selected by historical execution success, not randomized; it cannot restore a prospective complete experiment."}
    for arm in ("M3", "M4"):
        checks = [r for r in writer_checks if r["arm"] == arm]
        writer_audit["by_arm"][arm] = {"records": len(checks), "writer_invalid": sum(not r["writer_valid"] for r in checks),
            "raw_responses": sum(r["raw_response_present"] for r in checks),
            "fallback_count": sum(r["fallback_expected"] for r in checks),
            "reader_text_equals_M1": sum(r["reader_text_equals_M1"] for r in checks),
            "payload_mismatches": sum(not r["reader_payload_matches_expected"] for r in checks),
            "transport_errors": dict(collections.Counter(r["transport_error"] for r in checks if r["transport_error"])),
            "finish_reasons": dict(collections.Counter(str(r["finish_reason"]) for r in checks if r["raw_response_present"]))}
    csv_dump(OUT / "writer_fallback_provenance.csv", writer_checks)
    dump(OUT / "writer_fallback_audit.json", writer_audit)
    donor_payload_checks = []
    for u in users:
        actual = payload_user(fresh[(u, "D")])["source_evidence"]
        expected = payload_user(original_request_by[(mapping[u], "M1")])["source_evidence"]
        donor_payload_checks.append({"user_id": u, "donor_user_id": mapping[u], "payload_matches_donor_M1": actual == expected})
    csv_dump(OUT / "donor_payload_checks.csv", donor_payload_checks)
    donor_audit["actual_donor_payload_checks"] = {"checked": len(donor_payload_checks),
        "mismatches": sum(not r["payload_matches_donor_M1"] for r in donor_payload_checks)}
    dump(OUT / "donor_audit.json", donor_audit)

    response_checks = []
    for scope, recs in (("SRES_fresh", fresh), ("v5_baselines", v5)):
        for rec in recs.values():
            ranking = extract_ranking(rec.get("raw_response"))
            parsed = isinstance(ranking, list)
            body = payload_user(rec)
            allowed = {x["alias"] for x in (body or {}).get("candidates", [])}
            format_ok = parsed and len(ranking) == 10 and len(set(ranking)) == 10 and set(ranking) <= allowed
            independent_valid = bool(format_ok and rec.get("finish_reason") == "stop")
            response_checks.append({"scope": scope, "path": rec["_path"], "raw_available": rec.get("raw_response") is not None,
                "candidate_payload_available": bool(allowed), "independent_valid": independent_valid,
                "stored_valid": bool(rec.get("valid")), "validity_matches": independent_valid == bool(rec.get("valid")),
                "valid_ranking_matches": ranking == rec.get("ranking") if independent_valid else None})
    csv_dump(OUT / "response_validation.csv", response_checks)
    response_summary = {scope: {"records": len(rs), "missing_raw": sum(not r["raw_available"] for r in rs),
        "missing_candidate_payload": sum(not r["candidate_payload_available"] for r in rs),
        "validity_discrepancies": sum(not r["validity_matches"] for r in rs),
        "valid_ranking_discrepancies": sum(r["valid_ranking_matches"] is False for r in rs)}
        for scope in ("SRES_fresh", "v5_baselines") if (rs := [r for r in response_checks if r["scope"] == scope])}
    dump(OUT / "response_validation_summary.json", response_summary)
    print("SRES audit: response checks saved; hashing source records", flush=True)

    freeze = read(SOURCE / "FREEZE.json")
    freeze_checks = {p: {"expected": h, "observed": sha(ROOT / p), "matches": sha(ROOT / p) == h} for p, h in freeze["files"].items()}
    source_paths = sorted(set([p for p in SOURCE.glob("*") if p.is_file()] + list((SOURCE / "reader_records").glob("*.json")) +
                             list((SOURCE / "writer_records").glob("*.json")) + [prepared_path] + [ROOT / r["_path"] for r in v5.values()]))
    manifest = {str(p.relative_to(ROOT)): sha(p) for p in source_paths}
    dump(OUT / "input_manifest.json", {"files": manifest, "freeze_checks": freeze_checks, "audit_script_sha256": sha(__file__),
        "python": sys.executable, "numpy_version": np.__version__, "model_calls": 0})

    def fmt(result, scale=100):
        if result["n"] == 0:
            return "no estimable records"
        return f"n={result['n']}: {scale*result['estimate']:+.4f} [{scale*result['ci'][0]:+.4f}, {scale*result['ci'][1]:+.4f}]"
    h2n = len(h2_detail)
    repeat0 = sum(r["repeat_hit_disagreement"] for r in h2_detail)
    zero_upper = 1 - 0.05 ** (1 / h2n) if h2n and repeat0 == 0 else None
    report = f"""# SRES offline statistical and provenance revision v2

This is a retrospective, zero-model-call audit. Original frozen files are not modified. The corrected intervals do not turn reused data into an independent or newly preregistered confirmation.

## Main correction

- H1 own3 minus donor M1, target-domain-stratified 97.5% interval, HR percentage points: {fmt(corrected['H1_own3_minus_donor'])}.
- H2 within the same repeat subset, summary-pair hit disagreement minus repeat hit disagreement, stratified 97.5% interval, percentage points: {fmt(corrected['H2_summary_minus_repeat_disagreement_same_users'])}.
- The original PAP specified domain stratification and 97.5% intervals for two primary comparisons. The original runner instead used unstratified 95% intervals and did not estimate H2's direct difference. H2's matched-subset definition is an explicit retrospective clarification.
- H1 averages three own representations against one donor representation. It does not isolate user identity at a fixed representation.

## Exploratory contrasts

- Same-version M1 minus donor, stratified unadjusted 95% interval, HR percentage points: {fmt(contrasts['M1-D']['hr'])}.
- Facts minus M1, same interval: {fmt(contrasts['F-M1']['hr'])}.
- M1 minus M4, same interval: {fmt(contrasts['M1-M4']['hr'])}.
- Extractive minus M1, same interval: {fmt(contrasts['E-M1']['hr'])}.

## Provenance and interpretation

- All {sum(x['matches_saved_mean'] for x in metric_checks)}/{len(metric_checks)} historical arm means are reproduced from rankings and target aliases. Independent raw-response and output-format checks are separately reported in response_validation_summary.json.
- Local reader files: {ledger['stages']['reader']['saved_records']}; new-arm subtotal: {ledger['fresh_reader_new_arm_subtotal']}; fresh baseline subtotal: {ledger['fresh_reader_baseline_subtotal']}. The earlier 2,720 figure is the new-arm subtotal, not total SRES reader records. Physical-server reconciliation remains unverified.
- Writer records are attempted-call records, not all successful model responses. M3 has {writer_audit['by_arm']['M3']['writer_invalid']} failures and M4 has {writer_audit['by_arm']['M4']['writer_invalid']} failures. The actual downstream fallback text is checked in writer_fallback_audit.json; these execution failures must not be called evidence of stable rewriting or content degradation.
- Historical hybrid source choices, including substitution after invalid new output, are exported per record. Sensitivities separate fresh-only, always-v5 baselines, common-valid, and strict-zero analyses. Missing output is not treated as observed failure.
- Current contrasts.py cannot generate the saved contrasts.json schema: the artifact contains normal-approximation SE fields while the script implements bootstrap. Numerical reconstruction of normal intervals does not recover the original script version.
- Donor graph has {len(components)} connected components with sizes {sorted(map(len, components))}. The prescribed user bootstrap does not address this shared-source dependence. A component bootstrap has insufficient clusters within target domain and would not provide a valid repair.
- {donor_audit['recipient_time_check']['recipients_with_nonprior_donor_facts']} recipients have {donor_audit['recipient_time_check']['nonprior_donor_facts']} underlying donor facts that are not strictly earlier than the recipient target. This is an eligibility mismatch, not proof those facts are all included in the summary. The time-eligible subset sensitivity is exploratory.
- Same-text hit disagreements in the matched H2 subset: {int(repeat0)}/{h2n}. When zero, the one-sided exact 95% binomial upper bound is {zero_upper}; this is an iid Bernoulli reference, not proof that all reader randomness is absent.
- M4 is one profile-instruction rewrite. No human labels or validated pure-style manipulation are introduced here.

## Remaining limits

No independent cohort, no model calls, no human factuality labels, no causal mechanism identification, no physical server-log reconciliation, and no valid donor-component population interval are added by this audit. All exploratory contrast intervals remain unadjusted and must not be presented as members of the original two-test primary family.
"""
    (OUT / "audit_report.md").write_text(report)
    dump(OUT / "status.json", {"status": "completed_offline_statistical_revision", "model_calls": 0,
        "frozen_hashes_match": all(x["matches"] for x in freeze_checks.values()),
        "remaining": ["physical server logs not independently reconciled", "donor dependence unresolved", "original contrasts generator version unknown"]})
    print(json.dumps({"output": str(OUT), "primary": corrected, "ledger": ledger}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    if args.draws != 10000:
        parser.error("The frozen audit correction uses exactly 10,000 bootstrap draws")
    run(args.draws)
