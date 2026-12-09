#!/usr/bin/env python3
"""Offline analysis for the independently registered continuation.

This script imports the frozen original analyzer rather than reimplementing its
primary estimands. It never calls a model, repairs a response, retries a request,
or modifies either run. Incomplete or failed diagnostic families have no effect
estimate. The original failed positive-control stage remains in the audit trail.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "runs/memory_independent_confirmation_v1"
CONTINUATION = ROOT / "runs/memory_independent_continuation_v1"
OUT = ROOT / "reports/memory_independent_continuation_v1"
CORE_ARMS = ("F", "N", "M1", "M3", "M4", "D1", "M1r")
PRACTICAL_THRESHOLD = 0.01


def load(path):
    return json.loads(Path(path).read_text())


def optional(path, default=None):
    return load(path) if Path(path).exists() else default


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def original_analyzer():
    path = ROOT / "scripts/analyze_memory_independent_v1.py"
    spec = importlib.util.spec_from_file_location("frozen_independent_analyzer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import frozen analyzer: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_records(run):
    records, errors = [], []
    for path in sorted((run / "records").glob("*.json")):
        try:
            record = load(path)
            if not isinstance(record, dict):
                raise ValueError("record is not a JSON object")
            records.append(record)
        except (OSError, ValueError, TypeError) as exc:
            errors.append({"file": str(path.relative_to(ROOT)), "error": str(exc)})
    return records, errors


def load_attempts(run):
    path = run / "attempts.jsonl"
    attempts, errors = [], []
    if not path.exists():
        return attempts, errors
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("attempt is not a JSON object")
            attempts.append(row)
        except (ValueError, TypeError) as exc:
            errors.append({"file": str(path.relative_to(ROOT)), "line": number,
                           "error": str(exc)})
    return attempts, errors


def check_freeze(run):
    path = run / "FREEZE.json"
    if not path.exists():
        return {"status": "MISSING", "file": str(path.relative_to(ROOT)),
                "checked": 0, "issues": ["freeze manifest missing"]}
    manifest = load(path)
    issues = []
    files = manifest.get("files", {})
    if not isinstance(files, dict) or not files:
        return {"status": "INVALID", "checked": 0,
                "issues": ["freeze manifest has no file hash mapping"]}
    for name, expected in files.items():
        source = ROOT / name
        if not source.is_file():
            issues.append({"file": name, "error": "missing"})
            continue
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != expected:
            issues.append({"file": name, "expected": expected, "actual": actual})
    return {"status": "PASS" if not issues else "FAIL", "checked": len(files),
            "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "issues": issues}


def record_key(record):
    return (record.get("model"), record.get("stage"), record.get("user_id"),
            record.get("arm"), record.get("repeat"))


def counted_duplicates(values):
    return {str(key): value for key, value in Counter(values).items() if value > 1}


def stage_state(run, name):
    return optional(run / "stages" / (name + ".result.json"))


def stage_gate(run, name, records, expected, expected_cells):
    """Gate on the frozen stage result AND complete unique observed cells."""
    result = stage_state(run, name)
    cells = [(r.get("user_id"), r.get("arm")) for r in records]
    reasons = []
    if result is None:
        reasons.append("stage_result_missing")
    elif not result.get("passed", False):
        reasons.append("stage_did_not_pass")
    if result is not None and (result.get("expected") != expected or result.get("actual") != expected):
        reasons.append("declared_stage_counts_do_not_match_registered_family")
    if len(records) != expected:
        reasons.append("record_count_incomplete")
    if len(set(cells)) != len(cells):
        reasons.append("duplicate_user_arm_cells")
    if set(cells) != set(expected_cells):
        reasons.append("user_arm_cells_do_not_match_registered_family")
    if any(r.get("execution_unknown", False) for r in records):
        reasons.append("unknown_execution")
    return {"passed": not reasons, "expected_records": expected,
            "observed_records": len(records), "reasons": reasons,
            "stage_result": result}


def normalized_metric(analyzer, record, target):
    value = analyzer.metric(record, target)
    if isinstance(value, dict):
        return {name: value[name] for name in ("hr", "ndcg", "rank")}
    hr, ndcg, rank = value
    return {"hr": hr, "ndcg": ndcg, "rank": rank}


def target_alias(label):
    return next(c["alias"] for c in label["candidates"]
                if c["item_id"] == label["target_item_id"])


def audit(analyzer, sources, attempts, errors):
    records = [r for rows in sources.values() for r in rows]
    all_attempts = [r for rows in attempts.values() for r in rows]
    call_ids = [r.get("call_id") for r in records]
    attempt_ids = [r.get("call_id") for r in all_attempts]
    missing_ids = sum(value is None for value in call_ids + attempt_ids)
    parser_issues = []
    parser_checked = 0
    for record in records:
        # Writers have a different schema. Only reader outputs have aliases.
        if record.get("stage") not in {"core", "technical", "layout", "positive", "positive_v2"}:
            continue
        try:
            valid, ranking = analyzer.independent_validity(record)
            parser_checked += 1
            if bool(valid) != bool(record.get("valid")) or (
                    valid and ranking != record.get("ranking")):
                parser_issues.append({"call_id": record.get("call_id"),
                                      "error": "independent parser disagrees with stored output"})
        except Exception as exc:
            parser_issues.append({"call_id": record.get("call_id"), "error": str(exc)})
    original_freeze = check_freeze(ORIGINAL)
    continuation_freeze = check_freeze(CONTINUATION)
    record_ids = set(call_ids) - {None}
    started_ids = set(attempt_ids) - {None}
    duplicate_calls = counted_duplicates(call_ids)
    duplicate_attempts = counted_duplicates(attempt_ids)
    duplicate_cells = counted_duplicates(record_key(r) for r in records)
    unknown = [r.get("call_id") for r in records if r.get("execution_unknown", False)]
    missing_records = sorted(started_ids - record_ids)
    no_attempt = sorted(record_ids - started_ids)
    without_reconciliation = [r.get("call_id") for r in records
                              if not r.get("physical_record_reconciled", False)]
    issues = bool(errors or missing_ids or duplicate_calls or duplicate_attempts or
                  duplicate_cells or unknown or missing_records or no_attempt or
                  parser_issues or without_reconciliation or
                  original_freeze["status"] != "PASS" or
                  continuation_freeze["status"] != "PASS")
    return {
        "status": "PASS" if not issues else "REQUIRES_REVIEW",
        "record_count": len(records), "attempt_count": len(all_attempts),
        "unique_call_ids": len(record_ids), "missing_call_id_count": missing_ids,
        "by_run": {name: {"records": len(rows), "attempts": len(attempts[name]),
                          "by_stage": dict(Counter(r.get("stage") for r in rows))}
                   for name, rows in sources.items()},
        "duplicate_record_call_ids": duplicate_calls,
        "duplicate_attempt_call_ids": duplicate_attempts,
        "duplicate_logical_cells": duplicate_cells,
        "attempts_without_records": missing_records,
        "records_without_attempts": no_attempt,
        "unknown_execution_call_ids": unknown,
        "runner_physical_receipt_reconciled_count": len(records) - len(without_reconciliation),
        "without_runner_physical_reconciliation": without_reconciliation,
        "receipt_audit_scope": "Runner reconciliation flags and saved records; this analyzer does not independently reread global physical server logs.",
        "independent_reader_parser_checked": parser_checked,
        "independent_reader_parser_issues": parser_issues,
        "file_read_errors": errors,
        "original_freeze": original_freeze,
        "continuation_freeze": continuation_freeze,
        "historical_original_global_log_reconciliation": "Not established by this continuation audit.",
    }


def positive_analysis(analyzer, records):
    case_file = CONTINUATION / "positive_control_v2" / "cases.json"
    cases = optional(case_file, [])
    if isinstance(cases, dict):
        cases = cases.get("cases", [])
    labels = {row["user_id"]: row for row in cases}
    selected = [r for r in records if r.get("stage") == "positive_v2"
                and r.get("model") == analyzer.QWEN]
    cells = {(uid, arm) for uid in labels for arm in ("MATCH", "MISMATCH")}
    gate = stage_gate(CONTINUATION, "positive_v2", selected, 190, cells)
    if len(cases) != 95 or len(labels) != 95 or any(
            len(row.get("matching_aliases", [])) != 10 or
            len(set(row.get("matching_aliases", []))) != 10 or
            len(row.get("candidates", [])) != 50 or
            len({c["alias"] for c in row.get("candidates", [])}) != 50 or
            not set(row.get("matching_aliases", [])).issubset({c["alias"] for c in row.get("candidates", [])})
            for row in labels.values()):
        gate["passed"] = False
        gate["reasons"].append("expected_95_cases_with_10_matching_aliases_each")
    result = {
        "status": "COMPLETE" if gate["passed"] else "NOT_ESTIMABLE",
        "gate": gate,
        "estimand": "MATCH minus MISMATCH in fraction of returned top10 aliases belonging to the fixed matching group of ten candidates.",
        "not_target_recommendation_metrics": True,
        "interpretation_limit": "Synthetic group-preference responsiveness and output compliance; not real-user personalization or a mechanism of summary degradation.",
    }
    if not gate["passed"]:
        return result
    by = {(r["user_id"], r["arm"]): r for r in selected}
    valid = [uid for uid in labels if all(by[uid, arm].get("valid", False)
                                        for arm in ("MATCH", "MISMATCH"))]
    policies = {}
    for policy, users in (("strict_zero", sorted(labels)), ("common_valid", sorted(valid))):
        fractions = {}
        for uid in users:
            matching = set(labels[uid]["matching_aliases"])
            for arm in ("MATCH", "MISMATCH"):
                record = by[uid, arm]
                fractions[uid, arm] = (sum(alias in matching for alias in record["ranking"]) / 10
                                       if record.get("valid", False) else 0.0)
        differences = [fractions[uid, "MATCH"] - fractions[uid, "MISMATCH"] for uid in users]
        policies[policy] = {
            "n": len(users),
            "matching_group_fraction": {
                arm: (sum(fractions[uid, arm] for uid in users) / len(users) if users else None)
                for arm in ("MATCH", "MISMATCH")},
            "MATCH_minus_MISMATCH": analyzer.paired_case_ci(differences, level=.95)
            if differences else {"status": "NOT_ESTIMABLE_NO_COMMON_VALID_CASES"},
        }
    result["policies"] = policies
    result["invalid_by_arm"] = dict(Counter(r["arm"] for r in selected if not r.get("valid", False)))
    return result


def layout_analysis(analyzer, records, labels):
    selected = [r for r in records if r.get("stage") == "layout"
                and r.get("model") == analyzer.QWEN]
    cells = {(uid, arm) for uid in labels for arm in ("LINE", "PARAGRAPH")}
    gate = stage_gate(CONTINUATION, "layout", selected, 392, cells)
    result = {
        "status": "COMPLETE" if gate["passed"] else "NOT_ESTIMABLE",
        "gate": gate, "contrast": "PARAGRAPH minus LINE",
        "interpretation_limit": "Presentation intervention on the registered source records; changes can affect tokenization, position, or attention, so this does not isolate pure style or an internal mechanism.",
    }
    if not gate["passed"]:
        return result, []
    by = {(r["user_id"], r["arm"]): r for r in selected}
    metrics, rows = {}, []
    for (uid, arm), record in by.items():
        values = normalized_metric(analyzer, record, target_alias(labels[uid]))
        metrics[uid, arm] = values
        rows.append({"family": "layout", "model": analyzer.QWEN, "user_id": uid,
                     "arm": arm, "target_domain": labels[uid]["target_domain"],
                     "valid": bool(record.get("valid", False)), **values})
    common = [uid for uid in labels if all(by[uid, arm].get("valid", False)
                                         for arm in ("LINE", "PARAGRAPH"))]
    policies = {}
    for policy, users in (("strict_zero", sorted(labels)), ("common_valid", sorted(common))):
        policies[policy] = {
            "n": len(users),
            "means": {arm: {name: sum(metrics[uid, arm][name] for uid in users) / len(users)
                             if users else None for name in ("hr", "ndcg")}
                      for arm in ("LINE", "PARAGRAPH")},
            "PARAGRAPH_minus_LINE": {
                name: analyzer.interval({uid: metrics[uid, "PARAGRAPH"][name] -
                                         metrics[uid, "LINE"][name] for uid in users}, labels, level=.95)
                for name in ("hr", "ndcg")},
            "hit_changes": sum(metrics[uid, "PARAGRAPH"]["hr"] !=
                               metrics[uid, "LINE"]["hr"] for uid in users),
            "ordered_top10_common_valid_n": len(common),
            "ordered_top10_changes_common_valid": sum(by[uid, "PARAGRAPH"]["ranking"] !=
                                                       by[uid, "LINE"]["ranking"] for uid in common),
        }
    result["policies"] = policies
    result["invalid_by_arm"] = dict(Counter(r["arm"] for r in selected if not r.get("valid", False)))
    return result, rows


def bounds(estimate):
    ci = estimate.get("ci") if isinstance(estimate, dict) else None
    if isinstance(ci, (list, tuple)) and len(ci) == 2 and all(x is not None for x in ci):
        return float(ci[0]), float(ci[1])
    return None


def assess_model(result):
    if result.get("status") != "COMPLETE":
        return {"status": "NOT_ESTIMABLE_INCOMPLETE_FAMILY"}
    policies = result["policies"]
    names = ("strict_zero", "common_valid", "no_writer_fallback_common_valid")
    h1 = {name: bounds(policies.get(name, {}).get("H1_M1_minus_D1")) for name in names}
    h2 = {name: bounds(policies.get(name, {}).get("H2_variant_minus_repeat_disagreement")) for name in names}
    if all(value is not None and value[0] > 0 for value in h2.values()):
        rewrite_status = "POSITIVE_ACROSS_REGISTERED_SENSITIVITIES"
    elif h2["strict_zero"] is not None and h2["strict_zero"][0] > 0:
        rewrite_status = "STRICT_ZERO_POSITIVE_SENSITIVITY_DEPENDENT"
    else:
        rewrite_status = "POSITIVE_EXCESS_DISAGREEMENT_NOT_ESTABLISHED"
    if all(value is not None and value[0] > 0 for value in h1.values()):
        personal_status = "POSITIVE_OWN_MINUS_DONOR_ACROSS_REGISTERED_SENSITIVITIES"
    elif all(value is not None and value[1] < 0 for value in h1.values()):
        personal_status = "NEGATIVE_OWN_MINUS_DONOR_ACROSS_REGISTERED_SENSITIVITIES"
    else:
        personal_status = "DIRECTION_NOT_ESTABLISHED_ACROSS_REGISTERED_SENSITIVITIES"
    practical_excluded = all(value is not None and value[1] < PRACTICAL_THRESHOLD for value in h1.values())
    raw_summary = {name: bounds(policies.get(name, {}).get("secondary", {}).get("F-M1", {}).get("ndcg"))
                   for name in names}
    return {
        "status": "ASSESSED", "primary_family_confidence": .975,
        "practical_threshold_absolute": PRACTICAL_THRESHOLD,
        "H1_personalization": {"status": personal_status, "ci_by_policy": h1,
            "positive_gain_of_0_01_excluded_across_policies": practical_excluded,
            "equivalence_claim": False,
            "interpretation": "An upper CI below +0.01 bounds the positive own-summary advantage in this setting; it is not two-sided equivalence and does not exclude harm."},
        "H2_rewrite_disagreement": {"status": rewrite_status, "ci_by_policy": h2,
            "interpretation": "Excess hit disagreement under registered rewrites relative to same-payload repetition; not accuracy gain, semantic equivalence, or a pure-style effect."},
        "secondary_raw_minus_summary_ndcg": {
            "confidence": .95, "multiplicity_adjusted": False, "ci_by_policy": raw_summary,
            "positive_across_sensitivities": all(value is not None and value[0] > 0 for value in raw_summary.values())},
    }


def main():
    analyzer = original_analyzer()
    labels = {row["user_id"]: row for row in load(ORIGINAL / "prepared/confirmation.json")}
    fallbacks = load(ORIGINAL / "writer_fallbacks.json")
    if len(labels) != 196:
        raise RuntimeError("The registered 196-user cohort is not intact")
    sources, attempts, errors = {}, {}, []
    for name, run in (("original", ORIGINAL), ("continuation", CONTINUATION)):
        sources[name], record_errors = load_records(run)
        attempts[name], attempt_errors = load_attempts(run)
        errors.extend(record_errors + attempt_errors)
    records = sources["original"] + sources["continuation"]
    integrity = audit(analyzer, sources, attempts, errors)
    by, metrics, rows = {}, {}, []
    for record in records:
        by[record_key(record)] = record
        if record.get("stage") != "core" or record.get("user_id") not in labels:
            continue
        uid, model, arm = record["user_id"], record["model"], record["arm"]
        values = normalized_metric(analyzer, record, target_alias(labels[uid]))
        row = {"model": model, "user_id": uid, "arm": arm,
               "valid": bool(record.get("valid", False)),
               "target_domain": labels[uid]["target_domain"], **values}
        metrics[model, uid, arm] = row
        rows.append({"family": "core", **row})
    models = {}
    previous_run = analyzer.RUN
    try:
        for name, model, run in (("Qwen", analyzer.QWEN, ORIGINAL),
                                 ("Mistral", analyzer.MISTRAL, CONTINUATION)):
            analyzer.RUN = run
            selected = [r for r in records if r.get("stage") == "core" and r.get("model") == model]
            gate = stage_gate(run, "qwen_core" if name == "Qwen" else "mistral_core",
                              selected, 1372, {(uid, arm) for uid in labels for arm in CORE_ARMS})
            if gate["passed"]:
                models[name] = analyzer.model_analysis(model, labels, metrics, by, records, fallbacks)
            else:
                models[name] = {"status": "NOT_ESTIMABLE_INCOMPLETE_FAMILY"}
            models[name]["family_gate"] = gate
    finally:
        analyzer.RUN = previous_run
    positive = positive_analysis(analyzer, records)
    layout, layout_rows = layout_analysis(analyzer, records, labels)
    rows.extend(layout_rows)
    old_positive = [r for r in sources["original"] if r.get("stage") == "positive"]
    analysis = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Independent new-user replication within the original IO domain pair, positive-injected 50-candidate conditional ranking; not natural retrieval or a new domain-pair replication.",
        "cohort_n": len(labels), "models": models, "layout": layout,
        "positive_control_v2": positive,
        "original_partial_positive_control": {
            "status": "NOT_ESTIMABLE_FAILED_STAGE_RETAINED",
            "stage_result": stage_state(ORIGINAL, "positive"),
            "observed_records": len(old_positive),
            "invalid_by_arm": dict(Counter(r["arm"] for r in old_positive if not r.get("valid", False))),
            "effect_estimate": None,
            "interpretation": "Retained as a failed output-format control; not pooled with the revised control and not evidence that text cannot guide ranking."},
        "integrity_status": integrity["status"],
    }
    model_claims = {name: assess_model(result) for name, result in models.items()}
    complete = all(result.get("status") == "COMPLETE" for result in models.values())
    all_stages_complete = complete and layout["status"] == "COMPLETE" and positive["status"] == "COMPLETE"
    claims = {
        "created_utc": analysis["created_utc"],
        "status": ("COMPLETE" if all_stages_complete else "PARTIAL")
                  if integrity["status"] == "PASS" else "INTEGRITY_REVIEW_REQUIRED",
        "inference_requires_integrity_pass": True,
        "integrity_status": integrity["status"], "models": model_claims,
        "both_reader_families_complete": complete,
        "all_registered_continuation_families_complete": all_stages_complete,
        "rewrite_sensitivity_supported_in_both_readers": complete and all(
            result.get("H2_rewrite_disagreement", {}).get("status") ==
            "POSITIVE_ACROSS_REGISTERED_SENSITIVITIES" for result in model_claims.values()),
        "unified_mechanism_established": False,
        "pure_style_effect_established": False,
        "summary_factuality_human_verified": False,
        "own_donor_equivalence_established": False,
        "new_domain_pair_replication": False,
        "required_reporting": [
            "Report primary 97.5% intervals separately from exploratory 95% intervals.",
            "Compare intervals with zero and the prespecified absolute 0.01 practical threshold.",
            "A missing or failed stage is not a negative-effect result.",
            "Show strict-zero, common-valid, and no-writer-fallback sensitivities without selecting the favorable policy.",
            "Summary rewriting can change content, length, tokenization and wording; no verified semantic-equivalence or unified causal mechanism claim.",
            "Synthetic matching-group responsiveness is not real-user preference transfer.",
            "Do not pool the stopped original synthetic control with positive_control_v2.",
        ],
        "source_files": {"analysis": str((OUT / "analysis.json").relative_to(ROOT)),
                         "integrity": str((OUT / "integrity.json").relative_to(ROOT))},
    }
    write(OUT / "integrity.json", integrity)
    write(OUT / "analysis.json", analysis)
    write(OUT / "claim_assessment.json", claims)
    OUT.mkdir(parents=True, exist_ok=True)
    columns = ("family", "model", "user_id", "target_domain", "arm", "valid", "hr", "ndcg", "rank")
    temporary = OUT / "per_user.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda row: (row["family"], row["model"], row["user_id"], row["arm"])))
    temporary.replace(OUT / "per_user.csv")
    print(json.dumps({"status": claims["status"], "integrity": integrity["status"],
                      "records": len(records), "models": {name: result["status"] for name, result in models.items()},
                      "layout": layout["status"], "positive_v2": positive["status"],
                      "output": str(OUT)}, ensure_ascii=False))
    if integrity["status"] != "PASS":
        raise RuntimeError("Continuation integrity check failed; inspect integrity.json before any further stage")


if __name__ == "__main__":
    main()
