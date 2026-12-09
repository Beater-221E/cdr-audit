#!/usr/bin/env python3
"""Independently audit the frozen, at-most-376-call measurement pilot.

This script is deliberately offline and uses only the standard library. It does
not invoke a model, retry a request, impute a ranking, or change a study plan.
The analysis reparses raw_output; the runner's valid/ranking fields are audited
as assertions rather than accepted as the measurement ground truth.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPECTED_COUNTS = {"technical": 16, "format": 360}
ARM_K = {"F10": 10, "F20": 20, "M10": 10, "M20": 20}
CSV_FIELDS = [
    "call_id", "stage", "user_id", "arm", "repeat", "requested_k",
    "target_domain", "target_cf_rank", "bucket", "target_alias",
    "valid_independent", "runner_valid", "validity_agreement",
    "ranking_agreement", "invalid_reasons", "finish_reason", "http_status",
    "target_rank", "rank_censored", "rank_lower_bound", "censoring_reason",
    "hit10", "hit20", "ndcg10", "elapsed_seconds", "request_sha256",
    "record_sha256",
]


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def aliases_from_payload(payload: Any) -> set[str]:
    """Find the actual candidate aliases in the frozen request, not its labels."""
    found: list[tuple[str, ...]] = []

    def walk(value: Any) -> None:
        if isinstance(value, dict):
            candidates = value.get("candidates")
            if isinstance(candidates, list) and candidates:
                if all(isinstance(x, dict) and isinstance(x.get("alias"), str)
                       for x in candidates):
                    found.append(tuple(x["alias"] for x in candidates))
            for key, nested in value.items():
                if key != "candidates":
                    walk(nested)
        elif isinstance(value, list):
            for nested in value:
                walk(nested)
        elif isinstance(value, str) and value.lstrip().startswith(("{", "[")):
            try:
                nested = json.loads(value)
            except (ValueError, TypeError):
                return
            walk(nested)

    walk(payload)
    if not found:
        raise ValueError("No candidate aliases found in request payload")
    if any(len(x) != 50 or len(set(x)) != 50 for x in found):
        raise ValueError("Every supplied candidate list must contain 50 unique aliases")
    if any(set(x) != set(found[0]) for x in found[1:]):
        raise ValueError("Ambiguous candidate lists in frozen request")
    return set(found[0])


def read_inputs(request_path: Path, label_path: Path) -> tuple[list[dict], dict]:
    requests = []
    for line_number, line in enumerate(request_path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Request line {line_number} is not an object")
            requests.append(row)
    counts = Counter(x.get("stage") for x in requests)
    if dict(counts) != EXPECTED_COUNTS:
        raise ValueError(f"Frozen request counts differ from 16+360: {dict(counts)}")
    identifiers: set[str] = set()
    schedule = defaultdict(set)
    for row in requests:
        call_id = row.get("call_id")
        if not isinstance(call_id, str) or not call_id or Path(call_id).name != call_id:
            raise ValueError("Invalid call_id in frozen requests")
        if call_id in identifiers:
            raise ValueError(f"Duplicate call_id: {call_id}")
        identifiers.add(call_id)
        if row.get("arm") not in ARM_K or row.get("requested_k") != ARM_K[row["arm"]]:
            raise ValueError(f"Arm/requested_k disagreement: {call_id}")
        if row.get("repeat") not in (1, 2):
            raise ValueError(f"Unexpected repeat: {call_id}")
        if not isinstance(row.get("request_sha256"), str):
            raise ValueError(f"Missing request hash: {call_id}")
        key = (row["stage"], row["user_id"])
        treatment = (row["arm"], row["repeat"])
        if treatment in schedule[key]:
            raise ValueError(f"Duplicate scheduled treatment: {key}, {treatment}")
        schedule[key].add(treatment)
        row["_aliases"] = aliases_from_payload(row["payload"])
    technical_schedule = {(arm, 1) for arm in ARM_K}
    format_schedule = {("F10", 1), ("F10", 2), ("F20", 1),
                       ("M10", 1), ("M10", 2), ("M20", 1)}
    for (stage, user_id), treatments in schedule.items():
        expected = technical_schedule if stage == "technical" else format_schedule
        if treatments != expected:
            raise ValueError(f"Unexpected frozen treatment schedule: {stage}, {user_id}")
    user_counts = Counter(stage for stage, _ in schedule)
    if dict(user_counts) != {"technical": 4, "format": 60}:
        raise ValueError(f"Unexpected frozen user counts: {dict(user_counts)}")
    label_rows = json.loads(label_path.read_text(encoding="utf-8"))
    if not isinstance(label_rows, list):
        raise ValueError("evaluation_labels.json must be a list of objects")
    labels = {}
    for row in label_rows:
        key = (row["stage"], row["user_id"])
        if key in labels:
            raise ValueError(f"Duplicate evaluation label: {key}")
        labels[key] = row
    for row in requests:
        key = (row["stage"], row["user_id"])
        if key not in labels:
            raise ValueError(f"Missing evaluation label: {key}")
        if labels[key].get("target_alias") not in row["_aliases"]:
            raise ValueError(f"Evaluation target absent from candidate set: {row['call_id']}")
    return requests, labels


def independently_parse(request: dict, record: dict, load_error: str | None) -> dict:
    errors: list[str] = []
    if load_error:
        errors.append("record_json_unreadable")
    for key in ("call_id", "stage", "user_id", "arm", "repeat", "requested_k", "request_sha256"):
        if record.get(key) != request[key]:
            errors.append("metadata_mismatch:" + key)
    if record.get("transport_error"):
        errors.append("transport_error")
    if record.get("http_status") != 200:
        errors.append("http_status_not_200")
    if record.get("finish_reason") != "stop":
        errors.append("finish_reason_not_stop")
    raw = record.get("raw_output")
    decoded = None
    if not isinstance(raw, str):
        errors.append("raw_output_not_string")
    else:
        try:
            decoded = json.loads(raw)
        except (ValueError, TypeError):
            errors.append("output_not_json")
    ranking = None
    if decoded is not None:
        if not isinstance(decoded, dict) or set(decoded) != {"ranking"}:
            errors.append("output_keys_not_exact_ranking")
        else:
            candidate_ranking = decoded["ranking"]
            if not isinstance(candidate_ranking, list):
                errors.append("ranking_not_list")
            elif not all(isinstance(alias, str) for alias in candidate_ranking):
                errors.append("ranking_alias_not_string")
            else:
                if len(candidate_ranking) != request["requested_k"]:
                    errors.append("ranking_wrong_length")
                if len(set(candidate_ranking)) != len(candidate_ranking):
                    errors.append("ranking_duplicate_alias")
                if not set(candidate_ranking).issubset(request["_aliases"]):
                    errors.append("ranking_unknown_alias")
                ranking = candidate_ranking
    elif isinstance(raw, str) and not any(x == "output_not_json" for x in errors):
        # JSON null is syntactically valid JSON, but not the required object.
        errors.append("output_keys_not_exact_ranking")
    valid = not errors
    parsed_ranking = ranking if valid else []
    runner_valid = record.get("valid")
    return {
        "valid": valid,
        "ranking": parsed_ranking,
        "errors": errors,
        "runner_valid": runner_valid if isinstance(runner_valid, bool) else None,
        "validity_agreement": isinstance(runner_valid, bool) and runner_valid == valid,
        "ranking_agreement": record.get("ranking") == parsed_ranking,
    }


def result_row(request: dict, label: dict, record: dict, audit: dict, record_hash: str) -> dict:
    ranking = audit["ranking"]
    valid = audit["valid"]
    target = label["target_alias"]
    rank = ranking.index(target) + 1 if valid and target in ranking else None
    censored = (rank is None) if valid else None
    hit10 = int(rank is not None and rank <= 10) if valid else None
    hit20 = int(rank is not None) if valid and request["requested_k"] == 20 else None
    return {
        **{key: request[key] for key in ("call_id", "stage", "user_id", "arm", "repeat", "requested_k")},
        **{key: label.get(key) for key in ("target_domain", "target_cf_rank", "target_alias")},
        "bucket": label.get("target_cf_bucket", label.get("bucket")),
        "valid_independent": valid,
        "runner_valid": audit["runner_valid"],
        "validity_agreement": audit["validity_agreement"],
        "ranking_agreement": audit["ranking_agreement"],
        "invalid_reasons": ";".join(audit["errors"]),
        "finish_reason": record.get("finish_reason"),
        "http_status": record.get("http_status"),
        "target_rank": rank,
        "rank_censored": censored,
        "rank_lower_bound": request["requested_k"] + 1 if censored else None,
        "censoring_reason": "invalid_output" if not valid else ("outside_requested_top_k" if censored else "observed"),
        "hit10": hit10,
        "hit20": hit20,
        "ndcg10": (1.0 / math.log2(rank + 1) if hit10 else 0.0) if valid else None,
        "elapsed_seconds": record.get("elapsed_seconds"),
        "request_sha256": request["request_sha256"],
        "record_sha256": record_hash,
    }


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def top20_descriptives(requests: list[dict], rows_by_call: dict[str, dict]) -> dict:
    selected = [r for r in requests if r["stage"] == "format" and r["requested_k"] == 20]
    by_user = defaultdict(dict)
    for request in selected:
        by_user[request["user_id"]][request["arm"][0]] = rows_by_call.get(request["call_id"])
    paired = [arms for arms in by_user.values()
              if all(arms.get(arm) and arms[arm]["valid_independent"] for arm in ("F", "M"))]
    per_arm = {}
    for arm in ("F", "M"):
        all_rows = [arms.get(arm) for arms in by_user.values()]
        valid = [r for r in all_rows if r and r["valid_independent"]]
        distribution = Counter({"1-5": 0, "6-10": 0, "11-15": 0, "16-20": 0,
                                ">20_censored": 0, "invalid": 0, "missing": 0})
        for row in all_rows:
            if row is None:
                distribution["missing"] += 1
            elif not row["valid_independent"]:
                distribution["invalid"] += 1
            elif row["target_rank"] is None:
                distribution[">20_censored"] += 1
            else:
                rank = row["target_rank"]
                distribution["1-5" if rank <= 5 else "6-10" if rank <= 10 else
                             "11-15" if rank <= 15 else "16-20"] += 1
        per_arm[arm] = {
            "scheduled_users": len(all_rows),
            "completed_requests": sum(row is not None for row in all_rows),
            "valid_requests": len(valid),
            "all_valid_means": {metric: mean([r[metric] for r in valid])
                                for metric in ("hit10", "hit20", "ndcg10")},
            "target_rank_distribution": dict(distribution),
            "target_rank_mean_observed_only": mean([r["target_rank"] for r in valid
                                                     if r["target_rank"] is not None]),
        }
    paired_means = {
        arm: {metric: mean([pair[arm][metric] for pair in paired])
              for metric in ("hit10", "hit20", "ndcg10")}
        for arm in ("F", "M")
    }
    return {
        "scope": "Formal top20 only; technical outputs excluded; no confidence intervals or mechanism tests",
        "per_arm": per_arm,
        "paired_valid_users": len(paired),
        "paired_valid_means": paired_means,
        "paired_valid_M_minus_F": {
            metric: (paired_means["M"][metric] - paired_means["F"][metric]) if paired else None
            for metric in ("hit10", "hit20", "ndcg10")
        },
        "censoring_rule": "A valid omitted target has rank NA and is right-censored above requested_k; invalid ranks are unmeasured",
        "warning": "Observed-only rank means condition on target inclusion and must not be interpreted as full-rank effects",
    }


def evaluate_gates(requests: list[dict], results: dict[str, dict], audits: dict[str, dict],
                   unexpected: list[str], integrity_errors: list[str]) -> dict:
    technical_ids = [r["call_id"] for r in requests if r["stage"] == "technical"]
    technical_present = [call_id for call_id in technical_ids if call_id in audits]
    technical_invalid = [call_id for call_id in technical_present if not audits[call_id]["valid"]]
    technical_complete = len(technical_present) == 16
    technical_status = ("FAIL" if technical_invalid else "PASS" if technical_complete else "NOT_EVALUATED")
    tech = {"status": technical_status, "expected": 16, "completed": len(technical_present),
            "valid": len(technical_present) - len(technical_invalid), "invalid": len(technical_invalid),
            "invalid_call_ids": technical_invalid, "complete": technical_complete}
    formal_requests = [r for r in requests if r["stage"] == "format"]
    formal_ids = [r["call_id"] for r in formal_requests]
    formal_present = [call_id for call_id in formal_ids if call_id in audits]
    formal_complete = len(formal_present) == 360
    lookup = {(r["user_id"], r["arm"], r["repeat"]): r["call_id"] for r in formal_requests}
    users = sorted({r["user_id"] for r in formal_requests})
    pair_evidence = []
    for user in users:
        for evidence in ("F", "M"):
            ids = [lookup[(user, evidence + "10", 1)], lookup[(user, evidence + "10", 2)],
                   lookup[(user, evidence + "20", 1)]]
            values = [audits.get(call_id) for call_id in ids]
            a, b, twenty = values
            pair_evidence.append({
                "user_id": user, "evidence": evidence,
                "top20_valid": None if twenty is None else twenty["valid"],
                "same10_exact_order": None if a is None or b is None else bool(
                    a["valid"] and b["valid"] and a["ranking"] == b["ranking"]),
                "top10a_top20_prefix_exact_order": None if a is None or twenty is None else bool(
                    a["valid"] and twenty["valid"] and a["ranking"] == twenty["ranking"][:10]),
            })
    requirements = {"top20_valid": 118, "same10_exact_order": 114,
                    "top10a_top20_prefix_exact_order": 114}
    checks = {}
    for name, minimum in requirements.items():
        observed = [pair[name] for pair in pair_evidence if pair[name] is not None]
        successes = sum(value is True for value in observed)
        evaluable = formal_complete and technical_status == "PASS" and not integrity_errors and not unexpected
        checks[name] = {"status": ("PASS" if successes >= minimum else "FAIL") if evaluable else "NOT_EVALUATED",
                        "successes_observed": successes, "evaluated_pairs": len(observed),
                        "scheduled_pairs": 120, "minimum_successes": minimum,
                        "missing_pairs": 120 - len(observed),
                        "invalid_outputs_count_as_failures": True}
    format_status = ("NOT_RUN" if not formal_present else "NOT_EVALUATED" if
                     (not formal_complete or technical_status != "PASS" or integrity_errors or unexpected) else
                     "PASS" if all(x["status"] == "PASS" for x in checks.values()) else "FAIL")
    if technical_status == "FAIL":
        overall = "STOP_TECHNICAL_FAILED"
    elif integrity_errors or unexpected:
        overall = "STOP_INTEGRITY_REVIEW_REQUIRED"
    elif technical_status != "PASS":
        overall = "NOT_STARTED" if not technical_present else "INCOMPLETE_TECHNICAL"
    elif not formal_present:
        overall = "TECHNICAL_PASSED_FORMAT_NOT_RUN"
    elif not formal_complete:
        overall = "INCOMPLETE_FORMAT"
    elif format_status == "FAIL":
        overall = "STOP_FORMAT_FAILED"
    else:
        overall = "FIRST_STAGE_COMPLETE_FORMAT_PASSED"
    return {"overall_status": overall, "technical": tech,
            "format": {"status": format_status, "expected": 360, "completed": len(formal_present),
                       "valid": sum(audits[x]["valid"] for x in formal_present),
                       "invalid": sum(not audits[x]["valid"] for x in formal_present),
                       "complete": formal_complete, "checks": checks, "pair_evidence": pair_evidence},
            "all_experiments_complete": False,
            "authorization_scope": "First stage only, maximum 376 reader calls; no automatic later-stage execution",
            "formal_after_technical_failure": bool(technical_invalid and formal_present)}


def display(value: Any, digits: int = 6) -> str:
    if value is None:
        return "NA"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_report(analysis: dict) -> str:
    gates = analysis["gates"]
    technical, formal = gates["technical"], gates["format"]
    output = [
        "# Measurement pilot v2: first-stage execution audit",
        "", f"Generated: {analysis['generated_at_utc']}", "",
        f"**Status: {gates['overall_status']}**", "",
        "This report covers the authorized first stage only. It does not declare the full pilot, "
        "main perturbation study, or mechanism investigation complete. No model calls are made by the analysis script.",
        "", "## Execution and independent parsing", "",
        "| Stage | Scheduled | Record files present | Independently valid | Invalid | Gate |",
        "|---|---:|---:|---:|---:|---|",
        f"| Technical | 16 | {technical['completed']} | {technical['valid']} | {technical['invalid']} | {technical['status']} |",
        f"| Formal format/repetition | 360 | {formal['completed']} | {formal['valid']} | {formal['invalid']} | {formal['status']} |",
        "", "A record file is evidence of an attempted/completed runner transaction, not by itself proof "
        "of a model generation. Physical server reconciliation must be checked separately. "
        "Validity is recomputed from raw output, metadata, HTTP status, transport status, and finish reason. "
        "The accepted output is exactly one JSON object with only `ranking`, exactly the requested "
        "number of distinct supplied aliases, and `finish_reason == stop`.", "",
        f"Runner validity disagreements: **{analysis['independent_parsing']['validity_disagreements']}**. "
        f"Runner ranking disagreements: **{analysis['independent_parsing']['ranking_disagreements']}**.",
        "", "Invalid reason counts: `" + json.dumps(analysis["independent_parsing"]["invalid_reason_counts"], sort_keys=True) + "`.",
    ]
    if gates["overall_status"] == "STOP_TECHNICAL_FAILED":
        output += ["", "**A technical output failed independent validation. The technical gate has failed; "
                   "the formal stage is NOT_RUN when its completed count is zero. Missing formal outputs "
                   "are not imputed as failures or recommendation misses. No subsequent stage is authorized.**"]
    if analysis["integrity_errors"] or analysis["unexpected_record_files"]:
        output += ["", "Integrity issues requiring review:", ""]
        output += ["- " + error for error in analysis["integrity_errors"]]
        output += ["- Unexpected runtime record: " + filename for filename in analysis["unexpected_record_files"]]
    output += [
        "", "## Prespecified format and repetition checks", "",
        "| Check | Observed successes | Evaluated pairs | Scheduled pairs | Required successes | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, check in formal["checks"].items():
        output.append(f"| {name} | {check['successes_observed']} | {check['evaluated_pairs']} | 120 | "
                      f"{check['minimum_successes']} | {check['status']} |")
    output += [
        "", "The denominator is 120 user-by-evidence pairs. Invalid outputs fail the relevant check; "
        "missing requests remain missing. All format gates are NOT_EVALUATED until all 360 formal "
        "records are present, the technical gate passes, and integrity checks pass. These are "
        "operational measurement gates, not statistical equivalence tests.",
        "", "## Formal top20 descriptive results", "",
    ]
    descriptive = analysis["formal_top20_descriptive"]
    if formal["completed"] == 0:
        output += ["**NOT_RUN.** There are no formal measurements and no formal effect estimates."]
    else:
        output += [f"Paired-valid F20/M20 users: **{descriptive['paired_valid_users']}/60**. "
                   "Technical cases are excluded. The following means use only the paired-valid subset; "
                   "no new confidence intervals or mechanism tests are computed.", "",
                   "| Evidence | HR@10 | HR@20 | NDCG@10 |", "|---|---:|---:|---:|"]
        for arm in ("F", "M"):
            values = descriptive["paired_valid_means"][arm]
            output.append(f"| {arm} | {display(values['hit10'])} | {display(values['hit20'])} | {display(values['ndcg10'])} |")
        values = descriptive["paired_valid_M_minus_F"]
        output.append(f"| M − F | {display(values['hit10'])} | {display(values['hit20'])} | {display(values['ndcg10'])} |")
        output += ["", "| Evidence | Rank 1–5 | 6–10 | 11–15 | 16–20 | >20, censored | Invalid | Missing |",
                   "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for arm in ("F", "M"):
            d = descriptive["per_arm"][arm]["target_rank_distribution"]
            output.append("| " + arm + " | " + " | ".join(str(d[x]) for x in
                          ("1-5", "6-10", "11-15", "16-20", ">20_censored", "invalid", "missing")) + " |")
        if not formal["complete"]:
            output += ["", "**Partial execution:** these are progress summaries, not final pilot results."]
        if formal["status"] != "PASS":
            output += ["", "The measurement gate has not passed. These new-task descriptions must not "
                       "be used as validated measurements of the former top10 task."]
    output += [
        "", "## Interpretation and remaining limits", "",
        "- An omitted target in a valid output has rank NA and a censoring bound of requested_k + 1; "
        "it is never assigned rank 11 or 21. Invalid output has no observed rank or recommendation metric.",
        "- HR@20 is undefined for top10 requests. Rank comparisons based only on included targets are selected summaries.",
        "- Top20 is a new response task. Even a passing prefix check cannot reconstruct the unobserved old rank.",
        "- The frozen 60-user format subset contains only two previously identified lost cases "
        "(design context supplied with the frozen first-stage analysis specification). "
        "This stage cannot identify why the 24 original losses occurred.",
        "- No human semantic labels or causal mechanism claims are created by this script. "
        "Execution repetition is not semantic paraphrase variance.",
        "- Passing this first stage does not authorize the remaining pilot or main experiment. "
        "A failing gate stops progression and does not trigger automatic retries, prompt changes, or sample replacement.",
        "", "## Provenance", "",
        f"Frozen requests SHA256: `{analysis['inputs']['requests_sha256']}`.",
        f"Evaluation labels SHA256: `{analysis['inputs']['labels_sha256']}`.",
        f"Analyzer SHA256: `{analysis['inputs']['analyzer_sha256']}`.",
        "",
    ]
    return "\n".join(output)


def analyze(request_path: Path, label_path: Path, record_dir: Path, output_dir: Path) -> dict:
    requests, labels = read_inputs(request_path, label_path)
    rows: list[dict] = []
    audits: dict[str, dict] = {}
    input_record_hashes = {}
    integrity_errors: list[str] = []
    receipt_counts = Counter()
    for request in requests:
        path = record_dir / (request["call_id"] + ".json")
        if not path.exists():
            continue
        raw = path.read_bytes()
        record_hash = sha256_bytes(raw)
        input_record_hashes[path.name] = record_hash
        load_error = None
        try:
            record = json.loads(raw)
            if not isinstance(record, dict):
                raise ValueError("Record is not an object")
        except (ValueError, UnicodeDecodeError) as exc:
            record = {}
            load_error = str(exc)
            integrity_errors.append(f"{request['call_id']}: unreadable record JSON ({load_error})")
        audit = independently_parse(request, record, load_error)
        audits[request["call_id"]] = audit
        for reason in audit["errors"]:
            if reason.startswith("metadata_mismatch:"):
                integrity_errors.append(f"{request['call_id']}: {reason}")
        if not audit["validity_agreement"]:
            integrity_errors.append(f"{request['call_id']}: runner/independent validity disagreement")
        if not audit["ranking_agreement"]:
            integrity_errors.append(f"{request['call_id']}: runner/independent ranking disagreement")
        receipt_counts["present" if record.get("server_receipt") else "absent"] += 1
        rows.append(result_row(request, labels[(request["stage"], request["user_id"])],
                               record, audit, record_hash))
    expected_files = {r["call_id"] + ".json" for r in requests}
    unexpected = sorted(p.name for p in record_dir.glob("*.json") if p.name not in expected_files)
    results = {row["call_id"]: row for row in rows}
    gates = evaluate_gates(requests, results, audits, unexpected, integrity_errors)
    reason_counts = Counter(reason for audit in audits.values() for reason in audit["errors"])
    analysis = {
        "schema_version": "memory_measurement_pilot_v2_independent_analysis_1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"requests": str(request_path), "labels": str(label_path), "records": str(record_dir),
                   "requests_sha256": sha256_bytes(request_path.read_bytes()),
                   "labels_sha256": sha256_bytes(label_path.read_bytes()),
                   "analyzer_sha256": sha256_bytes(Path(__file__).read_bytes()),
                   "record_sha256": input_record_hashes},
        "scheduled_reader_calls": 376,
        "observed_record_files": len(rows),
        "model_calls_made_by_analysis": 0,
        "gates": gates,
        "independent_parsing": {
            "validity_disagreements": sum(not a["validity_agreement"] for a in audits.values()),
            "ranking_disagreements": sum(not a["ranking_agreement"] for a in audits.values()),
            "invalid_reason_counts": dict(sorted(reason_counts.items())),
            "server_receipt_presence_counts": dict(receipt_counts),
            "physical_server_reconciliation_performed_by_this_script": False,
        },
        "integrity_errors": integrity_errors,
        "unexpected_record_files": unexpected,
        "formal_top20_descriptive": top20_descriptives(requests, results),
        "limitations": [
            "Descriptive first-stage results only; no new CI, significance test, or mechanism inference",
            "Only two previously lost cases in the frozen format subset; not a loss-mechanism study",
            "New top20 output task cannot reconstruct hidden ranks in the earlier top10 output task",
            "Invalid outputs are not CF-imputed; missing requests are not failures or zero outcomes",
            "Server receipts are recorded but global physical log reconciliation is external to this script",
        ],
    }
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: "NA" if row.get(key) is None else row.get(key) for key in CSV_FIELDS})
    atomic_text(output_dir / "pilot_top20_results.csv", stream.getvalue())
    atomic_text(output_dir / "pilot_analysis.json", json.dumps(analysis, ensure_ascii=False,
                                                               indent=2, allow_nan=False) + "\n")
    atomic_text(output_dir / "pilot_execution_report.md", render_report(analysis))
    return analysis


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=Path,
                        default=root / "runs/memory_mechanism_v2/pilot_prepared/requests.jsonl")
    parser.add_argument("--labels", type=Path,
                        default=root / "runs/memory_mechanism_v2/pilot_prepared/evaluation_labels.json")
    parser.add_argument("--records", type=Path,
                        default=root / "runs/memory_mechanism_v2/pilot_runtime/records")
    parser.add_argument("--output-dir", type=Path,
                        default=root / "reports/memory_mechanism_v2")
    args = parser.parse_args()
    analysis = analyze(args.requests, args.labels, args.records, args.output_dir)
    summary = {"status": analysis["gates"]["overall_status"],
               "technical": analysis["gates"]["technical"],
               "formal": {k: v for k, v in analysis["gates"]["format"].items() if k != "pair_evidence"},
               "paired_valid_top20_users": analysis["formal_top20_descriptive"]["paired_valid_users"],
               "independent_parsing": analysis["independent_parsing"]}
    print(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False))
    return 2 if analysis["integrity_errors"] or analysis["unexpected_record_files"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
