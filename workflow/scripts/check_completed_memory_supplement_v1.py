#!/usr/bin/env python3
"""Independent, read-only audit; never score an incomplete P1 population.

The default readiness gate requires completed P1 recovery v2, completed P2,
and both 95-case AI reviews.  --validate-p2-only is an explicit regression
check of already completed P2 and never opens any P1 reader result.
No model imports, requests, or experiment-file mutations are performed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

ARMS = ("L0", "LF", "LM")
N_USERS = 840
N_RECORDS = 2520
AI_FIELDS = ("unsupported_claim", "factual_contradiction",
             "omitted_product_or_brand", "omitted_model_or_specification",
             "omitted_rating", "omitted_date")
CF_SENTENCE = ("Each candidate has a collaborative-filtering score and rank, "
               "which are useful recommendation evidence. ")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def path_on_host(root, value):
    """Translate the known shared-filesystem mount, not arbitrary suffixes."""
    path = Path(value)
    if not path.is_absolute():
        return root / path
    remote_prefix = Path("/home/user/agent4rec")
    try:
        return root / path.relative_to(remote_prefix)
    except ValueError:
        return path


def lines(path):
    with Path(path).open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            require(bool(line.strip()), f"Empty ledger/log line: {path}:{number}")
            yield json.loads(line)


def verify_manifest(root, path, mappings=("files",)):
    manifest = read(path)
    count = 0
    for mapping in mappings:
        for name, expected in manifest[mapping].items():
            file_path = path_on_host(root, name)
            require(file_path.is_file(), f"Missing frozen file: {file_path}")
            require(sha(file_path) == expected, f"Frozen hash mismatch: {file_path}")
            count += 1
    return {"sha256": sha(path), "checked_files": count}


def experiment_gate(directory, receipt):
    """Only completion metadata/counts are inspected before the full gate."""
    reasons = []
    count = len(list((directory / "readers").glob("*.json")))
    if count != N_RECORDS:
        reasons.append(f"reader_count={count}; expected={N_RECORDS}")
    if not receipt.is_file():
        reasons.append("FINISHED receipt missing")
    elif read(receipt).get("passed") is not True:
        reasons.append("FINISHED receipt did not pass")
    reconcile = directory / "server_reconciliation.json"
    if not reconcile.is_file():
        reasons.append("server reconciliation missing")
    else:
        value = read(reconcile)
        if (value.get("passed") is not True or
                value.get("physical_completions") != N_RECORDS or
                value.get("client_records") != N_RECORDS):
            reasons.append("server reconciliation not passed/full")
    if not (directory / "analysis.json").is_file():
        reasons.append("completed analysis missing")
    return {"ready": not reasons, "records": count, "reasons": reasons}


def ai_gate(root):
    directory = root / "reports/memory_boundary_supplement_v1/ai_review"
    reasons = []
    counts = {}
    for label in ("A", "B"):
        path = directory / f"reviewer_{label}.json"
        if not path.is_file():
            reasons.append(f"AI reviewer {label} missing")
            continue
        counts[label] = len(read(path).get("records", []))
        if counts[label] != 95:
            reasons.append(f"AI reviewer {label} incomplete")
    validation = directory / "VALIDATION.json"
    if not validation.is_file() or read(validation).get("passed") is not True:
        reasons.append("AI quote/record validation missing or failed")
    if not (directory / "summary.json").is_file():
        reasons.append("AI review summary missing")
    return {"ready": not reasons, "records": counts, "reasons": reasons}


def independent_metric(row, ranking):
    """One held-out positive; IDCG=1. No original metric code is imported."""
    targets = [candidate["alias"] for candidate in row["candidates"]
               if candidate["item_id"] == row["target_item_id"]]
    require(len(targets) == 1, "Prepared target must have one candidate alias")
    try:
        position = ranking[:10].index(targets[0]) + 1
    except ValueError:
        return {"ndcg10": 0.0, "hr10": 0.0}
    return {"ndcg10": 1.0 / math.log2(position + 1), "hr10": 1.0}


def strict_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate JSON key")
        value[key] = item
    return value


def independent_ranking(record, row, model):
    """Reconstruct strict validity and frozen CF fallback from raw output."""
    usage = record.get("usage", {})
    valid = (record.get("response_model") == model and
             record.get("transport_error") is None and
             record.get("finish_reason") == "stop" and
             all(type(usage.get(k)) is int and usage[k] >= 0
                 for k in ("prompt_tokens", "completion_tokens", "total_tokens")))
    ranking = None
    try:
        parsed = json.loads(record.get("raw_output") or "", object_pairs_hook=strict_object)
        require(isinstance(parsed, dict) and set(parsed) == {"ranking"}, "Wrong JSON shape")
        ranking = parsed["ranking"]
        require(isinstance(ranking, list) and len(ranking) == 10 and
                all(isinstance(alias, str) for alias in ranking), "Wrong ranking shape")
        require(len(set(ranking)) == 10 and set(ranking).issubset(
            {item["alias"] for item in row["candidates"]}), "Unknown/repeated alias")
    except (ValueError, TypeError):
        valid = False
    return valid, ranking if valid else list(row["cf_ranking"])


def checked_inputs(root):
    old = root / "runs/cross_domain_memory_use_v1"
    raw = read(old / "prepared/confirmation.json")
    require(len(raw) == N_USERS, "Prepared cohort must contain 840 users")
    rows, writers = {}, {}
    require(len({r["user_id"] for r in raw}) == N_USERS, "Repeated prepared user")
    for row in raw:
        key = digest({"user_id": row["user_id"], "request_id": row["request_id"]})
        require(key not in rows, "Repeated prepared episode")
        candidates = row["candidates"]
        require(len(candidates) == 50 and len({c["alias"] for c in candidates}) == 50,
                "Prepared candidate count/uniqueness failure")
        require(len({c["item_id"] for c in candidates}) == 50, "Repeated candidate item")
        require({c["cf_rank"] for c in candidates} == set(range(1, 51)), "Bad CF ranks")
        require([c["alias"] for c in sorted(candidates, key=lambda c: c["cf_rank"])[:10]]
                == row["cf_ranking"], "CF fallback ordering mismatch")
        writer = read(old / "reader/confirmation/writers" / f"{key}.json")
        require(writer["episode_key"] == key and writer["row_hash"] == digest(row),
                "Writer row identity mismatch")
        require(writer["summary_hash"] == digest(writer["summary"]), "Writer summary hash mismatch")
        rows[key], writers[key] = row, writer
    return rows, writers


def source_payload(row, writer, arm, original_payload, model, experiment):
    """Build source/candidate content independently from frozen prepared data."""
    candidates = [{k: c[k] for k in ("alias", "cf_score", "cf_rank", "text")}
                  for c in sorted(row["candidates"], key=lambda c: c["cf_rank"])]
    content = {"target_domain": row["target_domain"], "candidates": candidates}
    if arm != "L0":
        content["source_evidence"] = row["source_text"] if arm == "LF" else writer["summary"]
    require(original_payload["messages"][1] == {"role": "user", "content": canonical(content)},
            "Original payload does not preserve frozen source/candidate bytes")
    expected = json.loads(json.dumps(original_payload))
    require(set(expected) == {"model", "temperature", "stream", "max_tokens", "messages"},
            "Unexpected original payload keys")
    require(expected["temperature"] == 0 and expected["stream"] is False and
            expected["max_tokens"] == 256, "Frozen generation parameters changed")
    require(len(expected["messages"]) == 2 and expected["messages"][0]["role"] == "system",
            "Unexpected prompt roles")
    expected["model"] = model
    if experiment == "p2_cf_fields":
        system = expected["messages"][0]["content"]
        require(system.count(CF_SENTENCE) == 1, "CF instruction must occur once")
        expected["messages"][0]["content"] = system.replace(CF_SENTENCE, "")
        content["candidates"] = [{k: c[k] for k in ("alias", "text")} for c in candidates]
        expected["messages"][1]["content"] = canonical(content)
    return expected


def check_raw_response(record):
    response = json.loads(record["raw_response"])
    choice = response["choices"][0]
    require(response["id"] == record["response_id"], "Raw response ID mismatch")
    require(response["model"] == record["response_model"], "Raw response model mismatch")
    require(response["usage"] == record["usage"], "Raw response usage mismatch")
    require(choice["message"]["content"] == record["raw_output"], "Raw output mismatch")
    require(choice["finish_reason"] == record["finish_reason"], "Finish reason mismatch")


def check_record(record, row, model):
    require(record["row_hash"] == digest(row), "Record row hash mismatch")
    require(record["source_hash"] == digest(row["source_text"]), "Record source hash mismatch")
    for field in ("user_id", "request_id", "source_domain", "target_domain"):
        require(record[field] == row[field], f"Record identity mismatch: {field}")
    require(record["transport_error"] is None and record["physical_usage_known"] is True,
            "Unresolved transport/physical usage")
    require(record["http_status"] == 200, "Non-success HTTP status")
    require(record["model"] == record["response_model"] == model, "Model identity mismatch")
    usage = record["usage"]
    require(all(type(usage[k]) is int and usage[k] >= 0
                for k in ("prompt_tokens", "completion_tokens", "total_tokens")), "Invalid usage")
    require(usage["prompt_tokens"] + usage["completion_tokens"] == usage["total_tokens"],
            "Token accounting does not sum")
    require(usage["completion_tokens"] <= 256, "Completion exceeds frozen token budget")
    check_raw_response(record)
    valid, ranking = independent_ranking(record, row, model)
    require(type(record["valid"]) is bool and valid == record["valid"], "Validity disagreement")
    require(record["fallback_used"] is (not valid), "Fallback flag disagreement")
    require(ranking == record["ranking"], "Stored ranking is not raw ranking/prescribed fallback")
    return independent_metric(row, ranking)


def load_ledger(directory, config_hash):
    starts, dones = {}, {}
    for entry in lines(directory / "requests.jsonl"):
        call_id = entry["call_id"]
        require(entry["config_hash"] == config_hash, "Mixed ledger configuration")
        if entry["event"] == "START":
            require(call_id not in starts, "Repeated START/call")
            starts[call_id] = entry
        elif entry["event"] == "DONE":
            require(call_id in starts and call_id not in dones, "Invalid/repeated DONE")
            dones[call_id] = entry
        else:
            raise ValueError("Unknown ledger event")
    require(len(starts) == len(dones) == N_RECORDS and set(starts) == set(dones),
            "Ledger is incomplete or includes extra requests")
    return starts, dones


def checked_server(root, directory, records, *, recovery=None):
    receipt = read(directory / "server_reconciliation.json")
    server_path = path_on_host(root, receipt["server_log"])
    actual, foreign = {}, []
    for entry in lines(server_path):
        if entry.get("client_run_id") != receipt["run_id"]:
            if recovery is not None:
                foreign.append(entry)
            continue
        require(entry.get("record_type") == "physical_completion", "Unreconciled production event")
        call_id = entry["client_call_id"]
        require(call_id not in actual, "Repeated physical completion")
        actual[call_id] = entry
    require(set(actual) == set(records) and len(actual) == N_RECORDS,
            "Production physical-call IDs differ from complete client set")
    for call_id, record in records.items():
        entry = actual[call_id]
        require(entry["status"] == "ok", "Non-success physical completion")
        require(entry["requested"] == record["request_payload"], "Server payload differs")
        require(entry["usage"] == record["usage"], "Server usage differs")
        require(entry["request_id"] == record["response_id"], "Server response ID differs")
        require(entry["returned_content"] == record["raw_output"], "Server output differs")
        require(entry["finish_reason"] == record["finish_reason"], "Server finish reason differs")
        require(len(entry["generated_token_ids"]) == record["usage"]["completion_tokens"],
                "Generated token count differs")
        effective = entry["effective"]
        require(effective["temperature"] == 0 and effective.get("do_sample", False) is False and
                effective["max_tokens"] == 256, "Server effective decode parameters differ")
    extra = {}
    if recovery is not None:
        canary = read(recovery / "CANARY_RESULT.json")
        request = read(recovery / "CANARY_REQUEST.json")
        require(canary["passed"] is True and canary["returned_content"].strip() == "OK",
                "Canary failed")
        require(len(foreign) == 1, "Unexpected non-production entry in isolated server log")
        entry = foreign[0]
        require(entry["client_run_id"] == canary["client_run_id"] and
                entry["client_call_id"] == canary["client_call_id"] and
                entry["request_id"] == canary["response"]["id"] and
                entry["requested"] == request["payload"] and entry["usage"] == canary["usage"],
                "Isolated canary reconciliation failed")
        require(canary["client_call_id"] not in records and request["excluded_from_recommendation_metrics"] is True,
                "Canary entered production population")
        extra = {"canary_physical_completions_excluded": 1, "canary_result_sha256": sha(recovery / "CANARY_RESULT.json")}
    return {"passed": True, "physical_completions": len(actual),
            "reconciliation_sha256": sha(directory / "server_reconciliation.json"),
            "server_log": str(server_path),
            "filtered_production_rows_sha256": digest([actual[k] for k in sorted(actual)]), **extra}


def audit_experiment(root, directory, rows, writers, *, recovery=None):
    experiment = directory.name
    supplement = root / "runs/memory_boundary_supplement_v1"
    old = root / "runs/cross_domain_memory_use_v1/reader/confirmation"
    protocol = read(supplement / "protocol.json")
    spec = protocol["experiments"][experiment]
    config_doc = read(directory / "run_config.json")
    config, config_hash = config_doc["config"], config_doc["config_hash"]
    require(config_hash == digest(config), "Configuration hash mismatch")
    require(config["experiment"] == experiment and config["model"] == spec["model"], "Wrong experiment/model")
    require(config["protocol_sha256"] == sha(supplement / "protocol.json") and
            config["freeze_sha256"] == sha(supplement / "FREEZE.json"), "Wrong frozen configuration")
    require(config["temperature"] == 0 and config["max_tokens"] == 256 and
            config["workers"] == 4 and config["automatic_retries"] == 0, "Runtime parameters changed")
    identity = spec["expected_server_identity"]
    if recovery is not None:
        runtime = read(recovery / "EFFECTIVE_RUNTIME.json")
        identity = runtime["expected_server_identity"]
        require(identity == read(recovery / "TECHNICAL_ADDENDUM.json")["expected_server_identity_effective"],
                "Recovery identity overlay differs from addendum")
        require(runtime["original_protocol_sha256"] == runtime["copied_protocol_sha256"] ==
                sha(supplement / "protocol.json"), "Recovery protocol changed")
        require(runtime["canary_result_sha256"] == sha(recovery / "CANARY_RESULT.json"), "Canary hash changed")
        require(runtime["recovery_addendum_sha256"] == sha(recovery / "TECHNICAL_ADDENDUM.json"),
                "Recovery addendum changed")
    require(config["server_identity"] == identity, "Unexpected active server identity")
    starts, dones = load_ledger(directory, config_hash)
    manifest_rows = read(directory / "payload_manifest.json")
    manifests = {(r["episode_key"], r["condition"]): r["payload_sha256"] for r in manifest_rows}
    expected_keys = {(key, arm) for key in rows for arm in ARMS}
    require(len(manifest_rows) == N_RECORDS and set(manifests) == expected_keys, "Payload manifest incomplete")
    analysis = read(directory / "analysis.json")
    analysis_rows = {r["episode_key"]: r for r in analysis["per_user"]}
    require(len(analysis["per_user"]) == N_USERS and set(analysis_rows) == set(rows), "Analysis cohort differs")
    require(analysis["integrity"]["summary_factuality_independently_human_verified"] is False,
            "AI review must not be labeled independent human verification")
    records, seen_keys, metric_rows, invalid = {}, set(), {}, Counter()
    metric_checks = 0
    health_seen = {}
    for path in sorted((directory / "readers").glob("*.json")):
        record = read(path)
        key, arm = record["episode_key"], record["condition"]
        require((key, arm) in expected_keys and (key, arm) not in seen_keys, "Unexpected/repeated reader")
        seen_keys.add((key, arm))
        require(path.name == f"{key}__{arm}.json", "Reader filename differs from identity")
        original = read(old / "readers" / path.name)
        row, writer = rows[key], writers[key]
        model = config["model"]
        expected = source_payload(row, writer, arm, original["request_payload"], model, experiment)
        require(record["request_payload"] == expected, "Payload differs beyond prespecified intervention")
        require(record["prompt_hash"] == digest(expected) == manifests[key, arm], "Prompt/manifest hash mismatch")
        require(record["config_hash"] == config_hash and record["server_identity"] == identity,
                "Mixed record configuration/identity")
        require(record["own_summary_hash"] == writer["summary_hash"] and
                record["own_summary_fallback"] == writer["summary_fallback"], "Summary identity mismatch")
        current_metric = check_record(record, row, model)
        original_metric = check_record(original, row, original["model"])
        cf_metric = independent_metric(row, row["cf_ranking"])
        for name, value in ((f"current_{arm}", current_metric), (f"original_{arm}", original_metric), ("C", cf_metric)):
            for metric, number in value.items():
                require(math.isclose(number, analysis_rows[key]["metrics"][name][metric], abs_tol=1e-12),
                        f"Independent per-user {metric} mismatch: {key}/{name}")
                metric_checks += 1
            metric_rows.setdefault(key, {})[name] = value
        invalid[arm] += not record["valid"]
        call_id = digest({"config_hash": config_hash, "row_hash": digest(row),
                          "condition": arm, "prompt_hash": digest(expected)})
        require(call_id == record["call_id"] and call_id not in records, "Call identity collision/mismatch")
        start, done = starts[call_id], dones[call_id]
        for field in ("call_id", "config_hash", "row_hash", "prompt_hash", "episode_key", "user_id", "request_id", "condition", "model", "stage", "phase"):
            require(start[field] == done[field] == record[field], f"Ledger field mismatch: {field}")
        require(start["result_path"] == done["result_path"] == "readers/" + path.name, "Ledger result path mismatch")
        require(done["result_hash"] == digest(record), "Ledger result hash mismatch")
        for field in ("usage", "finish_reason", "response_model", "http_status", "valid", "fallback_used"):
            require(done[field] == record[field], f"Ledger response mismatch: {field}")
        health_path = directory / record["health_snapshot_path"]
        if str(health_path) not in health_seen:
            health = read(health_path)
            require(health_path.stem == digest(health), "Health snapshot filename hash mismatch")
            observed_identity = {"model": health["model"], **{k: health["manifest"][k] for k in identity if k != "model"}}
            require(observed_identity == identity, "Health/server identity mismatch")
            health_seen[str(health_path)] = sha(health_path)
        records[call_id] = record
    require(seen_keys == expected_keys and set(records) == set(starts), "Reader/ledger cohort mismatch")
    means = {}
    for name in metric_rows[next(iter(metric_rows))]:
        means[name] = {metric: sum(r[name][metric] for r in metric_rows.values()) / N_USERS
                       for metric in ("ndcg10", "hr10")}
        for metric, value in means[name].items():
            require(math.isclose(value, analysis["main"]["means"][name][metric], abs_tol=1e-12),
                    "Independent mean differs from analysis")
    reconciliation = checked_server(root, directory, records, recovery=recovery)
    return {"passed": True, "records": len(records), "users": len(rows),
            "per_user_metric_values_checked": metric_checks, "per_user_metric_mismatches": 0,
            "means": means, "invalid_counts": dict(invalid), "raw_response_validity_independently_checked": True,
            "frozen_payload_byte_content_matched": True, "unique_start_done_physical_calls": True,
            "ledger_result_hashes_and_usage_matched": True, "server": reconciliation,
            "server_identity": identity, "health_snapshot_hashes": health_seen,
            "analysis_sha256": sha(directory / "analysis.json"), "run_config_sha256": sha(directory / "run_config.json")}


def audit_ai(root):
    directory = root / "reports/memory_boundary_supplement_v1/ai_review"
    case_path = root / "runs/memory_boundary_supplement_v1/human_review/reviewer_materials/cases.json"
    cases_raw = read(case_path)
    cases = {r["review_id"]: r for r in cases_raw}
    manifest, summary = read(directory / "INPUT_MANIFEST.json"), read(directory / "summary.json")
    require(len(cases_raw) == len(cases) == manifest["n_cases"] == 95, "AI case count/uniqueness failure")
    require(manifest["input_sha256"] == summary["inputs"]["cases_sha256"] == sha(case_path), "AI input hash mismatch")
    require(manifest["protocol_sha256"] == summary["inputs"]["protocol_sha256"] ==
            sha(directory / "AI_REVIEW_PROTOCOL.json"), "AI rubric hash mismatch")
    require(summary["human_annotation"] is False and summary["summary_factuality_independently_human_verified"] is False,
            "AI judgments mislabeled as human verification")
    checked_quotes, reviews = 0, {}
    for label in ("A", "B"):
        path = directory / f"reviewer_{label}.json"
        doc = read(path)
        require(sha(path) == summary["inputs"][f"review_{label}_sha256"], "AI completed review hash mismatch")
        require(doc["human_annotation"] is False and doc["blinded_to_outcomes"] is True,
                "AI reviewer provenance flags differ")
        lookup = {r["review_id"]: r for r in doc["records"]}
        require(len(doc["records"]) == 95 and set(lookup) == set(cases), "AI review IDs incomplete/duplicate")
        for rid, record in lookup.items():
            evidence = Counter()
            for finding in record["findings"]:
                field, source_quote, summary_quote = finding["type"], finding["source_quote"], finding["summary_quote"]
                require(field in AI_FIELDS, "Unknown AI finding label")
                require(isinstance(source_quote, str) and source_quote and source_quote in cases[rid]["source_facts"],
                        f"AI source quotation not exact: {label}/{rid}")
                require(isinstance(summary_quote, str) and (not summary_quote or summary_quote in cases[rid]["summary"]),
                        f"AI summary quotation not exact: {label}/{rid}")
                if field in ("unsupported_claim", "factual_contradiction"):
                    require(bool(summary_quote), "AI assertion must quote the summary")
                require(bool(finding.get("explanation")), "AI finding missing explanation")
                evidence[field] += 1
                checked_quotes += 1
            for field in AI_FIELDS:
                require(record[field] in ("0", "1", "U"), "Invalid AI label")
                require(record[field] == "0" or evidence[field] > 0, "AI positive/uncertain label lacks evidence")
        reviews[label] = lookup
    for field in AI_FIELDS:
        observed = Counter((reviews["A"][rid][field], reviews["B"][rid][field]) for rid in cases)
        expected = summary["agreement"][field]["cross_tab"]
        require(all(observed[a, b] == expected[a][b] for a in ("0", "1", "U") for b in ("0", "1", "U")),
                "AI agreement summary is stale")
    disagreements = sum(any(reviews["A"][rid][field] != reviews["B"][rid][field]
                            for field in AI_FIELDS) for rid in cases)
    require(disagreements == summary["n_cases_with_disagreement"], "AI disagreement count mismatch")
    return {"passed": True, "cases": 95, "reviews": 2, "exact_evidence_findings_checked": checked_quotes,
            "disagreement_cases_preserved": disagreements, "summary_sha256": sha(directory / "summary.json"),
            "human_annotation": False, "human_factuality_verified": False,
            "limitation": "Checks coverage, provenance, quotes and aggregates; not truth of AI judgments."}


def audit_qwen_device_path(root):
    source = root / "integrations/interecagent/serve_local.py"
    code = source.read_text()
    require('device_map={"": "cuda:" + str(args.gpu)}' in code,
            "Qwen source no longer contains recorded single-device model placement")
    evidence = []
    for directory in (root / "runs/cross_domain_memory_use_v1/reader/confirmation",
                      root / "runs/memory_boundary_supplement_v1/p2_cf_fields"):
        paths = sorted((directory / "health_snapshots").glob("*.json"))
        require(bool(paths), "Missing Qwen health snapshots")
        for path in paths:
            health = read(path)
            require(health["model"] == "Qwen2.5-7B-Instruct", "Unexpected Qwen snapshot model")
            require(health["manifest"]["server_source_sha256"] == sha(source), "Qwen source/manifest mismatch")
            require(type(health["manifest"]["gpu"]) is int, "Qwen GPU assignment missing")
            evidence.append({"snapshot": str(path), "sha256": sha(path),
                             "gpu": health["manifest"]["gpu"], "port": health["manifest"]["port"]})
    return {"passed": True, "source": str(source), "source_sha256": sha(source), "snapshots": evidence,
            "model_placement": "Whole model on one CUDA device per saved Qwen service snapshot",
            "cross_gpu_1_to_2_model_sharding_path": False,
            "limit": "Source and saved runtime metadata establish placement; not an independent hardware execution trace."}


def audit_recovery(root, recovery):
    supplement = root / "runs/memory_boundary_supplement_v1"
    freeze_path = recovery / "RECOVERY_FREEZE.json"
    result = verify_manifest(root, freeze_path, ("files", "previous_attempt_files"))
    freeze = read(freeze_path)
    require(freeze["original_freeze_sha256"] == sha(supplement / "FREEZE.json"), "Original freeze changed")
    for name in ("protocol.json", "FREEZE.json"):
        require((recovery / "execution" / name).read_bytes() == (supplement / name).read_bytes(),
                "Recovery protocol/freeze copy is not byte identical")
    addendum = read(recovery / "TECHNICAL_ADDENDUM.json")
    require(addendum["previous_attempt"]["used_for_scientific_analysis"] is False, "Failed attempt was not excluded")
    require(read(recovery / "EXTENDED_COPY_VALIDATION.json")["passed"] is True, "CPU bridge validation failed")
    provenance = read(recovery / "execution/p1_reader_replication/analysis_recovery_provenance.json")
    require(provenance["prior_corrupted_attempt_excluded"] is True and provenance["technical_canary_excluded"] is True,
            "Recovery exclusion provenance missing")
    require(provenance["analysis_sha256"] == sha(recovery / "execution/p1_reader_replication/analysis.json"),
            "Recovery analysis hash mismatch")
    require(provenance["recovery_freeze_sha256"] == sha(freeze_path) and
            provenance["effective_runtime_sha256"] == sha(recovery / "EFFECTIVE_RUNTIME.json"),
            "Recovery provenance hash mismatch")
    previous_calls = {read(path)["call_id"] for path in (supplement / "p1_reader_replication/readers").glob("*.json")}
    current_calls = {read(path)["call_id"] for path in (recovery / "execution/p1_reader_replication/readers").glob("*.json")}
    require(len(previous_calls) == 5 and not previous_calls.intersection(current_calls),
            "Prior failed attempt overlaps production call IDs")
    return {"passed": True, **result, "previous_client_records_preserved_and_excluded": len(previous_calls),
            "previous_physical_completions_excluded": addendum["previous_attempt"]["physical_completions"],
            "previous_aborted_transport_requests_excluded": addendum["previous_attempt"]["aborted_transport_requests"],
            "original_protocol_and_freeze_copies_byte_identical": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--validate-p2-only", action="store_true",
                        help="Validate already completed P2 only; never inspect P1 reader content")
    parser.add_argument("--output", type=Path, help="Optional new audit report; refuses overwrite")
    args = parser.parse_args()
    root = args.root.resolve()
    supplement = root / "runs/memory_boundary_supplement_v1"
    recovery = supplement / "p1_reader_replication/recovery_v2"
    p1 = recovery / "execution/p1_reader_replication"
    p2 = supplement / "p2_cf_fields"
    result = {"schema": "independent-completed-memory-supplement-audit-v1",
              "checked_utc": datetime.now(timezone.utc).isoformat(),
              "audit_script_sha256": sha(__file__), "model_calls": 0,
              "scope": "completed_p2_regression_only" if args.validate_p2_only else "all_completed_experiments"}
    exit_code = 1
    try:
        gates = {"p2": experiment_gate(p2, p2 / "FINISHED.json")}
        if not args.validate_p2_only:
            gates["p1"] = experiment_gate(p1, recovery / "FINISHED.json")
            gates["ai"] = ai_gate(root)
        result["readiness"] = gates
        if not all(gate["ready"] for gate in gates.values()):
            result.update(status="not_ready", passed=False, effects_computed=False,
                          explanation="All completion gates must pass before P1 reader contents or effects are inspected.")
            exit_code = 2
        else:
            result["original_frozen_inputs"] = verify_manifest(root, supplement / "FREEZE.json")
            rows, writers = checked_inputs(root)
            result["p2"] = audit_experiment(root, p2, rows, writers)
            result["qwen_device_placement"] = audit_qwen_device_path(root)
            if not args.validate_p2_only:
                result["recovery"] = audit_recovery(root, recovery)
                result["p1"] = audit_experiment(root, p1, rows, writers, recovery=recovery)
                result["ai"] = audit_ai(root)
            result.update(status="passed", passed=True, effects_computed=True,
                          statistical_note="Independent metric/identity audit; bootstrap confidence intervals are not independently re-estimated here.")
            exit_code = 0
    except (KeyError, ValueError, OSError, TypeError) as error:
        result.update(status="failed", passed=False, error=f"{type(error).__name__}: {error}")
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(text)
    print(text, end="")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
