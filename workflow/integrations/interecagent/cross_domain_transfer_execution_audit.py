"""Replay saved cross-domain inputs, outputs and physical calls; zero LLM calls.

No labels or recommendation-quality scores are read. Invalid rankings alone do
not fail this audit: their strict result and corresponding CF fallback are checked.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
from cross_domain_transfer_audit import ROOT, ARMS, ORDERS, digest, file_hash, read_json, require
from reader_memory_core import strict_ranking


def lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def local_path(value):
    path = Path(value)
    remote = "/home/user/agent4rec/"
    return ROOT / str(value)[len(remote):] if not path.exists() and str(value).startswith(remote) else path


def independent_valid(content, aliases):
    try:
        value = json.loads(content)
    except (ValueError, TypeError):
        return False
    return (type(value) is dict and set(value) == {"ranking"} and type(value["ranking"]) is list
            and len(value["ranking"]) == 10 and all(type(item) is str for item in value["ranking"])
            and len(set(value["ranking"])) == 10 and set(value["ranking"]).issubset(aliases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "full"), required=True)
    for name in ("fixture-dir", "run-root", "capacity-report", "runtime-report", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sidecar = args.output.with_name(args.output.stem + ".calls.jsonl")
    require(not args.output.exists() and not sidecar.exists(), "exclusive output already exists")
    reader = args.run_root / "reader" if (args.run_root / "reader").is_dir() else args.run_root
    fixture_path = args.fixture_dir / "requests.jsonl"
    all_rows = lines(fixture_path)
    selected = set(read_json(args.fixture_dir / "selection.json")["smoke_request_ids"]) if args.stage == "smoke" else {row["request_id"] for row in all_rows}
    rows = {row["request_id"]: row for row in all_rows if row["request_id"] in selected}
    require(set(rows) == selected and bool(rows), "invalid stage selection")
    expected_keys = {(rid, order, arm) for rid in rows for order in ORDERS for arm in ARMS}
    expected = len(expected_keys)
    capacity = read_json(args.capacity_report)
    require(capacity["passed"] and capacity["token_capacity_passed"], "capacity gate not passed")
    require(capacity["expected_prompts"] == capacity["audited_prompts"] == capacity["passed_prompts"] == len(all_rows) * 8, "capacity coverage mismatch")
    bound = [value for name, value in capacity["source_file_sha256"].items() if name.endswith("/fixture/requests.jsonl")]
    require(bound == [file_hash(fixture_path)], "capacity fixture hash mismatch")
    token_path = local_path(capacity["payload_sidecar"])
    require(file_hash(token_path) == capacity["payload_sidecar_sha256"], "capacity sidecar hash mismatch")
    token_rows = lines(token_path)
    tokens = {(row["request_id"], row["order"], row["arm"]): row for row in token_rows}
    require(len(tokens) == len(token_rows) and expected_keys.issubset(tokens), "duplicate/missing capacity rows")
    physical = read_json(args.runtime_report)
    require(physical["passed"] and not physical["errors"], "physical reconciliation failed")
    for key in ("unique_client_call_ids", "client_result_rows", "physical_completion_rows", "calls_with_known_physical_usage"):
        require(physical[key] == expected, "physical count mismatch: " + key)
    require(physical["delivery_failure_rows"] == 0 and not physical["unknown_usage_call_ids"], "physical delivery/usage failures")
    physical_calls = {row["client_call_id"]: row for row in physical["calls"]}
    require(len(physical_calls) == len(physical["calls"]) == expected, "physical call IDs not unique")
    records, ledger, run_ids = {}, {}, set()
    for index in range(3):
        shard = reader / ("shard" + str(index))
        manifest = read_json(shard / "manifest.json")
        run_ids.add(manifest["run_id"])
        for name, value in manifest["configuration"]["fixture_inputs"].items():
            require(file_hash(args.fixture_dir / name) == value, "fixture changed after preflight: " + name)
        for name, value in manifest["configuration"]["source_hashes"].items():
            require(file_hash(ROOT / name) == value, "runner dependency changed: " + name)
        for row in lines(shard / "results.jsonl") if (shard / "results.jsonl").exists() else []:
            if row["request_id"] in selected:
                key = (row["request_id"], row["order"], row["arm"])
                require(key not in ledger, "duplicate result ledger row")
                ledger[key] = row
        for path in sorted((shard / "results").glob("*.json")):
            row = read_json(path)
            if row["request_id"] in selected:
                key = (row["request_id"], row["order"], row["arm"])
                require(key not in records, "duplicate result file")
                records[key] = (row, path, manifest)
    require(len(run_ids) == 3 and run_ids == set(physical["run_ids"]), "physical run ID mismatch")
    errors, checks, used, total = [], [], set(), Counter()
    if set(records) != expected_keys or set(ledger) != expected_keys:
        errors.append({"stage": "coverage", "expected": expected, "result_files": len(records), "ledger_rows": len(ledger)})
    for key in sorted(expected_keys):
        rid, order, arm = key
        check = {"request_id": rid, "order": order, "arm": arm, "passed": False}
        try:
            result, path, manifest = records[key]
            row, token = rows[rid], tokens[key]
            state, memory = ARMS[arm]
            require(result == ledger[key], "result file differs from ledger")
            require(path.name == digest(rid)[:24] + "." + order + "." + arm + ".json", "unexpected result filename")
            call_id = result["client_call_id"]
            require(call_id not in used, "physical call reused by different experimental rows")
            used.add(call_id)
            shard = path.parent.parent
            start_path = shard / "calls" / (call_id + ".started.json")
            client_path = shard / "calls" / (call_id + ".result.json")
            start, client = read_json(start_path), read_json(client_path)
            prompt_path = shard / "preflight_prompts" / path.name
            payload = read_json(prompt_path)
            require(token["passed"] and file_hash(prompt_path) == token["file_sha256"], "preflight payload changed")
            require(start["key"] == list(key) and start["phase"] == client["phase"] == "query", "call semantic key/phase mismatch")
            require(start["payload"] == payload, "actual HTTP payload differs from preflight")
            require(digest(payload) == start["payload_sha256"] == client["payload_sha256"] == token["payload_sha256"], "payload hash mismatch")
            require(start["http_max_retries"] == 0 and result["format_retry_count"] == 0, "unexpected retries")
            require(start["base_url"] == client["base_url"] == manifest["configuration"]["base_url"], "endpoint mismatch")
            for item in (start, client, result):
                require(item["client_call_id"] == call_id and item["run_id"] == manifest["run_id"] and item["request_id"] == rid, "call identity mismatch")
            require(client["status"] == "ok", "client execution failed")
            raw = client["raw_response"]
            require(isinstance(raw, dict) and len(raw["choices"]) == 1, "invalid raw API response")
            choice = raw["choices"][0]
            require(choice["message"]["content"] == client["content"] == result["raw_response"], "raw content mismatch")
            require(choice["finish_reason"] == client["finish_reason"] == result["finish_reason"], "finish reason mismatch")
            usage = client["usage"]
            require(all(type(usage.get(k)) is int and usage[k] >= 0 for k in ("prompt_tokens", "completion_tokens", "total_tokens")), "unknown/invalid usage")
            require(usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], "usage total mismatch")
            require(usage == raw["usage"] == result["usage"], "response/result usage mismatch")
            require(usage["prompt_tokens"] == token["prompt_tokens"] and usage["completion_tokens"] <= 384, "actual usage differs from capacity audit/cap")
            require(result["input_tokens"] == usage["prompt_tokens"] and result["output_tokens"] == usage["completion_tokens"], "result usage fields mismatch")
            require(physical_calls[call_id]["passed"] and physical_calls[call_id]["usage"] == usage, "physical/client usage mismatch")
            aliases = set(row["candidate_aliases"].values())
            parsed = strict_ranking(client["content"], aliases)
            require(parsed["valid"] == independent_valid(client["content"], aliases), "strict JSON acceptance differs from independent check")
            if client["finish_reason"] == "length":
                parsed["errors"].append("truncated_reader_output")
                parsed["valid"] = False
            require(result["parse"] == parsed and result["valid"] == parsed["valid"] and result["errors"] == parsed["errors"], "strict parse replay mismatch")
            reverse = {alias: item for item, alias in row["candidate_aliases"].items()}
            ranking = [reverse[alias] for alias in parsed["ranking"]] if parsed["valid"] else []
            require(result["ranking"] == ranking, "strict ranking replay mismatch")
            require(result["tool_state"] == state and result["tool_payload_sha256"] == token["tool_records_sha256"], "tool mapping mismatch")
            require(result["memory_sha256"] == digest(row["memories"][memory]) and result["prompt_sha256"] == digest(payload["messages"]), "memory/message binding mismatch")
            require(result["candidate_pool_sha256"] == row["candidate_pool_sha256"] and result["user_id"] == row["user_id"], "candidate/user binding mismatch")
            deployed = ranking if parsed["valid"] else row["tool_states"][state]["ranking"][:10]
            require(len(deployed) == len(set(deployed)) == 10 and set(deployed).issubset(row["candidates"]), "invalid frozen deployment fallback")
            total.update(usage)
            check.update(passed=True, client_call_id=call_id, strict_valid=parsed["valid"], fallback_required=not parsed["valid"],
                         fallback_tool_state=state, strict_ranking_sha256=digest(ranking), deployed_ranking_sha256=digest(deployed),
                         payload_sha256=digest(payload), usage=usage, result_sha256=file_hash(path),
                         started_sha256=file_hash(start_path), client_result_sha256=file_hash(client_path))
        except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
            check["error"] = str(exc)
            errors.append({"request_id": rid, "order": order, "arm": arm, "error": str(exc)})
        checks.append(check)
    if used != set(physical_calls) or dict(total) != physical["physical_usage_totals_known_calls_only"]:
        errors.append({"stage": "physical_totals", "error": "consumed call IDs or actual usage differ from physical ledger"})
    for suffix in ("started", "result"):
        ids = []
        for path in reader.glob("shard*/calls/*." + suffix + ".json"):
            item = read_json(path)
            if item.get("request_id") in selected:
                ids.append(item["client_call_id"])
        if len(ids) != expected or set(ids) != used:
            errors.append({"stage": suffix + "_coverage", "observed": len(ids), "error": "orphan, missing or duplicate call"})
    report = {"schema": "cross_domain_transfer_execution_integrity_v1", "stage": args.stage, "passed": not errors,
              "errors": errors, "users": len(rows), "expected_reader_calls": expected, "checked_reader_rows": len(checks),
              "passed_reader_rows": sum(row["passed"] for row in checks), "strict_valid_rows": sum(row.get("strict_valid", False) for row in checks),
              "cf_fallback_rows": sum(row.get("fallback_required", False) for row in checks), "actual_usage": dict(total),
              "physical_reconciliation_passed": physical["passed"], "physical_calls": physical["physical_completion_rows"],
              "llm_calls_issued_by_audit": 0, "labels_read": False, "recommendation_quality_used_for_gate": False,
              "scope": "Actual inputs and raw outputs replayed; invalid strict rankings remain empty, and deployment fallback uses the corresponding frozen tool top10. No recommendation metrics are computed.",
              "source_sha256": {str(fixture_path): file_hash(fixture_path), str(args.capacity_report): file_hash(args.capacity_report),
                                str(args.runtime_report): file_hash(args.runtime_report), str(Path(__file__)): file_hash(__file__)}, "call_sidecar": str(sidecar)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with sidecar.open("x") as stream:
        for row in checks:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    report["call_sidecar_sha256"] = file_hash(sidecar)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
