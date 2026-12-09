"""Audit all frozen calls with one explicit server-output recovery overlay.

Reads original caches and server ledgers without modifying either. A recovered
generation is never represented as an HTTP response received by the old client.
No labels, recommendation-quality metrics, models, or network APIs are used.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import traceback
sys.dont_write_bytecode = True

from reader_memory_core import digest, strict_ranking
from reader_memory_run import assigned_rows
from reconcile_reader_runtime import SERVERS, valid_usage
from cross_domain_transfer_execution_audit import independent_valid, local_path

ROOT = Path(__file__).resolve().parents[2]
ARMS = {"A": ("target", "target"), "B": ("target", "combined"),
        "C": ("cross", "target"), "D": ("cross", "combined")}
ORDERS = ("cf", "shuffled")
USAGE = ("prompt_tokens", "completion_tokens", "total_tokens")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def lines(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def unique(rows, key, label):
    values = {}
    for row in rows:
        k = key(row)
        require(k not in values, "duplicate " + label + ": " + str(k))
        values[k] = row
    return values


def semantic(row):
    return row["request_id"], row["order"], row["arm"]


def read_server_records(run_ids):
    physical, deliveries, snapshots = [], [], {}
    for pod, gpu, port, directory in SERVERS:
        path = ROOT / "runs/interecagent_reproduction" / directory / "requests.jsonl"
        h, size = hashlib.sha256(), 0
        with path.open("rb") as stream:
            for number, line in enumerate(stream, 1):
                h.update(line); size += len(line)
                row = json.loads(line)
                if row.get("client_run_id") not in run_ids:
                    continue
                record = {"row": row, "path": str(path), "line_number": number,
                          "line_sha256": hashlib.sha256(line.rstrip(b"\r\n")).hexdigest(),
                          "server": {"pod": pod, "gpu": gpu, "port": port, "directory": directory}}
                kind = row.get("record_type")
                require(kind in ("physical_completion", "delivery"), "unknown formal physical record")
                (physical if kind == "physical_completion" else deliveries).append(record)
        snapshots[str(path)] = {"read_prefix_sha256": h.hexdigest(), "read_prefix_bytes": size}
    return physical, deliveries, snapshots


def validate_recovery(doc, recovery_path, started, physical_record, delivery_record):
    """A preserved server output is a separate evidence class from client HTTP."""
    require(doc.get("schema") == "cross_domain_transfer_delivery_recovery_v1", "unknown recovery schema")
    require(doc.get("verification_passed") is True and doc.get("errors") == [], "recovery verification failed")
    require(doc.get("original_http_delivery_received") is False, "recovery falsely claims HTTP receipt")
    require(doc.get("llm_calls_issued_by_recovery") == 0 and doc.get("original_files_modified") is False,
            "recovery generated output or modified original records")
    p, d = physical_record["row"], delivery_record["row"]
    require(doc["physical_completion"] == p and doc["delivery_failure"] == d, "recovery differs from original server rows")
    require(p["status"] == "ok" and d["event"] == "response_delivery_failed", "generation/delivery status mismatch")
    require(d["error_type"] == "BrokenPipeError" and d["http_status"] == 200, "unexpected historical delivery failure")
    require(p["request_id"] == d["request_id"], "server request identity differs across physical/delivery rows")
    source = doc["source"]
    for prefix, record in (("physical", physical_record), ("delivery", delivery_record)):
        require(source[prefix + "_line_number"] == record["line_number"] and
                source[prefix + "_line_sha256"] == record["line_sha256"], "recovery original-line binding failed")
    require(local_path(source["ledger_path"]).resolve() == Path(physical_record["path"]).resolve(), "recovery ledger path mismatch")
    for prefix in ("started", "preflight"):
        require(sha(local_path(source[prefix + "_path"])) == source[prefix + "_sha256"], "recovery source file changed")
    server_manifest = local_path(source["server_manifest_path"])
    require(server_manifest.resolve() == Path(physical_record["path"]).parent / "manifest.json",
            "recovery server manifest path mismatch")
    require(sha(server_manifest) == source["server_manifest_sha256"], "recovery server manifest changed")
    require(sha(ROOT / "integrations/interecagent/cross_domain_transfer_recover_delivery.py") == source["recovery_script_sha256"], "recovery verifier changed")
    for name, expected in doc["tokenizer"]["files_sha256"].items():
        require(Path(name).name == name, "unsafe tokenizer artifact name")
        require(sha(local_path(doc["tokenizer"]["model_path"]) / name) == expected, "recovery tokenizer files changed")
    require(doc["tokenizer"]["files_sha256"], "missing tokenizer provenance")
    require(doc["client_call_id"] == started["client_call_id"] == p["client_call_id"] == d["client_call_id"], "recovery call identity mismatch")
    require(doc["run_id"] == started["run_id"] == p["client_run_id"] == d["client_run_id"], "recovery run mismatch")
    require(doc["key"] == started["key"] and doc["payload_sha256"] == digest(started["payload"]), "recovery key/payload mismatch")
    require(doc["generated_token_ids"] == p["generated_token_ids"] and
            doc["generated_token_ids_sha256"] == digest(p["generated_token_ids"]), "recovery generated-token binding failed")
    require(doc["server_returned_content"] == doc["raw_generated_text"] == p["returned_content"] == p["raw_generated_text"], "recovery content mismatch")
    require(doc["usage"] == p["usage"] and doc["finish_reason"] == p["finish_reason"], "recovery usage/finish mismatch")
    adapter = doc["client_record_adapter"]
    require(adapter.get("schema") == "server_completion_overlay_v1", "unknown overlay adapter schema")
    for key in ("client_call_id", "run_id", "request_id", "payload_sha256", "base_url"):
        require(adapter[key] == started[key], "overlay adapter identity mismatch: " + key)
    require(adapter["phase"] == "query" and adapter["status"] == "ok", "invalid adapter state")
    require(adapter["content"] == p["returned_content"] and adapter["usage"] == p["usage"] and adapter["finish_reason"] == p["finish_reason"], "adapter changes server output")
    require(adapter.get("reconstructed_from_server") is True and adapter.get("original_http_delivery_received") is False,
            "adapter loses recovery provenance")
    require(adapter.get("raw_response") is None and adapter.get("elapsed_seconds") is None,
            "adapter invents HTTP response or client latency")
    return adapter


def delivery_accounting(physical_ids, original_ok_ids, recovered_id, deliveries):
    require(recovered_id not in original_ok_ids, "recovered output already has an HTTP success")
    require(len(deliveries) == 1 and deliveries[0]["row"]["client_call_id"] == recovered_id,
            "expected exactly the preserved recovered delivery failure")
    require(set(original_ok_ids) | {recovered_id} == set(physical_ids), "logical/physical completion coverage differs")
    return {"original_http_received_rows": len(original_ok_ids), "server_recovered_rows": 1,
            "historical_delivery_failure_rows": len(deliveries), "delivery_failure_rows": len(deliveries),
            "unresolved_delivery_failure_rows": 0,
            "original_http_delivery_received_for_recovered_call": False}


def run_audit(args):
    fixture, reader = args.fixture_dir.resolve(), args.run_root.resolve()
    recovery_path = args.recovery_sidecar.resolve()
    all_rows = lines(fixture / "requests.jsonl")
    rows = unique(all_rows, lambda r:r["request_id"], "fixture request")
    require(len(rows) == 398 and len({r["user_id"] for r in all_rows}) == 398, "frozen confirmation population differs")
    expected_keys = {(rid, order, arm) for rid in rows for order in ORDERS for arm in ARMS}
    require(len(expected_keys) == 3184, "expected full factorial size differs")
    lock = read(reader / "EXECUTION_LOCK.json")
    require(lock["status"] == "PASS" and lock["expected_full_reader_rows"] == 3184, "execution lock missing/not passed")
    for name, value in lock["fixture_inputs"].items():
        require(sha(fixture / name) == value, "frozen fixture changed: " + name)
    for group in ("source_hashes", "audit_evidence_sha256"):
        for name, value in lock[group].items():
            require(sha(ROOT / name) == value, "frozen dependency changed: " + name)
    require(sha(ROOT / "integrations/interecagent/cross_domain_transfer_analysis.py") == lock["analysis_source_sha256"], "frozen analysis source changed")
    capacity = read(args.capacity_report)
    require(capacity["passed"] and capacity["token_capacity_passed"], "capacity gate failed")
    require(capacity["expected_prompts"] == capacity["audited_prompts"] == capacity["passed_prompts"] == 3184, "capacity coverage differs")
    bound = [value for name,value in capacity["source_file_sha256"].items() if name.endswith("/fixture/requests.jsonl")]
    require(bound == [sha(fixture / "requests.jsonl")], "capacity fixture binding differs")
    token_path = local_path(capacity["payload_sidecar"])
    require(sha(token_path) == capacity["payload_sidecar_sha256"], "capacity payload sidecar changed")
    tokens = unique(lines(token_path), semantic, "capacity semantic key")
    require(set(tokens) == expected_keys, "capacity semantic coverage differs")
    records, ledger, starts, clients, manifests, paths = {}, {}, {}, {}, {}, {}
    shard_expected = {}
    for index in range(3):
        shard = reader / ("shard" + str(index)); manifest = read(shard / "manifest.json")
        manifests[index] = manifest; config = manifest["configuration"]
        require(config["fixture_inputs"] == lock["fixture_inputs"] and config["source_hashes"] == lock["source_hashes"], "manifest/lock binding differs")
        require(config["cohort_request_ids"] == [r["request_id"] for r in all_rows], "manifest cohort order changed")
        require(config["shard_index"] == index and config["num_shards"] == 3, "manifest shard assignment differs")
        require(config["temperature"] == 0 and config["seed"] == 0 and config["reader_max_tokens"] == 384,
                "frozen generation configuration changed")
        require(config["http_retries"] == config["format_retries"] == 0, "unexpected retries configured")
        shard_expected[index] = {r["request_id"] for r in assigned_rows(all_rows,index,3)}
        for result in lines(shard / "results.jsonl"):
            key = semantic(result); require(key not in ledger, "duplicate reader ledger row")
            ledger[key] = result
        for path in sorted((shard / "results").glob("*.json")):
            result = read(path); key = semantic(result)
            require(key not in records and key[0] in shard_expected[index], "duplicate or wrongly assigned reader result")
            records[key] = (result, path, manifest)
        for suffix, destination in (("started", starts), ("result", clients)):
            for path in sorted((shard / "calls").glob("*." + suffix + ".json")):
                value = read(path); cid = value["client_call_id"]
                require(cid not in destination and value["run_id"] == manifest["run_id"], "duplicate/wrong-run client record")
                destination[cid] = value; paths[cid,suffix] = path
    require(set(records) == set(ledger) == expected_keys, "reader result files/ledger lack exact3184 coverage")
    run_ids = {m["run_id"] for m in manifests.values()}
    require(len(run_ids) == 3, "run IDs are not distinct")
    physical_rows, deliveries, snapshots = read_server_records(run_ids)
    physical = unique(physical_rows, lambda r:r["row"]["client_call_id"], "physical generation")
    require(len(physical) == len(starts) == 3184 and set(physical) == set(starts), "started/physical coverage differs")
    recovery = read(recovery_path); recovered_id = recovery["client_call_id"]
    require(recovered_id in physical and recovered_id not in clients, "recovery requires original client cache to remain absent")
    require(len(deliveries) == 1, "historical delivery failure count must remain one")
    adapter = validate_recovery(recovery,recovery_path,starts[recovered_id],physical[recovered_id],deliveries[0])
    require(all(c["status"] == "ok" for c in clients.values()), "an unrecovered client error remains")
    accounting = delivery_accounting(set(physical),set(clients),recovered_id,deliveries)
    effective_clients = dict(clients); effective_clients[recovered_id] = adapter
    require(set(effective_clients) == set(starts), "effective client/start coverage differs")
    checks, errors, used, totals = [], [], set(), Counter()
    for key in sorted(expected_keys):
        rid,order,arm = key
        check = {"request_id":rid,"order":order,"arm":arm,"passed":False}
        try:
            result,path,manifest = records[key]; row,token = rows[rid],tokens[key]
            cid = result["client_call_id"]; state,memory = ARMS[arm]
            require(cid not in used, "one generation reused by different experimental rows")
            used.add(cid)
            require(cid == manifest["run_id"] + "-" + digest(list(key))[:24], "call ID differs from frozen semantic key")
            require(result == ledger[key], "reader result differs from immutable ledger")
            require(path.name == digest(rid)[:24]+"."+order+"."+arm+".json", "reader result filename differs")
            start,client = starts[cid],effective_clients[cid]
            p = physical[cid]["row"]
            prompt_path = path.parent.parent / "preflight_prompts" / path.name
            payload = read(prompt_path)
            require(token["passed"] and sha(prompt_path) == token["file_sha256"], "preflight prompt changed")
            require(start["key"] == list(key) and start["phase"] == client["phase"] == "query", "call key/phase differs")
            require(payload == start["payload"] == p["requested"], "preflight/client/server actual payload differs")
            require(digest(payload) == start["payload_sha256"] == client["payload_sha256"] == token["payload_sha256"], "payload digest differs")
            require(start["http_max_retries"] == result["format_retry_count"] == 0, "request was retried")
            require(start["base_url"] == client["base_url"] == manifest["configuration"]["base_url"], "endpoint binding differs")
            require(start["base_url"].rstrip("/").endswith(":"+str(physical[cid]["server"]["port"])+"/v1"), "physical endpoint differs")
            for value in (start,client,result):
                require(value["client_call_id"] == cid and value["run_id"] == manifest["run_id"] and value["request_id"] == rid, "client/result identity differs")
            require(p["status"] == "ok" and p["client_run_id"] == manifest["run_id"], "physical generation failed or wrong run")
            eff=p["effective"]
            require(eff["temperature"] == 0 and eff["do_sample"] is False and eff["seed"] == 0 and
                    eff["stop"] == [] and eff["max_tokens"] == 384, "physical effective configuration differs")
            require(client["content"] == result["raw_response"] == p["returned_content"] == p["raw_generated_text"], "preserved raw content differs")
            require(client["finish_reason"] == result["finish_reason"] == p["finish_reason"], "finish reason differs")
            usage=client["usage"]
            require(valid_usage(usage) and usage == result["usage"] == p["usage"], "actual usage mismatch")
            require(usage["prompt_tokens"] == token["prompt_tokens"] and usage["completion_tokens"] <= 384 and
                    usage["completion_tokens"] == len(p["generated_token_ids"]), "actual token counts/cap differ")
            require(result["input_tokens"] == usage["prompt_tokens"] and result["output_tokens"] == usage["completion_tokens"], "reader token fields differ")
            recovered = cid == recovered_id
            if recovered:
                require(result.get("reconstructed_from_server") is True and result.get("original_http_delivery_received") is False,
                        "reader result hides server recovery")
                require(result.get("elapsed_seconds") is None, "recovered result invents client latency")
                provenance=result["recovery_provenance"]
                require(provenance["sidecar_sha256"] == sha(recovery_path) and
                        local_path(provenance["sidecar_path"]).resolve() == recovery_path and
                        provenance["adapter_schema"] == "server_completion_overlay_v1", "reader recovery provenance differs")
            else:
                require(not result.get("reconstructed_from_server",False), "unregistered recovered row")
                raw=client["raw_response"]
                require(isinstance(raw,dict) and len(raw["choices"]) == 1 and raw["id"] == p["request_id"], "raw HTTP/server identity differs")
                choice=raw["choices"][0]
                require(choice["message"]["content"] == client["content"] and choice["finish_reason"] == client["finish_reason"] and raw["usage"] == usage, "HTTP response fields differ")
            aliases=set(row["candidate_aliases"].values()); parsed=strict_ranking(client["content"],aliases)
            require(parsed["valid"] == independent_valid(client["content"],aliases), "independent strict parser disagrees")
            if client["finish_reason"] == "length":
                parsed["errors"].append("truncated_reader_output"); parsed["valid"]=False
            require(result["parse"] == parsed and result["valid"] == parsed["valid"] and result["errors"] == parsed["errors"], "strict parse replay differs")
            reverse={alias:item for item,alias in row["candidate_aliases"].items()}
            ranking=[reverse[a] for a in parsed["ranking"]] if parsed["valid"] else []
            require(result["ranking"] == ranking, "strict ranking replay differs")
            require(result["tool_state"] == state and result["tool_payload_sha256"] == token["tool_records_sha256"], "tool mapping differs")
            require(result["memory_sha256"] == digest(row["memories"][memory]) and result["prompt_sha256"] == digest(payload["messages"]), "memory/prompt binding differs")
            require(result["candidate_pool_sha256"] == row["candidate_pool_sha256"] and result["user_id"] == row["user_id"], "candidate/user binding differs")
            deployed=ranking if parsed["valid"] else row["tool_states"][state]["ranking"][:10]
            require(len(deployed) == len(set(deployed)) == 10 and set(deployed)<=set(row["candidates"]), "frozen CF fallback invalid")
            totals.update(usage)
            check.update(passed=True,client_call_id=cid,strict_valid=parsed["valid"],fallback_required=not parsed["valid"],
                original_http_delivery_received=not recovered,reconstructed_from_server=recovered,
                usage=usage,payload_sha256=digest(payload),result_sha256=sha(path),
                started_sha256=sha(paths[cid,"started"]),physical_line_sha256=physical[cid]["line_sha256"],
                original_client_result_sha256=None if recovered else sha(paths[cid,"result"]))
        except (OSError,KeyError,TypeError,ValueError,IndexError) as exc:
            check["error"]=str(exc); errors.append({"key":list(key),"error":str(exc)})
        checks.append(check)
    physical_totals={k:sum(r["row"]["usage"][k] for r in physical.values()) for k in USAGE}
    if used != set(physical) or dict(totals) != physical_totals:
        errors.append({"error":"logical call IDs or token totals differ from all physical generations"})
    report={"schema":"cross_domain_transfer_recovered_completion_integrity_v1","passed":not errors,"errors":errors,
        "users":398,"expected_reader_calls":3184,"checked_reader_rows":len(checks),
        "passed_reader_rows":sum(c["passed"] for c in checks),
        "strict_valid_rows":sum(c.get("strict_valid",False) for c in checks),
        "cf_fallback_rows":sum(c.get("fallback_required",False) for c in checks),
        "physical_completion_rows":len(physical_rows),"unique_client_call_ids":len(physical),
        "duplicate_physical_generations":len(physical_rows)-len(physical),
        "original_client_result_rows":len(clients),"effective_completion_rows":len(effective_clients),
        **accounting,"actual_usage":dict(totals),"physical_usage_totals_known_calls_only":physical_totals,
        "run_ids":sorted(run_ids),"recovered_call_id":recovered_id,
        "latency_policy":"Recovered client latency remains null; server generation duration is separately observed. No GPU-utilization estimate is reported.",
        "llm_calls_issued_by_audit":0,"labels_read":False,"recommendation_quality_used_for_gate":False,
        "original_cache_modified":False,"recovery_sidecar":str(recovery_path),"recovery_sidecar_sha256":sha(recovery_path),
        "server_ledger_snapshots":snapshots,
        "source_sha256":{str(fixture/"requests.jsonl"):sha(fixture/"requests.jsonl"),
            str(reader/"EXECUTION_LOCK.json"):sha(reader/"EXECUTION_LOCK.json"),
            str(args.capacity_report):sha(args.capacity_report),str(Path(__file__)):sha(__file__),
            **{str(reader/("shard"+str(i))/"manifest.json"):sha(reader/("shard"+str(i))/"manifest.json") for i in range(3)}}}
    return report,checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("fixture-dir","run-root","capacity-report","recovery-sidecar","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args(); sidecar=args.output.with_name(args.output.stem+".calls.jsonl")
    require(not args.output.exists() and not sidecar.exists(),"audit outputs already exist")
    try:
        report,checks=run_audit(args)
    except Exception as exc:
        report={"schema":"cross_domain_transfer_recovered_completion_integrity_v1","passed":False,
            "errors":[{"type":type(exc).__name__,"error":str(exc)}],"traceback":traceback.format_exc(),
            "llm_calls_issued_by_audit":0,"original_cache_modified":False}
        checks=[]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with sidecar.open("x") as stream:
        for row in checks:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
    report.update(created_utc=datetime.now(timezone.utc).isoformat(),call_sidecar=str(sidecar),call_sidecar_sha256=sha(sidecar))
    with args.output.open("x") as stream:json.dump(report,stream,indent=2,ensure_ascii=False,allow_nan=False);stream.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("source_sha256","server_ledger_snapshots","traceback")},ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 2)


if __name__=="__main__":main()
