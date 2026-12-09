#!/usr/bin/env python3
"""Verify an existing undelivered generation without inference or cache mutation."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--client-call-id", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--server-manifest", type=Path, required=True)
    parser.add_argument("--expected-chat-template-sha256", required=True)
    parser.add_argument("--expected-transformers-version", default="5.16.1")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Output already exists; preserve earlier recovery records")
    report = {"schema": "cross_domain_transfer_delivery_recovery_v1",
              "verification_passed": False, "errors": [],
              "client_call_id": args.client_call_id,
              "original_http_delivery_received": False,
              "llm_calls_issued_by_recovery": 0,
              "original_files_modified": False,
              "output_source": "existing_server_physical_completion",
              "scope": "Offline verification of an existing generation; not an HTTP client result."}
    try:
        started_paths = list(args.run_root.glob("shard*/calls/" + args.client_call_id + ".started.json"))
        require(len(started_paths) == 1, "Expected exactly one original client started record")
        started_path = started_paths[0]
        started = json.loads(started_path.read_text())
        require(not started_path.with_name(args.client_call_id + ".result.json").exists(),
                "Client result already exists; this recovery is only for undelivered calls")
        require(started["client_call_id"] == args.client_call_id, "Client identity mismatch")
        require(started.get("http_max_retries") == 0, "Original call did not forbid automatic retries")
        require(started["payload_sha256"] == digest(started["payload"]), "Started payload digest mismatch")
        key = started["key"]
        require(len(key) == 3 and key[0] == started["request_id"], "Started request key mismatch")
        rid, order, arm = key
        prompt_path = started_path.parent.parent / "preflight_prompts" / (
            digest(rid)[:24] + "." + order + "." + arm + ".json")
        require(json.loads(prompt_path.read_text()) == started["payload"], "Payload differs from frozen preflight")
        rows = []
        for number, line in enumerate(args.ledger.read_bytes().splitlines(), 1):
            row = json.loads(line)
            if row.get("client_call_id") == args.client_call_id:
                rows.append((number, hashlib.sha256(line).hexdigest(), row))
        physical = [x for x in rows if x[2].get("record_type") == "physical_completion"]
        deliveries = [x for x in rows if x[2].get("record_type") == "delivery"]
        require(len(physical) == 1, "Expected exactly one physical generation")
        require(len(deliveries) == 1 and len(rows) == 2, "Expected one explicit delivery-failure record")
        p, d = physical[0][2], deliveries[0][2]
        require(p["status"] == "ok", "Physical generation was not successful")
        require(d.get("event") == "response_delivery_failed" and d.get("error_type") == "BrokenPipeError",
                "Unexpected delivery failure type")
        require(d.get("http_status") == 200, "Unexpected attempted HTTP status")
        require(p["request_id"] == d["request_id"], "Physical/delivery request identity mismatch")
        require(p["client_run_id"] == d["client_run_id"] == started["run_id"], "Run identity mismatch")
        require(p["requested"] == started["payload"], "Server request differs from original client payload")
        manifest = json.loads(args.server_manifest.read_text())
        require(manifest["model"] == started["payload"]["model"], "Server model mismatch")
        require(manifest["chat_template_sha256"] == args.expected_chat_template_sha256,
                "Server manifest template mismatch")
        require(manifest["runtime"]["transformers"] == args.expected_transformers_version,
                "Server manifest tokenizer version mismatch")
        require(started["payload"].get("stop") == [], "Stop processing requires separate recovery validation")
        require(p.get("matched_stop") is None, "Unexpected server stop match")
        require(p["returned_content"] == p["raw_generated_text"], "Returned content differs from raw generation")
        ids = p["generated_token_ids"]
        require(isinstance(ids, list) and all(type(x) is int and x >= 0 for x in ids), "Invalid generated IDs")
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import transformers
        from transformers import AutoTokenizer
        require(transformers.__version__ == args.expected_transformers_version, "Tokenizer runtime version mismatch")
        tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True, trust_remote_code=False)
        template_hash = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
        require(template_hash == args.expected_chat_template_sha256, "Server chat template hash mismatch")
        decoded = tokenizer.decode(ids, skip_special_tokens=True)
        require(decoded == p["raw_generated_text"], "Generated IDs do not decode to the preserved raw text")
        input_ids = tokenizer.apply_chat_template(started["payload"]["messages"], tokenize=True,
                                                  add_generation_prompt=True, return_dict=False)
        usage = p["usage"]
        require(usage["prompt_tokens"] == len(input_ids), "Physical prompt-token count mismatch")
        require(usage["completion_tokens"] == len(ids), "Physical completion-token count mismatch")
        require(usage["total_tokens"] == len(input_ids) + len(ids), "Physical total-token count mismatch")
        require(len(ids) <= started["payload"]["max_tokens"], "Output exceeds frozen token limit")
        files = ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt", "config.json"]
        report.update({"verification_passed": True, "run_id": started["run_id"], "request_id": rid,
                       "key": key, "payload_sha256": started["payload_sha256"],
                       "server_returned_content": p["returned_content"], "raw_generated_text": p["raw_generated_text"],
                       "generated_token_ids": ids, "generated_token_ids_sha256": digest(ids),
                       "finish_reason": p["finish_reason"], "usage": usage,
                       "physical_completion": p, "delivery_failure": d,
                       "client_record_adapter": {
                           "schema": "server_completion_overlay_v1", "status": "ok",
                           "client_call_id": args.client_call_id, "run_id": started["run_id"],
                           "request_id": rid, "phase": started["phase"], "base_url": started["base_url"],
                           "payload_sha256": started["payload_sha256"], "content": p["returned_content"],
                           "finish_reason": p["finish_reason"], "usage": usage, "raw_response": None,
                           "elapsed_seconds": None, "reconstructed_from_server": True,
                           "original_http_delivery_received": False,
                           "source_record_type": "physical_completion", "source_request_id": p["request_id"]},
                       "tokenizer": {"model_path": str(args.model_path), "transformers_version": transformers.__version__,
                                     "chat_template_sha256": template_hash,
                                     "files_sha256": {name: sha(args.model_path / name) for name in files if (args.model_path / name).is_file()}},
                       "source": {"started_path": str(started_path), "started_sha256": sha(started_path),
                                  "preflight_path": str(prompt_path), "preflight_sha256": sha(prompt_path),
                                  "ledger_path": str(args.ledger), "ledger_snapshot_sha256": sha(args.ledger),
                                  "physical_line_number": physical[0][0], "physical_line_sha256": physical[0][1],
                                  "delivery_line_number": deliveries[0][0], "delivery_line_sha256": deliveries[0][1],
                                  "server_manifest_path": str(args.server_manifest), "server_manifest_sha256": sha(args.server_manifest),
                                  "recovery_script_sha256": sha(__file__)}})
    except Exception as exc:
        report["errors"].append({"type": type(exc).__name__, "message": str(exc)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({key: report[key] for key in ("verification_passed", "errors", "client_call_id",
                                                  "original_http_delivery_received", "llm_calls_issued_by_recovery")}, ensure_ascii=False))
    raise SystemExit(0 if report["verification_passed"] else 1)


if __name__ == "__main__":
    main()
