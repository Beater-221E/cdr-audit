"""Fixed-trajectory, full-candidate L0/LF/LS reader experiment. No planner calls.

Each output directory is one fixed shard/endpoint. Smoke filtering happens only
after assignment over the complete frozen cohort. Resume never repeats a call.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import urllib.error
import urllib.request
import uuid

from reader_memory_core import canonical, digest, validate_row, build_tool_payload, reader_messages, summary_messages, strict_ranking, strict_summary

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
ARMS, ORDERS = ("L0", "LF", "LS"), ("cf", "shuffle")
READER_CAP, SUMMARY_CAP = 384, 512


class ExperimentStop(RuntimeError):
    pass


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def append(path, value):
    with path.open("a") as stream:
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def now():
    return datetime.now(timezone.utc).isoformat()


def api_payload(model, messages, cap):
    return {"model": model, "messages": messages, "temperature": 0.0, "seed": 0, "stop": [], "max_tokens": cap}


def valid_usage(usage):
    keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    return (isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in keys)
            and usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"])


class Client:
    def __init__(self, base_url, model, output, run_id, timeout=180):
        self.base_url, self.model, self.output, self.run_id, self.timeout = base_url.rstrip("/"), model, output, run_id, timeout

    def call(self, key, messages, cap, phase, request_id):
        payload = api_payload(self.model, messages, cap)
        call_id = self.run_id + "-" + digest(key)[:24]
        directory = self.output / "calls"
        started, completed = directory / (call_id + ".started.json"), directory / (call_id + ".result.json")
        if completed.exists():
            record = read(completed)
            if record["payload_sha256"] != digest(payload):
                raise ExperimentStop("cached call payload mismatch")
            if record["status"] != "ok":
                raise ExperimentStop("prior failed call needs cost/runtime reconciliation; no automatic retry: " + call_id)
            return record
        if started.exists():
            raise ExperimentStop("interrupted call has unknown status; no automatic resend: " + call_id)
        begin = {"client_call_id": call_id, "run_id": self.run_id, "phase": phase, "request_id": request_id,
                 "base_url": self.base_url, "key": key, "payload_sha256": digest(payload), "payload": payload,
                 "started_utc": now(), "http_max_retries": 0}
        save_new(started, begin)
        append(self.output / "events.jsonl", {"event": "call_started", **begin})
        before = time.monotonic()
        raw, usage = None, None
        try:
            request = urllib.request.Request(self.base_url + "/chat/completions", data=canonical(payload).encode(),
                headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY",
                         "X-Experiment-Run": self.run_id, "X-Experiment-Client-Call": call_id})
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = json.loads(response.read().decode())
            usage = raw.get("usage")
            if not valid_usage(usage):
                raise ExperimentStop("missing or malformed actual token usage")
            choice = raw["choices"][0]
            content = choice["message"]["content"]
            if not isinstance(content, str):
                raise ExperimentStop("API response content is not a string")
            record = {"status": "ok", "client_call_id": call_id, "run_id": self.run_id, "phase": phase,
                      "request_id": request_id, "payload_sha256": digest(payload), "base_url": self.base_url,
                      "raw_response": raw, "content": content, "finish_reason": choice.get("finish_reason"),
                      "usage": usage, "elapsed_seconds": time.monotonic() - before, "finished_utc": now()}
        except Exception as exc:
            record = {"status": "error_shard_stopped", "client_call_id": call_id, "run_id": self.run_id,
                      "request_id": request_id, "phase": phase, "payload_sha256": digest(payload), "base_url": self.base_url,
                      "error_type": type(exc).__name__, "error": str(exc), "usage": usage if valid_usage(usage) else None,
                      "raw_response_if_received": raw,
                      "cost_status": "known_actual_usage" if valid_usage(usage) else "unknown_until_server_ledger_reconciliation_not_zero",
                      "elapsed_seconds": time.monotonic() - before, "finished_utc": now()}
            save_new(completed, record)
            append(self.output / "events.jsonl", {"event": "call_failed_shard_stopped", **record})
            raise ExperimentStop("API/runtime/usage failure: " + call_id) from exc
        save_new(completed, record)
        append(self.output / "events.jsonl", {"event": "call_completed", **record})
        return record


def load_classes():
    os.environ.setdefault("DOMAIN", "beauty_product")
    sys.path.insert(0, str(ROOT / "third_party/RecAI/InteRecAgent"))
    from llm4crs.buffer import CandidateBuffer
    from llm4crs.agent_plan_first_openai import ToolBox
    from llm4crs.mapper import MapTool
    return CandidateBuffer, ToolBox, MapTool


def summary_cache(client, row):
    messages = summary_messages(row["history_facts"])
    key = digest({"history_facts_sha256": row["history_facts_sha256"], "messages": messages,
                  "model": client.model, "max_tokens": SUMMARY_CAP, "temperature": 0, "seed": 0})
    path = client.output / "summaries" / (key + ".json")
    if path.exists():
        return read(path)
    call = client.call("summary:" + key, messages, SUMMARY_CAP, "memory_construction", row["request_id"])
    parsed = strict_summary(call["content"], row["history_facts"], call["finish_reason"])
    value = {"summary_cache_key": key, "history_facts_sha256": row["history_facts_sha256"],
             "request_id": row["request_id"], "client_call_id": call["client_call_id"], "usage": call["usage"],
             "raw_response": call["content"], "finish_reason": call["finish_reason"], "parse": parsed,
             "actual_mode": "LS" if parsed["valid"] else "LS_summary_invalid_fallback_LF",
             "memory_text": canonical(parsed["value"]) if parsed["valid"] else canonical(row["history_facts"]),
             "source_fact_ids": parsed["value"]["source_fact_ids"] if parsed["valid"] else [f["fact_id"] for f in row["history_facts"]],
             "cost_phase": "memory_construction_once_per_history_hash", "update_llm_cost": "not_measured_static_history_snapshot"}
    save_new(path, value)
    append(client.output / "summaries.jsonl", value)
    return value


def make_manifest(args, rows):
    sources = [Path(__file__), Path(__file__).with_name("reader_memory_core.py"),
               Path(__file__).with_name("tool_safety_adapter.py"), Path(__file__).with_name("run_fixed_candidate_pilot.py")]
    return {"schema": "controlled_reader_memory_v1", "model": args.engine, "base_url": args.base_url,
            "fixture_inputs": {name: file_hash(args.fixture_dir / name) for name in ("requests.json", "tool_states.json", "manifest.json")},
            "source_hashes": {str(path.relative_to(ROOT)): file_hash(path) for path in sources},
            "cohort_request_ids": [row["request_id"] for row in rows], "shard_index": args.shard_index, "num_shards": args.num_shards,
            "arms": list(ARMS), "orders": list(ORDERS), "temperature": 0, "seed": 0,
            "reader_max_tokens": READER_CAP, "summary_max_tokens": SUMMARY_CAP, "http_retries": 0, "format_retries": 0,
            "invalid_reader_policy": "strict invalid-as-zero; deployed CF top10 fallback; keep all rows",
            "invalid_summary_policy": "record invalid and use the same LF facts; actual_mode declared",
            "transport_unknown_usage_tool_failure_policy": "stop shard immediately; do not fabricate zero tokens or complete remaining rows",
            "architecture": "controlled fixed CF -> display permutation -> upstream Map(max_rec_num=50) -> explicit reader; no autonomous planner",
            "scope": "exploratory reused development users; all 50 candidates exposed; frozen collaborative prior; no original-paper result reproduction",
            "labels_read_by_runner": False, "memory_scope": "full target-domain prefix, same behavior state for all arms",
            "llm_cost_phases": {"planner": 0, "LF_construction": 0, "L0_construction": 0, "LS_construction": "actual cached summary call usage", "updates": "not measured", "query": "actual reader input/output including all tool output"}}


def assigned_rows(rows, shard_index, num_shards, selected_ids=None):
    assigned = [row for i, row in enumerate(rows) if i % num_shards == shard_index]
    return [row for row in assigned if selected_ids is None or row["request_id"] in selected_ids]


def run(args):
    rows, states = read(args.fixture_dir / "requests.json"), read(args.fixture_dir / "tool_states.json")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard index")
    if len({row["request_id"] for row in rows}) != len(rows):
        raise ValueError("duplicate request IDs")
    for row in rows:
        validate_row(row, states[row["request_id"]])
    config = make_manifest(args, rows)
    output = args.output_dir
    path = output / "manifest.json"
    if path.exists():
        if not args.resume:
            raise ValueError("output already exists; explicit --resume required")
        manifest = read(path)
        if manifest["configuration"] != config:
            raise ValueError("resume configuration/source/fixture changed; preserve this run and use a new output directory")
    else:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError("nonempty output without manifest")
        manifest = {"run_id": "reader-memory-" + uuid.uuid4().hex[:16], "created_utc": now(), "configuration": config}
        save_new(path, manifest)
    selected = set(read(args.request_ids_file)) if args.request_ids_file else None
    if selected is not None and not selected.issubset({row["request_id"] for row in rows}):
        raise ValueError("unknown selected request ID")
    active = assigned_rows(rows, args.shard_index, args.num_shards, selected)
    append(output / "invocations.jsonl", {"time": now(), "preflight_only": args.preflight_only,
           "selected_request_ids": [row["request_id"] for row in active], "filter_applied_after_full_cohort_sharding": True})
    classes = load_classes()
    client = Client(args.base_url, args.engine, output, manifest["run_id"], args.timeout)
    if not args.preflight_only and active:
        with urllib.request.urlopen(args.base_url.rstrip("/") + "/models", timeout=30) as response:
            models = json.loads(response.read())
        if args.engine not in {m["id"] for m in models["data"]}:
            raise ExperimentStop("endpoint does not expose the frozen model")
    completed = 0
    for row in active:
        rid, state = row["request_id"], states[row["request_id"]]
        token_key = digest(rid)[:24]
        facts = canonical(row["history_facts"])
        summary = None if args.preflight_only else summary_cache(client, row)
        for order in ORDERS:
            tool_path = output / "tool_payloads" / (token_key + "." + order + ".json")
            if tool_path.exists():
                tool = read(tool_path)
            else:
                tool = build_tool_payload(row, state, order, classes)
                save_new(tool_path, tool)
            if tool["history_sha256"] != row["history_sha256"] or tool["exposed_count"] != 50:
                raise ExperimentStop("cached tool payload state mismatch")
            cf = [row["candidate_aliases"][item] for item in state["full"]["ranking"]]
            for arm in ARMS:
                result_path = output / "results" / (token_key + "." + order + "." + arm + ".json")
                if result_path.exists():
                    completed += 1
                    continue
                if arm == "LS" and args.preflight_only:
                    messages = summary_messages(row["history_facts"])
                    payload_path = output / "preflight_prompts" / (token_key + ".summary.json")
                    if not payload_path.exists():
                        save_new(payload_path, api_payload(args.engine, messages, SUMMARY_CAP))
                    continue
                if arm == "LS" and summary is None:
                    summary = summary_cache(client, row)
                memory = "No textual memory provided." if arm == "L0" else (facts if arm == "LF" else summary["memory_text"])
                messages = reader_messages(row["request"], memory, tool["output"])
                if args.preflight_only:
                    payload_path = output / "preflight_prompts" / (token_key + "." + order + "." + arm + ".json")
                    if not payload_path.exists():
                        save_new(payload_path, api_payload(args.engine, messages, READER_CAP))
                    continue
                call = client.call([rid, order, arm], messages, READER_CAP, "query", rid)
                parsed = strict_ranking(call["content"], set(row["candidate_aliases"].values()))
                if call["finish_reason"] == "length":
                    parsed["errors"].append("truncated_reader_output")
                    parsed["valid"] = False
                value = {"schema": "controlled_reader_result_v1", "request_id": rid, "user_id": row["user_id"], "domain": row["domain"],
                         "arm": arm, "order": order, "run_id": manifest["run_id"],
                         "memory_actual_mode": arm if arm != "LS" else summary["actual_mode"],
                         "summary_cache_key": summary["summary_cache_key"] if arm == "LS" else None,
                         "summary_call_id": summary["client_call_id"] if arm == "LS" else None,
                         "source_fact_ids": ([] if arm == "L0" else [f["fact_id"] for f in row["history_facts"]]) if arm != "LS" else summary["source_fact_ids"],
                         "history_sha256": row["history_sha256"], "history_facts_sha256": row["history_facts_sha256"],
                         "candidate_pool_sha256": row["candidate_pool_sha256"], "tool_payload_sha256": tool["payload_sha256"],
                         "prompt_sha256": digest(messages), "actual_tool_trace": tool["trace"], "exposed_candidate_aliases": [r["id"] for r in tool["records"]],
                         "cf_ranking_aliases": cf, "raw_response": call["content"], "finish_reason": call["finish_reason"], "parse": parsed,
                         "strict_ranking_aliases": parsed["ranking"] if parsed["valid"] else [],
                         "deployed_ranking_aliases": parsed["ranking"] if parsed["valid"] else cf[:10],
                         "fallback_reason": None if parsed["valid"] else "invalid_reader_output:" + ",".join(parsed["errors"]),
                         "client_call_id": call["client_call_id"], "usage": call["usage"], "elapsed_seconds": call["elapsed_seconds"],
                         "planner_llm_calls": 0, "format_retry_count": 0, "history_length": len(row["history"]), "completed_utc": now()}
                save_new(result_path, value)
                append(output / "results.jsonl", value)
                completed += 1
                print(canonical({"event": "reader_row_completed", "request_id": rid, "arm": arm, "order": order, "valid": parsed["valid"], "call_id": call["client_call_id"]}), flush=True)
    status = {"status": "preflight_complete_no_llm" if args.preflight_only else "selected_requests_complete",
              "selected_users": len(active), "completed_reader_rows": completed, "expected_reader_rows": len(active) * 6,
              "finished_utc": now(), "run_id": manifest["run_id"]}
    append(output / "statuses.jsonl", status)
    print(canonical(status), flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--base-url", default="http://127.0.0.1:18090/v1")
    p.add_argument("--engine", default="Qwen2.5-7B-Instruct")
    p.add_argument("--request-ids-file", type=Path)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--preflight-only", action="store_true")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    try:
        run(args)
    except Exception as exc:
        if args.output_dir.exists():
            append(args.output_dir / "statuses.jsonl", {"status": "shard_stopped", "error_type": type(exc).__name__, "error": str(exc), "finished_utc": now(), "traceback": traceback.format_exc()})
        print(canonical({"status": "shard_stopped", "error_type": type(exc).__name__, "error": str(exc)}), flush=True)
        raise SystemExit(2)
