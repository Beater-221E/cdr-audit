"""Frozen six-arm cross-domain experiment: four readers, two offline CF arms.

The runner never opens labels. It reuses the audited no-retry HTTP client and
the original reader prompt/native Map tool. Both CF states share presentation
orders. Completed smoke calls are reused in the full run.
"""
import argparse
import fcntl
import json
import math
from pathlib import Path
import sys
import traceback
import urllib.request
import uuid

from reader_memory_core import canonical, digest, reader_messages, strict_ranking
from reader_memory_run import (Client, ExperimentStop, api_payload, append,
                               assigned_rows, file_hash, load_classes, now,
                               read, save_new)

ROOT = Path(__file__).resolve().parents[2]
ARMS = {"A": ("target", "target"), "B": ("target", "combined"),
        "C": ("cross", "target"), "D": ("cross", "combined")}
ORDERS = ("cf", "shuffled")
CAP = 384
sys.dont_write_bytecode = True


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_request(row):
    items = row["candidates"]
    require(len(items) == len(set(items)) == 50, "50 unique candidates required")
    require(not any(k in row for k in ("target_id", "target", "target_item_id", "target_rating")), "labels in runner input")
    require(row["domain"] != row["source_domain"], "source equals target domain")
    require(set(row["candidate_aliases"]) == set(items)
            and set(row["candidate_aliases"].values()) == {"C%02d" % (i + 1) for i in range(50)}, "alias bijection mismatch")
    require(set(row["candidate_metadata"]) == set(items), "candidate metadata mismatch")
    require(row["candidate_pool_sha256"] == digest(items), "candidate hash mismatch")
    require(set(row["tool_states"]) == {"target", "cross"}, "tool states mismatch")
    for name, state in row["tool_states"].items():
        ranks, scores = state["ranking"], state["raw_scores"]
        require(len(ranks) == 50 and set(ranks) == set(items) == set(scores), "tool candidate mismatch: " + name)
        require(all(math.isfinite(float(x)) for x in scores.values()), "nonfinite score")
        require(all(float(scores[a]) >= float(scores[b]) for a, b in zip(ranks, ranks[1:])), "nonmonotonic CF ranking")
    require(row["candidate_orders"]["cf"] == row["tool_states"]["target"]["ranking"], "shared CF display order mismatch")
    require(set(row["candidate_orders"]) == set(ORDERS), "order names mismatch")
    for order in ORDERS:
        require(len(row["candidate_orders"][order]) == 50 and set(row["candidate_orders"][order]) == set(items), "invalid display permutation")
    memories = row["memories"]
    require(all(isinstance(memories[k], str) and memories[k] for k in ("target", "source", "combined")), "missing memory")
    require(memories["combined"] == memories["target"] + "\n\n" + memories["source"], "target memory changed when adding source")
    for key, domain in (("history_facts", row["domain"]), ("source_history_facts", row["source_domain"])):
        facts = row[key]
        require(bool(facts), "empty factual prefix")
        require(len({f["fact_id"] for f in facts}) == len(facts), "duplicate fact IDs")
        require(row[key + "_sha256"] == digest(facts), "fact hash mismatch")
        require(all(float(f["timestamp"]) < float(row["prediction_timestamp"]) for f in facts), "future history")
        require(all(f.get("domain", domain) == domain for f in facts), "wrong history domain")
    require(not set(items).intersection(f["item_id"] for f in row["history_facts"]), "seen item in candidates")


def build_tool(row, tool_name, order, classes):
    """Execute the native CF -> common presentation -> Map trajectory."""
    from run_fixed_candidate_pilot import FixedCorpus, FrozenSVDTool
    from tool_safety_adapter import make_safe_candidate_buffer_class, make_safe_toolbox_class
    CandidateBuffer, ToolBox, MapTool = classes
    state = row["tool_states"][tool_name]
    ranks = {item: j + 1 for j, item in enumerate(state["ranking"])}
    records = [{"id": row["candidate_aliases"][item], "cf_rank": ranks[item],
                "cf_score": float(state["raw_scores"][item]),
                **{k: str(row["candidate_metadata"][item].get(k, "")) for k in ("title", "categories", "brand")}}
               for item in row["candidate_orders"][order]]
    by_alias = {r["id"]: r for r in records}

    class Corpus(FixedCorpus):
        def convert_id_2_info(self, ids, col_names):
            require(col_names == ["title"], "unexpected Map columns")
            items = [self.items[int(i)] for i in ids]
            actual = [by_alias[row["candidate_aliases"][item]] for item in items]
            self.map_calls.append({"item_ids": items, "records": actual})
            return {"title": [canonical(record) for record in actual]}

    corpus = Corpus(row)
    buffer = make_safe_candidate_buffer_class(CandidateBuffer)(corpus, num_limit=50)
    require(list(buffer.get()) == list(range(1, 51)), "native candidate initialization mismatch")
    ranker = FrozenSVDTool(corpus, buffer, {"candidates": row["candidates"], "full": state})

    class Presentation:
        name = "2. Fixed Presentation Ordering Tool"
        desc = "Apply the common frozen display order, preserving each tool's scores and ranks."

        def run(self, inputs):
            require(json.loads(inputs) == {"order": order}, "unexpected order input")
            require([corpus.items[i] for i in buffer.get()] == state["ranking"], "frozen tool rank mismatch")
            buffer.push(self.name, [corpus.ids[item] for item in row["candidate_orders"][order]])
            return "Applied the shared full 50-item permutation; tool scores and ranks are unchanged."

    ordering = Presentation()
    mapper = MapTool("Candidate Map Tool", "Map all 50 candidates with frozen scores and metadata.", corpus, buffer, max_rec_num=50)
    trace = []
    for tool in (ranker, ordering, mapper):
        original = tool.run

        def traced(inputs, original=original, name=tool.name):
            before = list(buffer.get())
            result = original(inputs)
            trace.append({"tool": name, "input": inputs, "ids_before": before,
                          "ids_after": list(buffer.get()), "output": result})
            return result
        tool.run = traced
    box = make_safe_toolbox_class(ToolBox)("ToolExecutor", "Fixed cross-domain experiment; no planner.", {t.name: t for t in (ranker, ordering, mapper)})
    plan = [{"tool_name": "Fixed Behavior Ranking Tool", "input": {}},
            {"tool_name": "Fixed Presentation Ordering Tool", "input": {"order": order}},
            {"tool_name": "Candidate Map Tool", "input": 50}]
    success, output = box.run(canonical(plan))
    require(success and len(corpus.map_calls) == len(ranker.calls) == 1, "native tool trajectory failed")
    require(corpus.map_calls[0] == {"item_ids": row["candidate_orders"][order], "records": records}, "Map output mismatch")
    require(ranker.calls[0]["ranking"] == state["ranking"], "executed CF rank mismatch")
    return {"output": output, "records": records, "trace": trace, "fixed_plan": plan,
            "payload_sha256": digest(records), "tool_state_sha256": digest(state),
            "tool_state": tool_name, "candidate_order": order, "exposed_count": 50}


def configuration(args, rows):
    sources = [Path(__file__), Path(__file__).with_name("reader_memory_run.py"),
               Path(__file__).with_name("reader_memory_core.py"), Path(__file__).with_name("tool_safety_adapter.py"),
               Path(__file__).with_name("run_fixed_candidate_pilot.py")]
    return {"schema": "cross_domain_transfer_v1", "model": args.engine, "base_url": args.base_url,
            "fixture_inputs": {name: file_hash(args.fixture_dir / name) for name in ("requests.jsonl", "manifest.json", "protocol.json", "selection.json")},
            "source_hashes": {str(p.relative_to(ROOT)): file_hash(p) for p in sources},
            "cohort_request_ids": [r["request_id"] for r in rows], "shard_index": args.shard_index,
            "num_shards": args.num_shards, "arms": list(ARMS), "orders": list(ORDERS),
            "reader_max_tokens": CAP, "temperature": 0, "seed": 0, "http_retries": 0,
            "format_retries": 0, "labels_read_by_runner": False, "memory_llm_calls": 0,
            "architecture": "frozen CF -> common display order -> native Map(all50) -> reader; no planner",
            "scope": "Natural common C0 top50; missing target is not injected or filtered; independent native backend evaluation is separate."}


def run_locked(args):
    rows = [json.loads(line) for line in (args.fixture_dir / "requests.jsonl").read_text().splitlines() if line.strip()]
    require(0 <= args.shard_index < args.num_shards, "invalid shard")
    require(len({r["request_id"] for r in rows}) == len(rows), "duplicate request")
    require(len({r["user_id"] for r in rows}) == len(rows), "one target per independent user required")
    for row in rows:
        validate_request(row)
    config = configuration(args, rows)
    path = args.output_dir / "manifest.json"
    if path.exists():
        require(args.resume, "explicit --resume required")
        manifest = read(path)
        require(manifest["configuration"] == config, "resume source/fixture/configuration changed; use a new run directory")
    else:
        require(not any(p.name != ".runner.lock" for p in args.output_dir.iterdir()), "nonempty output without manifest")
        manifest = {"run_id": "cross-domain-" + uuid.uuid4().hex[:16], "created_utc": now(), "configuration": config}
        save_new(path, manifest)
    selected = set(read(args.request_ids_file)) if args.request_ids_file else None
    require(selected is None or selected.issubset({r["request_id"] for r in rows}), "unknown selected request")
    if not args.preflight_only:
        lock_path = args.output_dir.parent / "EXECUTION_LOCK.json"
        require(lock_path.exists(), "preflight execution lock is required before inference")
        execution_lock = read(lock_path)
        require(execution_lock.get("status") == "PASS", "preflight gate has not passed")
        require(execution_lock["fixture_inputs"] == config["fixture_inputs"], "execution-lock fixture mismatch")
        require(execution_lock["source_hashes"] == config["source_hashes"], "execution-lock source mismatch")
        smoke_ids = set(read(args.fixture_dir / "selection.json")["smoke_request_ids"])
        if selected is None or not selected.issubset(smoke_ids):
            gate_path = args.output_dir.parent / "SMOKE_GATE.json"
            require(gate_path.exists(), "smoke integrity/runtime gate required before full run")
            gate = read(gate_path)
            require(gate.get("status") == "PASS" and gate["execution_lock_sha256"] == file_hash(lock_path), "smoke gate is not bound to this execution lock")
    active = assigned_rows(rows, args.shard_index, args.num_shards, selected)
    append(args.output_dir / "invocations.jsonl", {"time": now(), "preflight_only": args.preflight_only,
           "selected_request_ids": [r["request_id"] for r in active], "filter_applied_after_full_cohort_sharding": True})
    classes = load_classes()
    client = Client(args.base_url, args.engine, args.output_dir, manifest["run_id"], args.timeout)
    if not args.preflight_only and active:
        with urllib.request.urlopen(args.base_url.rstrip("/") + "/models", timeout=30) as response:
            models = json.loads(response.read())
        require(args.engine in {m["id"] for m in models["data"]}, "wrong endpoint model")
    ledger = args.output_dir / "results.jsonl"
    existing = [json.loads(x) for x in ledger.read_text().splitlines() if x.strip()] if ledger.exists() else []
    seen = {(r["request_id"], r["order"], r["arm"]): r for r in existing}
    require(len(seen) == len(existing), "duplicate result ledger rows")
    completed = 0
    for row in active:
        rid = row["request_id"]
        token = digest(rid)[:24]
        reverse = {alias: item for item, alias in row["candidate_aliases"].items()}
        for order in ORDERS:
            tools = {}
            for name in ("target", "cross"):
                tool_path = args.output_dir / "tool_payloads" / (token + "." + order + "." + name + ".json")
                tool = build_tool(row, name, order, classes)
                if tool_path.exists():
                    require(read(tool_path) == tool, "cached tool payload mismatch")
                else:
                    save_new(tool_path, tool)
                tools[name] = tool
            for arm, (tool_name, memory_name) in ARMS.items():
                tool = tools[tool_name]
                messages = reader_messages(row["request"], row["memories"][memory_name], tool["output"])
                payload = api_payload(args.engine, messages, CAP)
                stem = token + "." + order + "." + arm + ".json"
                if args.preflight_only:
                    prompt_path = args.output_dir / "preflight_prompts" / stem
                    if prompt_path.exists():
                        require(read(prompt_path) == payload, "cached prompt mismatch")
                    else:
                        save_new(prompt_path, payload)
                    continue
                result_path = args.output_dir / "results" / stem
                if result_path.exists():
                    value = read(result_path)
                    require(value["prompt_sha256"] == digest(messages), "cached result prompt mismatch")
                else:
                    call = client.call([rid, order, arm], messages, CAP, "query", rid)
                    parsed = strict_ranking(call["content"], set(reverse))
                    if call["finish_reason"] == "length":
                        parsed["errors"].append("truncated_reader_output")
                        parsed["valid"] = False
                    value = {"schema": "cross_domain_transfer_result_v1", "request_id": rid, "user_id": row["user_id"],
                             "domain": row["domain"], "source_domain": row["source_domain"], "stratum": row["stratum"],
                             "arm": arm, "order": order, "valid": parsed["valid"], "errors": parsed["errors"],
                             "ranking": [reverse[x] for x in parsed["ranking"]] if parsed["valid"] else [],
                             "raw_response": call["content"], "parse": parsed, "finish_reason": call["finish_reason"],
                             "tool_state": tool_name, "tool_payload_sha256": tool["payload_sha256"],
                             "memory_sha256": digest(row["memories"][memory_name]), "prompt_sha256": digest(messages),
                             "candidate_pool_sha256": row["candidate_pool_sha256"], "run_id": manifest["run_id"],
                             "client_call_id": call["client_call_id"], "call_id": call["client_call_id"], "usage": call["usage"],
                             "input_tokens": call["usage"]["prompt_tokens"], "output_tokens": call["usage"]["completion_tokens"],
                             "elapsed_seconds": call["elapsed_seconds"], "completed_utc": now(), "format_retry_count": 0}
                    save_new(result_path, value)
                key = (rid, order, arm)
                if key in seen:
                    require(seen[key] == value, "result file and ledger disagree")
                else:
                    append(ledger, value)
                    seen[key] = value
                completed += 1
                print(canonical({"event": "reader_row_completed", "request_id": rid, "arm": arm, "order": order,
                                 "valid": value["valid"], "call_id": value["client_call_id"]}), flush=True)
    status = {"status": "preflight_complete_no_llm" if args.preflight_only else "selected_requests_complete",
              "selected_users": len(active), "completed_reader_rows": completed, "expected_reader_rows": len(active) * 8,
              "finished_utc": now(), "run_id": manifest["run_id"]}
    append(args.output_dir / "statuses.jsonl", status)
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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_locked(args)
        except Exception as exc:
            append(args.output_dir / "statuses.jsonl", {"status": "shard_stopped", "error_type": type(exc).__name__,
                   "error": str(exc), "finished_utc": now(), "traceback": traceback.format_exc()})
            print(canonical({"status": "shard_stopped", "error_type": type(exc).__name__, "error": str(exc)}), flush=True)
            raise SystemExit(2)
