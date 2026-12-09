"""Offline integrity and exact-token audit of frozen cross-domain reader inputs.

This program never creates a model client or sends a model request.  Tokenization
uses local files only.  Reports are exclusive-create so failures remain visible.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
FIELDS = {"title": 160, "categories": 100, "brand": 60}
ARMS = {"A": ("target", "target"), "B": ("target", "combined"),
        "C": ("cross", "target"), "D": ("cross", "combined")}
ORDERS = ("cf", "shuffled")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def formatted_fields(metadata):
    result = {}
    for field, cap in FIELDS.items():
        value = metadata.get(field, "")
        if not isinstance(value, str):
            value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        result[field] = " ".join(value.split())[:cap]
    return result


def audit_memory(row, name, metadata):
    """Rebuild memory independently from full history and original item metadata."""
    source = name == "source"
    domain = row["source_domain"] if source else row["domain"]
    history_key = "source_history" if source else "history"
    facts_key = "source_history_facts" if source else "history_facts"
    history, facts = row[history_key], row[facts_key]
    require(len(facts) == min(6, len(history)), facts_key + ": wrong fact count")
    require(row[facts_key + "_sha256"] == digest(facts), facts_key + ": hash mismatch")
    require(all(event["timestamp"] < row["prediction_timestamp"] for event in history),
            history_key + ": history is not strictly before prediction")
    require(all(event["domain"] == domain for event in history),
            history_key + ": wrong domain")
    timestamps = [event["timestamp"] for event in history]
    require(timestamps == sorted(timestamps), history_key + ": not chronological")
    rebuilt = []
    for event, fact in zip(history[-6:], facts):
        for field in ("item_id", "timestamp", "rating", "domain"):
            require(fact[field] == event[field], facts_key + ": event mismatch " + field)
        require(fact["event_sha256"] == digest(event), facts_key + ": event hash mismatch")
        require(fact["fact_id"] == "fact-" + digest([domain, event])[:20],
                facts_key + ": fact identity mismatch")
        date = datetime.fromtimestamp(event["timestamp"], timezone.utc).isoformat().replace("+00:00", "Z")
        require(fact["date_utc"] == date, facts_key + ": UTC timestamp mismatch")
        raw = metadata[domain][str(event["item_id"])]
        original = {key: raw.get(key, "") for key in FIELDS}
        original["domain"] = domain
        require(fact["metadata_sha256"] == digest(original), facts_key + ": raw metadata hash mismatch")
        fields = formatted_fields(raw)
        require(fact["metadata"] == fields, facts_key + ": metadata formatting/truncation mismatch")
        for key in FIELDS:
            require(fact[key] == fields[key], facts_key + ": repeated metadata mismatch " + key)
        rebuilt.append(date + " | rating: " + str(event["rating"]) + "/5 | " +
                       " | ".join(key + ": " + fields[key] for key in FIELDS))
    ratings = Counter(str(event["rating"]) for event in history)
    prefix = "Source" if source else "Target"
    text = (prefix + " domain: " + domain.replace("_", " ") + ". Observed reviews: " + str(len(history)) + ". " +
            "Rating counts: " + ", ".join(key + "/5=" + str(ratings[key]) for key in sorted(ratings)) + ".\n" +
            "Most recent " + str(len(facts)) + " observed reviews (oldest to newest):\n" + "\n".join(rebuilt))
    require(row["memories"][name] == text, name + ": reconstructed memory text mismatch")
    return {"history_events": len(history), "facts": len(facts),
            "history_sha256": digest(history), "facts_sha256": digest(facts),
            "memory_sha256": hashlib.sha256(text.encode()).hexdigest()}


def json_objects(text):
    """Decode embedded objects even when Toolbox wraps a Map result in logs."""
    decoder = json.JSONDecoder()
    for offset, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text, offset)
        except ValueError:
            continue
        if isinstance(value, dict):
            yield value


def audit_row(row, metadata):
    candidates = row["candidates"]
    require(row.get("phase") == "confirm", "reader fixture must contain confirmation users only")
    require(not any(key in row for key in ("target", "target_id", "target_item_id", "target_rating")),
            "labels must not enter reader fixture")
    require(row["fixture_sha256"] == digest({key: value for key, value in row.items() if key != "fixture_sha256"}),
            "complete fixture row hash mismatch")
    for key in ("history", "source_history"):
        require(row[key + "_sha256"] == digest(row[key]), key + ": full-prefix hash mismatch")
        require(row[key + "_count"] == len(row[key]), key + ": full-prefix count mismatch")
    require(row["memory_sha256"] == {key: digest(value) for key, value in row["memories"].items()},
            "memory hash bindings mismatch")
    require(len(candidates) == 50 and len(set(candidates)) == 50, "candidate pool must contain 50 unique IDs")
    require(row["candidate_pool_sha256"] == digest(candidates), "candidate pool hash mismatch")
    aliases = row["candidate_aliases"]
    require(set(aliases) == set(candidates) and set(aliases.values()) == {"C%02d" % (index + 1) for index in range(50)},
            "candidate alias coverage mismatch")
    require(set(row["candidate_metadata"]) == set(candidates), "candidate metadata coverage mismatch")
    for item in candidates:
        require(row["candidate_metadata"][item] == formatted_fields(metadata[row["domain"]][str(item)]),
                "candidate metadata differs from original source: " + str(item))
    require(row["source_domain"] != row["domain"], "source and target domains must differ")
    for order in ORDERS:
        displayed = row["candidate_orders"][order]
        require(len(displayed) == 50 and set(displayed) == set(candidates), order + ": display is not a full permutation")
    require(row["candidate_orders"]["cf"] == row["tool_states"]["target"]["ranking"],
            "CF presentation must equal frozen target-only ranking")
    for name in ("target", "cross"):
        state = row["tool_states"][name]
        require(len(state["ranking"]) == 50 and set(state["ranking"]) == set(candidates), name + ": ranking is not a full permutation")
        require(set(state["raw_scores"]) == set(candidates), name + ": raw score coverage mismatch")
        require(all(type(value) in (int, float) and math.isfinite(value) for value in state["raw_scores"].values()),
                name + ": nonfinite/nonnumeric score")
        require(all(state["raw_scores"][left] >= state["raw_scores"][right]
                    for left, right in zip(state["ranking"], state["ranking"][1:])), name + ": nonmonotonic scores")
    if row["alpha"] == 0:
        require(row["tool_states"]["target"]["ranking"] == row["tool_states"]["cross"]["ranking"]
                and row["tool_states"]["target"]["raw_scores"] == row["tool_states"]["cross"]["raw_scores"],
                "zero-alpha cross state differs from target state")
    memory_reports = {name: audit_memory(row, name, metadata) for name in ("target", "source")}
    require(row["memories"]["combined"] == row["memories"]["target"] + "\n\n" + row["memories"]["source"],
            "combined memory must preserve target memory exactly as its prefix")
    return memory_reports


def audit_tool(row, order, state_name, payload):
    state = row["tool_states"][state_name]
    require(payload["tool_state"] == state_name, "wrong tool state")
    require(payload["candidate_order"] == order, "wrong candidate order")
    require(payload["tool_state_sha256"] == digest(state), "tool state hash mismatch")
    require(payload["exposed_count"] == 50, "wrong exposed count")
    ranks = {item: index + 1 for index, item in enumerate(state["ranking"])}
    records = []
    for item in row["candidate_orders"][order]:
        record = {"id": row["candidate_aliases"][item], "cf_rank": ranks[item],
                  "cf_score": float(state["raw_scores"][item])}
        record.update({key: row["candidate_metadata"][item][key] for key in FIELDS})
        records.append(record)
    require(payload["records"] == records, "tool records differ from frozen candidate metadata/scores/order")
    require(payload["payload_sha256"] == digest(records), "tool payload hash mismatch")
    require(isinstance(payload["output"], str), "tool output must be a string")
    occurrences = Counter(canonical(obj) for obj in json_objects(payload["output"]))
    require(all(occurrences[canonical(record)] == 1 for record in records),
            "each exact Map record must occur once in rendered tool output")
    expected_plan = [{"tool_name": "Fixed Behavior Ranking Tool", "input": {}},
                     {"tool_name": "Fixed Presentation Ordering Tool", "input": {"order": order}},
                     {"tool_name": "Candidate Map Tool", "input": 50}]
    require(payload["fixed_plan"] == expected_plan, "fixed tool plan mismatch")
    trace = payload["trace"]
    require(len(trace) == 3, "expected exactly three native tool executions")
    require([re.sub(r"^\d+\.\s*", "", step["tool"]) for step in trace]
            == [step["tool_name"] for step in expected_plan], "native tool order mismatch")
    item_ids = {item: index + 1 for index, item in enumerate(row["candidates"])}
    ranking_ids = [item_ids[item] for item in state["ranking"]]
    display_ids = [item_ids[item] for item in row["candidate_orders"][order]]
    require(trace[0]["ids_before"] == list(range(1, 51)) and trace[0]["ids_after"] == ranking_ids,
            "native CF buffer transition differs from frozen state")
    require(trace[1]["ids_before"] == ranking_ids and trace[1]["ids_after"] == display_ids,
            "native presentation buffer transition differs from common order")
    require(trace[2]["ids_before"] == display_ids, "native Map input differs from common order")
    require(isinstance(trace[2]["output"], str) and trace[2]["output"] in payload["output"],
            "final tool output does not contain the exact native Map output")
    return digest(records)


def single_file(reader_root, directory, filename):
    matches = list(reader_root.glob("shard*/" + directory + "/" + filename))
    require(len(matches) == 1, "expected one artifact, found " + str(len(matches)) + ": " + directory + "/" + filename)
    require(matches[0].parent.parent.name in {"shard0", "shard1", "shard2"}, "unexpected shard")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture-dir", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True, help="Root containing reader/shard* or shard* directly")
    parser.add_argument("--data-root", type=Path, default=ROOT.parent / "llm4rec-bias-Integrated/data/processed/amazon23")
    parser.add_argument("--model-path", type=Path, default=ROOT / "data/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--server-manifest", type=Path, default=ROOT / "runs/interecagent_reproduction/local_server/manifest.json")
    parser.add_argument("--expected-users", type=int, default=398)
    parser.add_argument("--request-ids-file", type=Path)
    parser.add_argument("--integrity-only", action="store_true", help="Audit raw inputs and saved prompts without loading a tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows_output = args.output.with_name(args.output.stem + ".payloads.jsonl")
    require(not args.output.exists() and not rows_output.exists(), "output or payload sidecar already exists")
    reader_root = args.run_root / "reader" if (args.run_root / "reader").is_dir() else args.run_root
    fixture_path = args.fixture_dir / "requests.jsonl"
    rows = [json.loads(line) for line in fixture_path.read_text().splitlines() if line.strip()]
    require(len(rows) == args.expected_users, "full fixture row count differs from --expected-users")
    require(len({row["request_id"] for row in rows}) == len(rows), "duplicate request IDs")
    require(len({row["user_id"] for row in rows}) == len(rows), "fixture users are not independent/unique")
    source_hashes = {str(fixture_path): file_hash(fixture_path), str(args.server_manifest): file_hash(args.server_manifest)}
    shard_run_ids = []
    for index in range(3):
        path = reader_root / ("shard" + str(index)) / "manifest.json"
        manifest = read_json(path)
        config = manifest["configuration"]
        require(config["shard_index"] == index and config["num_shards"] == 3, "shard manifest assignment mismatch")
        require(config["reader_max_tokens"] == 384 and config["temperature"] == 0 and config["seed"] == 0,
                "shard decoding configuration mismatch")
        for name, expected in config["fixture_inputs"].items():
            require(file_hash(args.fixture_dir / name) == expected, "shard fixture binding mismatch: " + name)
        for name, expected in config["source_hashes"].items():
            require(file_hash(ROOT / name) == expected, "shard source binding mismatch: " + name)
        source_hashes[str(path)] = file_hash(path)
        shard_run_ids.append(manifest["run_id"])
    require(len(set(shard_run_ids)) == 3, "shard run IDs must be distinct")
    done_path = args.fixture_dir / "DONE.json"
    if done_path.exists():
        done = read_json(done_path)
        for name, expected in done["output_sha256"].items():
            path = args.fixture_dir / name
            require(path.is_file() and file_hash(path) == expected, "fixture DONE binding mismatch: " + name)
        source_hashes[str(done_path)] = file_hash(done_path)
    else:
        raise ValueError("fixture DONE.json is required")
    if args.request_ids_file:
        selected = read_json(args.request_ids_file)
        if isinstance(selected, dict):
            selected = selected.get("request_ids", selected.get("smoke_request_ids"))
        require(isinstance(selected, list) and len(selected) == len(set(selected)), "invalid request ID selection")
        require(set(selected).issubset({row["request_id"] for row in rows}), "selection contains unknown request IDs")
        rows = [row for row in rows if row["request_id"] in set(selected)]
        source_hashes[str(args.request_ids_file)] = file_hash(args.request_ids_file)
    require(bool(rows), "empty selection")
    metadata = {}
    for domain in sorted({row[key] for row in rows for key in ("domain", "source_domain")}):
        for name in ("item_meta.json", "interactions.jsonl"):
            path = args.data_root / domain / name
            require(path.is_file(), "required raw provenance input missing: " + str(path))
            source_hashes[str(path)] = file_hash(path)
            if name == "item_meta.json":
                metadata[domain] = read_json(path)
    from reader_memory_core import reader_messages
    server = read_json(args.server_manifest)
    tokenizer = None
    tokenizer_info = None
    if not args.integrity_only:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        import transformers
        tokenizer = transformers.AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True, trust_remote_code=False)
        template_hash = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
        require(template_hash == server["chat_template_sha256"], "tokenizer chat template differs from live server manifest")
        require(transformers.__version__ == server["runtime"]["transformers"], "tokenizer transformers version differs from server runtime")
        tokenizer_info = {"model_path": str(args.model_path), "transformers": transformers.__version__,
                          "chat_template_sha256": template_hash, "class": type(tokenizer).__name__}
    errors, audits, memory_audits = [], [], []
    expected_names, seen_shards = set(), {}
    tool_count = 0
    for row in rows:
        request_id = row["request_id"]
        token = digest(request_id)[:24]
        try:
            memory_audits.append({"request_id": request_id, "memories": audit_row(row, metadata)})
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            errors.append({"request_id": request_id, "stage": "fixture_memory", "error": str(exc)})
        for order in ORDERS:
            tools = {}
            for state in ("target", "cross"):
                try:
                    path = single_file(reader_root, "tool_payloads", token + "." + order + "." + state + ".json")
                    payload = read_json(path)
                    records_hash = audit_tool(row, order, state, payload)
                    tools[state] = (payload, path, records_hash)
                    tool_count += 1
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    errors.append({"request_id": request_id, "order": order, "tool_state": state, "error": str(exc)})
            for arm, (state, memory) in ARMS.items():
                filename = token + "." + order + "." + arm + ".json"
                expected_names.add(filename)
                audit = {"request_id": request_id, "user_id": row["user_id"], "order": order, "arm": arm,
                         "tool_state": state, "memory": memory, "passed": False}
                try:
                    path = single_file(reader_root, "preflight_prompts", filename)
                    payload = read_json(path)
                    audit.update(path=str(path), file_sha256=file_hash(path), payload_sha256=digest(payload))
                    require(state in tools, "corresponding tool payload failed audit")
                    tool, tool_path, records_hash = tools[state]
                    require(path.parent.parent == tool_path.parent.parent, "prompt and tool snapshot assigned to different shards")
                    shard = path.parent.parent.name
                    require(seen_shards.setdefault(request_id, shard) == shard, "one request spans multiple shards")
                    expected = {"model": server["model"], "messages": reader_messages(row["request"], row["memories"][memory], tool["output"]),
                                "temperature": 0, "seed": 0, "stop": [], "max_tokens": 384}
                    require(payload == expected, "API payload differs from frozen reader messages/settings")
                    audit.update(tool_payload_path=str(tool_path), tool_file_sha256=file_hash(tool_path),
                                 tool_records_sha256=records_hash, messages_sha256=digest(payload["messages"]),
                                 memory_sha256=hashlib.sha256(row["memories"][memory].encode()).hexdigest())
                    if tokenizer is not None:
                        ids = tokenizer.apply_chat_template(payload["messages"], tokenize=True,
                                                            add_generation_prompt=True, return_dict=False)
                        require(isinstance(ids, list) and all(type(value) is int for value in ids), "tokenizer did not return integer IDs")
                        count = len(ids)
                        audit.update(prompt_tokens=count, reserved_completion_tokens=384, total_capacity_tokens=count + 384,
                                     context_limit_tokens=32768, token_ids_sha256=digest(ids))
                        require(count + 384 <= 32768, "prompt plus output reservation exceeds context limit")
                    audit["passed"] = True
                except (OSError, KeyError, TypeError, ValueError) as exc:
                    audit["error"] = str(exc)
                    errors.append({"request_id": request_id, "order": order, "arm": arm, "error": str(exc)})
                audits.append(audit)
    all_paths = list(reader_root.glob("shard*/preflight_prompts/*.json"))
    selected_tokens = {digest(row["request_id"])[:24] for row in rows}
    relevant = [path for path in all_paths if not args.request_ids_file or path.name.split(".")[0] in selected_tokens]
    if len(relevant) != len(rows) * 8 or {path.name for path in relevant} != expected_names:
        errors.append({"stage": "coverage", "error": "saved preflight prompt coverage differs from selected users x 8",
                       "expected": len(rows) * 8, "observed": len(relevant)})
    counts = [row["prompt_tokens"] for row in audits if "prompt_tokens" in row]
    report = {"schema": "cross_domain_transfer_preflight_audit_v1", "passed": not errors,
              "audit_mode": "integrity_only" if args.integrity_only else "integrity_and_exact_tokens",
              "token_capacity_passed": None if args.integrity_only else not errors and len(counts) == len(rows) * 8,
              "llm_calls_issued_by_audit": 0, "users": len(rows), "expected_prompts": len(rows) * 8,
              "audited_prompts": len(audits), "passed_prompts": sum(row["passed"] for row in audits),
              "audited_tool_payloads": tool_count, "expected_tool_payloads": len(rows) * 4,
              "zero_alpha_users": sum(row["alpha"] == 0 for row in rows),
              "identical_tool_rankings_users": sum(row["tool_states"]["target"]["ranking"] == row["tool_states"]["cross"]["ranking"] for row in rows),
              "prompt_token_min": min(counts) if counts else None, "prompt_token_max": max(counts) if counts else None,
              "max_prompt_plus_reserved_output": max(counts) + 384 if counts else None,
              "context_limit_tokens": 32768, "tokenizer": tokenizer_info,
              "source_file_sha256": source_hashes, "audit_script_sha256": file_hash(__file__),
              "memory_audits": memory_audits, "errors": errors, "payload_sidecar": str(rows_output),
              "provenance_scope": "Raw item metadata independently rebuilt. Fixture history fields, chronology, and event hashes checked; raw interaction files hash-bound as provenance, not independently re-selected here.",
              "execution_scope": "Saved preflight inputs only. This does not prove future generation payloads, parsing, or physical completions; reconcile those after execution."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with rows_output.open("x") as stream:
        for row in audits:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    report["payload_sidecar_sha256"] = file_hash(rows_output)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: value for key, value in report.items() if key not in ("memory_audits", "source_file_sha256", "errors")}, ensure_ascii=False))
    if errors:
        print(json.dumps({"errors": errors[:10], "total_errors": len(errors)}, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 2)


if __name__ == "__main__":
    main()
