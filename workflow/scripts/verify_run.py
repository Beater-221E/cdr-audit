#!/usr/bin/env python3
"""Independently audit saved pilot outputs; tokenizer only, no model generation."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def preparation_digest(value):
    # Preparation manifest uses compact ASCII JSON; run hashes use spaced UTF-8.
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_saved_ranking(text, allowed):
    # Independent implementation of the documented complete-list protocol.
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        values = json.loads(text)
    except (ValueError, TypeError):
        if not re.fullmatch(r"\[\s*C\d+(?:\s*,\s*C\d+)*\s*\]", text):
            return []
        values = [value.strip() for value in text[1:-1].split(",")]
    if isinstance(values, dict):
        values = values.get("ranking", values.get("ids", []))
    if not isinstance(values, list):
        return []
    result = []
    for value in values:
        if isinstance(value, str) and value in allowed and value not in result:
            result.append(value)
    return result[:10]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/pilot_3b"))
    parser.add_argument("--prepared", type=Path, default=Path("runs/prepared"))
    parser.add_argument("--model-path", type=Path, default=Path("data/models/Qwen2.5-3B-Instruct"))
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path.resolve()), local_files_only=True)
    config = read(args.run / "config.json")
    rows = read(args.run / "results.json")
    requests = read(args.prepared / "requests.json")
    manifest = read(args.prepared / "manifest.json")
    training = read(args.prepared / "train_events.json")
    calls_raw = [json.loads(line) for line in (args.run / "calls.jsonl").read_text().splitlines() if line.strip()]
    calls = {}
    checked, failed = Counter(), Counter()
    failures = []

    def check(category, condition, detail):
        checked[category] += 1
        if not condition:
            failed[category] += 1
            if len(failures) < 100:
                failures.append({"check": category, "detail": str(detail)})

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False))

    provenance = read(args.model_path / "personal_rec_download.json")
    check("model_commit", provenance["resolved_commit"] == config["llm"]["download_provenance"]["resolved_commit"], "local tokenizer matches run model commit")
    for call in calls_raw:
        cid = call["call_id"]
        check("unique_call_ids", cid not in calls or calls[cid] == call, cid)
        calls[cid] = call
        check("input_token_replay", count(call["prompt"]) == call["input_tokens"], cid)
        check("output_token_count", len(call["output_token_ids"]) == call["output_tokens"], cid)
        check("output_decode", tokenizer.decode(call["output_token_ids"], skip_special_tokens=True) == call["text"], cid)
        check("prompt_hash", hashlib.sha256(call["prompt"].encode()).hexdigest() == call["prompt_sha256"], cid)
        check("token_source", call["token_source"] == "tokenizer_actual", cid)
        check("output_cap", 0 <= call["output_tokens"] <= call["max_new_tokens"], cid)
        check("context_cap", call["input_tokens"] + call["max_new_tokens"] <= call["model_identity"]["context_limit"], cid)
        check("same_llm", call["model_identity"] == config["llm"], cid)

    qmap = {q["id"]: q for q in requests}
    check("request_ids_unique", len(qmap) == len(requests), "prepared requests")
    check("request_hash", digest(requests) == config["request_sha256"], "run config")
    check("request_hash", preparation_digest(requests) == manifest["requests_sha256"], "preparation manifest")
    check("training_hash", preparation_digest(training) == manifest["training_sha256"], "prepared train events")
    cutoff = manifest["global_cutoff_timestamp"]
    evaluation_users = {q["user_id"] for q in requests}
    train_items = {e["item_id"] for e in training}
    check("train_before_cutoff", all(e["timestamp"] < cutoff for e in training), "all training events")
    check("evaluation_users_excluded", all(e["user_id"] not in evaluation_users for e in training), "all training users")
    pairs = defaultdict(list)
    memories = {}
    for q in requests:
        qid = q["id"]
        pairs[q["pair_id"]].append(q)
        seen = {e["item_id"] for e in q["history"]}
        check("history_before_prediction", all(e["timestamp"] < q["target_timestamp"] for e in q["history"]), qid)
        check("history_user", all(e["user_id"] == q["user_id"] for e in q["history"]), qid)
        check("target_after_cutoff", q["target_timestamp"] >= cutoff, qid)
        check("candidate_uniqueness", len(q["candidates"]) == len(set(q["candidates"])), qid)
        check("candidate_single_target", q["candidates"].count(q["target_id"]) == 1, qid)
        check("candidate_history_exclusion", not (set(q["candidates"]) & seen), qid)
        check("candidate_training_catalog", set(q["candidates"]) <= train_items, qid)
        check("target_history_count", sum(e["domain"] == q["target_domain"] for e in q["history"]) == q["target_history_length"], qid)
        memory_file = args.run / ("memory_" + qid.replace(":", "_") + ".json")
        if memory_file.exists():
            memory = read(memory_file)
            memories[qid] = memory
            check("memory_history_hash", memory["history_sha256"] == digest(q["history"]), qid)
            check("memory_calls_present", all(cid in calls for cid in memory["build_update_calls"]), qid)
    for pair_id, pair in pairs.items():
        by_setting = {q["setting"]: q for q in pair}
        check("paired_settings", set(by_setting) == {"target_only", "cross_domain"}, pair_id)
        if set(by_setting) != {"target_only", "cross_domain"}:
            continue
        target, cross = by_setting["target_only"], by_setting["cross_domain"]
        check("paired_target_candidates", all(target[key] == cross[key] for key in ("target_id", "target_timestamp", "candidates", "user_id")), pair_id)
        check("paired_history", target["history"] == [e for e in cross["history"] if e["domain"] == target["target_domain"]], pair_id)

    row_keys = set()
    payload_rows = 0
    for row in rows:
        key = (row["request_id"], row["method"], row["budget"])
        check("unique_result_rows", key not in row_keys, key)
        row_keys.add(key)
        check("request_present", row["request_id"] in qmap, key)
        if row["request_id"] not in qmap:
            continue
        q = qmap[row["request_id"]]
        check("row_history_hash", row["history_sha256"] == digest(q["history"]), key)
        check("row_candidates_hash", row["candidates_sha256"] == digest(q["candidates"]), key)
        check("query_calls_present", all(cid in calls for cid in row["query_calls"]), key)
        query_calls = [calls[cid] for cid in row["query_calls"] if cid in calls]
        check("query_call_stage", all(c["stage"] == "query" for c in query_calls), key)
        for field in ("input_tokens", "output_tokens"):
            check("query_token_sum", row[field] == sum(c[field] for c in query_calls), (key, field))
        check("total_query_tokens", row["total_query_tokens"] == row["input_tokens"] + row["output_tokens"], key)
        check("query_budget_cap", not row["budget"] or row["total_query_tokens"] <= row["budget"], key)
        summary_method = row["method"] in {"llm_summary", "agent_summary_cf", "agent_summary_content"}
        memory_ids = memories.get(q["id"], {}).get("build_update_calls", []) if summary_method else []
        for stage in ("build", "update"):
            for field in ("input_tokens", "output_tokens"):
                expected = sum(calls[cid][field] for cid in memory_ids if cid in calls and calls[cid]["stage"] == stage)
                check("memory_token_sum", row[stage + "_" + field] == expected, (key, stage, field))
        ranking = row["ranking"]
        check("ranking_legal", len(ranking) <= 10 and len(ranking) == len(set(ranking)) and set(ranking) <= set(q["candidates"]), key)
        check("ranking_status", bool(row["valid_ranking"]) == (row["status"] == "ok") == (len(ranking) == 10), key)
        rank = ranking.index(q["target_id"]) + 1 if q["target_id"] in ranking else None
        recall = float(rank is not None and rank <= 10)
        ndcg = 1 / math.log2(rank + 1) if recall else 0.0
        check("recall_recomputed", math.isclose(row["recall_at_10"], recall, abs_tol=1e-12), key)
        check("ndcg_recomputed", math.isclose(row["ndcg_at_10"], ndcg, abs_tol=1e-12), key)
        aliases = {f"C{i+1:02d}": item for i, item in enumerate(q["candidates"])}
        allowed = set(aliases)
        if row["method"].startswith("agent_") and len(query_calls) == 2:
            prompt = query_calls[-1]["prompt"]
            marker = "rank_candidates result:\n"
            check("tool_payload_present", marker in prompt and "\nSTEP 2:" in prompt, key)
            if marker in prompt and "\nSTEP 2:" in prompt:
                payload = prompt.rsplit(marker, 1)[1].split("\nSTEP 2:", 1)[0]
                returned = re.findall(r"^(C\d+) \| score=", payload, re.MULTILINE)
                allowed = set(returned)
                check("tool_payload_count", len(returned) == config["tool_top_n"] and len(returned) == len(allowed), key)
                check("tool_payload_candidates", allowed <= set(aliases), key)
                check("tool_payload_token_count", count(payload) == row["tool_return_payload_tokens"], key)
                check("tool_top_n_membership", set(ranking) <= {aliases[a] for a in allowed if a in aliases}, key)
                check("tool_recall_ceiling", row["tool_recall_ceiling"] == int(q["target_id"] in {aliases[a] for a in allowed if a in aliases}), key)
                payload_rows += 1
        if query_calls and (not row["method"].startswith("agent_") or len(query_calls) == 2):
            reconstructed = [aliases[a] for a in parse_saved_ranking(query_calls[-1]["text"], allowed)]
            check("ranking_from_saved_output", ranking == reconstructed, key)
    expected_keys = {
        (q["id"], method, budget) for q in requests for method in config["methods"]
        for budget in ([0] if method in {"cf_direct", "content_direct"} else config["budgets"])
    }
    check("complete_result_matrix", row_keys == expected_keys, f"actual={len(row_keys)}, expected={len(expected_keys)}")
    for filename, fields in (("summary.json", ("method", "setting", "budget")),
                              ("by_domain.json", ("target_domain", "method", "setting", "budget")),
                              ("by_history.json", ("method", "setting", "budget", "history_bin"))):
        groups = defaultdict(list)
        for row in rows:
            groups[tuple(row[field] for field in fields)].append(row)
        for aggregate in read(args.run / filename):
            group = groups.get(tuple(aggregate[field] for field in fields), [])
            check("aggregate_group_size", aggregate["n"] == len(group), (filename, aggregate))
            if group:
                for field in ("ndcg_at_10", "recall_at_10", "input_tokens", "output_tokens", "total_query_tokens"):
                    check("aggregate_means", math.isclose(aggregate[field], sum(row[field] for row in group) / len(group), abs_tol=1e-10), (filename, fields, field))
    report = {
        "all_assertions_passed": not failed,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "run": str(args.run.resolve()), "prepared": str(args.prepared.resolve()),
        "model_path": str(args.model_path.resolve()), "resolved_model_commit": provenance["resolved_commit"],
        "no_model_generation": True,
        "call_count": len(calls), "call_log_rows": len(calls_raw),
        "calls_by_stage": dict(Counter(c["stage"] for c in calls.values())),
        "result_rows": len(rows), "requests": len(requests), "training_events": len(training),
        "tool_payload_rows_checked": payload_rows,
        "assertion_count": sum(checked.values()), "checks": dict(checked),
        "failure_count": sum(failed.values()), "failed_checks": dict(failed),
        "failures_first_100": failures,
        "results_file_sha256": hashlib.sha256((args.run / "results.json").read_bytes()).hexdigest(),
        "calls_file_sha256": hashlib.sha256((args.run / "calls.jsonl").read_bytes()).hexdigest(),
    }
    output = args.run / "verification.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("all_assertions_passed", "call_count", "result_rows", "assertion_count", "failure_count")}, indent=2))
    print(output)
    if failed:
        print(json.dumps(failures[:10], ensure_ascii=False, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
