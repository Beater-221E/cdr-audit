#!/usr/bin/env python3
"""Real InteRecAgent planning over a frozen SVD tool; fixed-candidate adaptation.

Not the paper's SASRec/full-menu reproduction. No canned plans, CF completion,
or labels in prompts. Both arms expose only tool-returned candidates to the LLM.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import traceback
import uuid

from native_smoke import Audit, PINNED_COMMIT, git_head, sha256_file, write_json

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True
MAP_TOOL_NAME = "Candidate Map Tool"


def parse_rank(text):
    """Accept a complete JSON recommendation array or an explicit list, not prose mentions."""
    text = text.strip()
    fenced = re.findall(r"\x60\x60\x60(?:json)?\s*\n(.*?)\x60\x60\x60", text, flags=re.S | re.I)
    sources = fenced if fenced else [text]
    json_lists = []
    for source in sources:
        try:
            value = json.loads(source)
        except (ValueError, TypeError):
            continue
        if isinstance(value, dict):
            recognized = [value[key] for key in ("recommendations", "ranking")
                          if isinstance(value.get(key), list)]
            if len(recognized) != 1:
                continue
            value = recognized[0]
        if isinstance(value, list):
            json_lists.append(value)
    if len(json_lists) > 1:
        return {"format": "ambiguous_json_lists", "aliases": [], "format_errors": ["multiple recommendation arrays"]}
    if json_lists:
        aliases, errors = [], []
        for value in json_lists[0]:
            if isinstance(value, dict):
                fields = [value[key] for key in ("alias", "item_id") if key in value]
                value = fields[0] if len(fields) == 1 else None
            if not isinstance(value, str):
                aliases.append(None)
                errors.append("non-string recommendation")
                continue
            match = re.fullmatch(r"(?:([A-Za-z]+\d+)|\[([A-Za-z]+\d+)\])", value.strip())
            aliases.append((match.group(1) or match.group(2)) if match else value.strip())
            if not match:
                errors.append("recommendation is not an exact alias")
        return {"format": "json", "aliases": aliases, "format_errors": errors}
    aliases, errors = [], []
    for line in text.splitlines():
        match = re.match(r"^\s*(?:\d{1,2}[.)]|[-*])\s+(.+)$", line)
        if not match:
            continue
        body = match.group(1)
        tokens = re.findall(r"\[([A-Za-z]+\d+)\]", body)
        if not tokens:
            first = re.match(r"^([A-Za-z]+\d+)(?=\s|$|[.,:])", body)
            tokens = [first.group(1)] if first else []
        if len(tokens) == 1:
            aliases.append(tokens[0])
        else:
            aliases.append(None)
            errors.append("explicit list row must contain exactly one alias")
    return {"format": "explicit_list" if aliases else "unrecognized",
            "aliases": aliases, "format_errors": errors or ([] if aliases else ["no explicit recommendation list"])}


def validate_rank(parsed, allowed, exposed):
    aliases = parsed["aliases"]
    unknown = [alias for alias in aliases if alias not in allowed]
    duplicates = sorted({alias for alias in aliases if alias in allowed and aliases.count(alias) > 1})
    unexposed = sorted({alias for alias in aliases if alias in allowed and alias not in exposed})
    valid_unique = set(alias for alias in aliases[:10] if alias in allowed)
    return {**parsed, "unknown_aliases": unknown, "duplicate_aliases": duplicates,
            "unexposed_aliases": unexposed, "returned_entry_count": len(aliases),
            "missing_entry_count": max(0, 10 - len(aliases)),
            "unique_legal_count_at_10": len(valid_unique),
            "list_coverage_at_10": len(valid_unique) / 10,
            "is_valid_list": len(aliases) == 10 and not (
                parsed["format_errors"] or unknown or duplicates or unexposed)}


def validate_inputs(rows, states):
    seen = set()
    for row in rows:
        rid = row["request_id"]
        if rid in seen:
            raise ValueError("Duplicate request ID: " + rid)
        seen.add(rid)
        state = states[rid]
        candidates = row["candidates"]
        assert len(candidates) == len(set(candidates)) == 50
        assert candidates == state["candidates"]
        for key in ("request_id", "user_id", "domain", "history_sha256", "candidate_pool_sha256"):
            assert row[key] == state[key], (rid, key)
        assert state["history_scope"] == "full_target_domain_history"
        assert set(state["full"]["raw_scores"]) == set(candidates)
        ranking = state["full"]["ranking"]
        assert len(ranking) == 50 and set(ranking) == set(candidates)
        scores = state["full"]["raw_scores"]
        assert all(math.isfinite(float(scores[item])) for item in candidates)
        assert all(float(scores[a]) >= float(scores[b]) - 1e-12 for a, b in zip(ranking, ranking[1:]))
        aliases = row["candidate_aliases"]
        assert set(aliases) == set(candidates) and len(set(aliases.values())) == 50
        assert all(re.fullmatch(r"C\d{2,3}", alias) for alias in aliases.values())
        assert all(row["candidate_metadata"][item].get("title") for item in candidates)
        assert isinstance(row["request"], str) and row["request"].strip()
        if row.get("prediction_timestamp") is not None:
            assert all(float(event["timestamp"]) < float(row["prediction_timestamp"]) for event in row["history"])


def audit_map_sequence(map_calls, cf_ranking, aliases):
    """Inspect native mapping behavior without changing execution or outputs.

    MapTool clears the buffer after each call. A later call can therefore see
    the original pool order rather than the ranked order. The CF recall ceiling
    only applies if every exposure is an actual prefix of that CF ranking.
    """
    violations = []
    exposed = set()
    for index, call in enumerate(map_calls):
        items = list(call["item_ids"])
        actual_aliases = list(call["aliases"])
        exposed.update(actual_aliases)
        expected_items = cf_ranking[:len(items)]
        expected_aliases = [aliases[item] for item in expected_items]
        if len(items) > 10 or items != expected_items or actual_aliases != expected_aliases:
            violations.append({"map_call_index": index, "actual_item_ids": items,
                               "expected_cf_prefix": expected_items, "item_count": len(items),
                               "actual_aliases": actual_aliases, "expected_aliases": expected_aliases})
    top10_aliases = {aliases[item] for item in cf_ranking[:10]}
    return {"map_sequence_violation": bool(violations), "map_sequence_violations": violations,
            "exposure_outside_cf_top10": sorted(exposed - top10_aliases)}


def memory_text(row, arm):
    if arm == "no_text":
        return "", []
    events = sorted(enumerate(row["history"]), key=lambda pair: (float(pair[1]["timestamp"]), pair[0]))[-10:]
    lines, selected = [], []
    for _, event in events:
        item = event["item_id"]
        title = row["history_metadata"].get(item, {}).get("title")
        lines.append("- " + (str(title) if title else "[historical item title unavailable]"))
        selected.append(item)
    return ("Observed target-domain interaction history, chronological, most recent last:\n" +
            "\n".join(lines)), selected


class FixedCorpus:
    """Candidate metadata adapter; local numeric IDs map bijectively to real ASINs."""
    def __init__(self, row):
        self.row = row
        self.ids = {item: index + 1 for index, item in enumerate(row["candidates"])}
        self.items = {value: key for key, value in self.ids.items()}
        self.map_calls = []

    def __len__(self):
        return 51  # Explicit padding slot makes the actual upstream buffer reset exact.

    def info(self, query=None):
        return "A fixed 50-item target-domain candidate pool is stored privately in the tool. Only mapped recommendations are visible."

    def convert_id_2_info(self, ids, col_names):
        assert col_names == ["title"]
        items = [self.items[int(index)] for index in ids]
        self.map_calls.append({"local_ids": [int(index) for index in ids], "item_ids": items,
                               "aliases": [self.row["candidate_aliases"][item] for item in items]})
        return {"title": ["[" + self.row["candidate_aliases"][item] + "] " +
                          str(self.row["candidate_metadata"][item]["title"]) for item in items]}


class FrozenSVDTool:
    name = "1. Fixed Behavior Ranking Tool"
    desc = ("Rank all 50 fixed candidates using the user's already-loaded, pre-request behavior state "
            "and a frozen collaborative model. Input: an empty JSON object. Current text or prefer "
            "arguments cannot change the state, scores or candidate pool. The ordered IDs stay in the "
            "buffer; use the mapping tool to obtain readable recommendations.")
    mode = "accuracy"

    def __init__(self, corpus, buffer, state):
        self.corpus, self.buffer, self.state = corpus, buffer, state
        self.calls = []

    def run(self, inputs):
        source_order = {item: index for index, item in enumerate(self.state["full"]["ranking"])}
        scores = self.state["full"]["raw_scores"]
        ranking = sorted(self.state["candidates"], key=lambda item: (-float(scores[item]), source_order[item]))
        assert ranking == self.state["full"]["ranking"]
        self.buffer.push(self.name, [self.corpus.ids[item] for item in ranking])
        self.calls.append({"input": inputs, "arguments_ignored": True, "ranking": ranking,
                           "raw_scores": [float(scores[item]) for item in ranking]})
        output = "50 candidates ranked with the fixed pre-request behavioral state. Use the Map Tool to read recommendations."
        self.buffer.track(self.name, inputs, output)
        return output


def fixed_prompt(self, tools):
    descriptions = "\n".join(name + ": " + tool.desc for name, tool in self.toolbox.tools.items())
    descriptions = descriptions.replace("{", "{{").replace("}", "}}")
    # Preserve the upstream parser, executor, reader and temperatures. Only replace
    # the original six-tool menu prompt, whose format requires unavailable tools.
    return (
        "You are a recommendation agent. Plan how to use the available tools to satisfy the user.\n"
        "Available tools:\n" + descriptions + "\n"
        "Return the plan using exactly this protocol:\nAction: ToolExecutor\n"
        "Action Input: <a JSON array of objects, each with tool_name and input>\n"
        "Use only available tool names. Decide the plan yourself; execute tools before recommending.\n"
        "The ranking state and candidate pool are fixed. Request 10 mapped items for this task.\n"
        "Pool information: {table_info}\nPrior history: {history}\n"
        "User request: {input}\n{reflection}\n"
    )


def score_after_generation(results, rows, states, labels):
    by_id = {row["request_id"]: row for row in rows}

    def metric(sequence, target):
        positions = [index + 1 for index, item in enumerate(sequence[:10]) if item == target]
        rank = positions[0] if positions else None
        return {"recall_at_10": float(rank is not None),
                "ndcg_at_10": 1 / math.log2(rank + 1) if rank else 0.0, "target_rank": rank}

    cf = {}
    for rid, row in by_id.items():
        target = labels[rid]["target_id"]
        assert target in row["candidates"]
        cf[rid] = metric(states[rid]["full"]["ranking"], target)
    for result in results:
        rid = result["request_id"]
        reverse = {alias: item for item, alias in by_id[rid]["candidate_aliases"].items()}
        # Unknown/duplicate entries keep their original positions; never compact or fill.
        sequence = [reverse.get(alias) for alias in result["rank"]["aliases"]]
        result["quality"] = metric(sequence, labels[rid]["target_id"])
        result["cf_direct_quality"] = cf[rid]
    summaries = {}
    for arm in sorted({result["arm"] for result in results}):
        values = [result for result in results if result["arm"] == arm]
        n = len(values)
        summaries[arm] = {
            "n": n, "ndcg_at_10": sum(v["quality"]["ndcg_at_10"] for v in values) / n,
            "recall_at_10": sum(v["quality"]["recall_at_10"] for v in values) / n,
            "cf_ndcg_at_10": sum(v["cf_direct_quality"]["ndcg_at_10"] for v in values) / n,
            "cf_recall_at_10": sum(v["cf_direct_quality"]["recall_at_10"] for v in values) / n,
            "invalid_output_rate": sum(not v["valid_protocol_and_list"] for v in values) / n,
            "mean_list_coverage_at_10": sum(v["rank"]["list_coverage_at_10"] for v in values) / n,
            "invalid_as_zero_ndcg_at_10": sum(v["quality"]["ndcg_at_10"] for v in values
                                             if v["valid_protocol_and_list"]) / n,
            "invalid_as_zero_recall_at_10": sum(v["quality"]["recall_at_10"] for v in values
                                               if v["valid_protocol_and_list"]) / n,
            "mean_successful_response_prompt_tokens": sum(v["usage"]["successful_response_usage_sum"]["prompt_tokens"] for v in values) / n,
            "mean_successful_response_completion_tokens": sum(v["usage"]["successful_response_usage_sum"]["completion_tokens"] for v in values) / n,
        }
    return summaries


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    fixture = ROOT / "runs/interecagent_reproduction/real_pilot_v1"
    p.add_argument("--requests", type=Path, default=fixture / "requests.json")
    p.add_argument("--tool-states", type=Path, default=fixture / "tool_states.json")
    p.add_argument("--labels", type=Path, default=fixture / "labels.json")
    p.add_argument("--vendor-dir", type=Path, default=ROOT / "third_party/RecAI/InteRecAgent")
    p.add_argument("--base-url", default="http://127.0.0.1:18090/v1")
    p.add_argument("--engine", default="Qwen2.5-7B-Instruct")
    p.add_argument("--api-key-env", default="INTERECAGENT_API_KEY")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=["no_text", "recent_history_titles"],
                   default=["no_text", "recent_history_titles"])
    p.add_argument("--limit", type=int, default=16)
    p.add_argument("--timeout", type=int, default=180)
    p.add_argument("--seed", type=int, default=None,
                   help="Optional per-API-call unsigned 32-bit seed; omitted preserves prior payloads")
    p.add_argument("--preflight-only", action="store_true")
    return p


def execute(args, audit):
    if args.seed is not None and not 0 <= args.seed < 2**32:
        raise ValueError("seed must be an unsigned 32 bit integer")
    rows = json.loads(args.requests.read_text())
    states = json.loads(args.tool_states.read_text())
    if args.limit <= 0 or not args.arms or len(args.arms) != len(set(args.arms)):
        raise ValueError("Positive limit and nonduplicate arms required")
    rows = rows[:args.limit]
    if not rows:
        raise ValueError("No requests")
    validate_inputs(rows, states)
    assert git_head(args.vendor_dir.resolve().parent) == PINNED_COMMIT
    os.environ.update(DOMAIN="beauty_product", OPENAI_API_TYPE="open_ai",
                      OPENAI_API_BASE=args.base_url,
                      OPENAI_API_KEY=os.environ.get(args.api_key_env, "EMPTY"),
                      CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.vendor_dir.resolve()))
    from llm4crs.agent_plan_first_openai import CRSAgentPlanFirstOpenAI
    from llm4crs.buffer import CandidateBuffer
    from llm4crs.mapper import MapTool
    from llm4crs.utils import get_openai_tokens

    class FixedMenuAgent(CRSAgentPlanFirstOpenAI):
        setup_prompts = fixed_prompt

    manifest = {
        "scope": "Fixed-candidate adaptation of real upstream Agent planning/execution/reader; not native SASRec/full-menu reproduction",
        "vendor_commit": PINNED_COMMIT, "arguments": vars(args),
        "input_hashes": {"requests": sha256_file(args.requests), "tool_states": sha256_file(args.tool_states)},
        "source_sha256": sha256_file(Path(__file__)),
        "audit_source_sha256": sha256_file(ROOT / "integrations/interecagent/native_smoke.py"),
        "sampling_seed": {"value": args.seed, "scope": "same explicit seed on every planner/reader API request; None omits the field"},
        "request_ids": [row["request_id"] for row in rows],
        "backend": "Frozen original full target-domain SVD raw scores; planner arguments never change state",
        "memory": "no_text versus up to 10 latest target-domain history titles; no source history or LLM summary",
        "candidate_visibility": "Planner receives pool size only; each Map output exposes at most 10 titles/aliases. Multiple native calls can expose more; every map is audited against the CF prefix.",
        "upstream_preserved": ["CRSAgentPlanFirstOpenAI.run/plan_and_exe/parser/reader", "ToolBox JSON plan execution",
                               "CandidateBuffer", "MapTool", "planner temperature 0", "reader temperature 1",
                               "native max_tokens=512 and stop strings", "native auto-map fallback requests 5"],
        "adaptations": ["two-tool-specific planning prompt", "fixed metadata corpus adapter",
                        "frozen SVD score tool instead of SASRec/full menu", "new agent/state/client per request and arm"],
        "labels": "Not read until all generation completes; preflight never reads labels",
        "metric_policy": "Raw actual-output quality retains invalid entry positions without CF filling; strict protocol-invalid-as-zero NDCG and Recall are separately reported. Neither policy silently repairs outputs.",
        "recall_ceiling": "Only protocol-valid outputs are bounded by CF Recall@10: every map must expose a prefix of the CF ranking of length <=10, all final aliases must be exposed, and the final list must contain 10 unique legal entries. Raw invalid outputs may exceed this ceiling and are reported separately.",
        "memory_build_tokens": 0, "memory_update_tokens": 0,
        "memory_cost_note": "Deterministic title serialization, not an LLM summary construction experiment",
    }
    write_json(audit.output / "manifest.json", manifest)
    results = []
    for row in rows:
        rid, state = row["request_id"], states[row["request_id"]]
        for arm in args.arms:
            case_id = rid + ":" + arm
            audit.request_id = case_id
            corpus = FixedCorpus(row)
            buffer = CandidateBuffer(corpus)
            ranker = FrozenSVDTool(corpus, buffer, state)
            mapper = MapTool(MAP_TOOL_NAME,
                             "Convert the first items in the current ordered buffer into aliases and titles. Input must be the integer 10 for this request. Maximum 10.",
                             corpus, buffer, max_rec_num=10, return_cols=["title"])
            tools = {"RankingTool": ranker, "MapTool": mapper}
            for tool in tools.values():
                audit.wrap_tool(tool, buffer)
            history, recent_ids = memory_text(row, arm)
            query = (row["request"] + "\nUse your tools to recommend exactly 10 items. "
                     "In your final response return only a JSON array of 10 unique exact candidate aliases "
                     "(such as C01), in recommendation order. Choose only items returned by the Map Tool. "
                     "Do not include titles, explanations, or extra text.")
            bot = FixedMenuAgent(row["domain"], tools, buffer, corpus, args.engine, "chat",
                                 enable_shorten=False, shorten_strategy="cut", demo_mode="zero",
                                 critic=None, reply_style="concise", timeout=args.timeout,
                                 user_profile_update=-1, enable_summarize=1,
                                 planning_recording_file=str(audit.output / "native_plans" / "planning.jsonl"))
            template = bot.setup_prompts(list(tools.values()))
            template.format(table_info=corpus.info(), history=history, input=query, reflection="")
            if args.preflight_only:
                results.append({"request_id": rid, "arm": arm, "status": "preflight_only_no_llm",
                                "candidate_count": len(buffer), "memory_history_ids": recent_ids,
                                "query": query, "text_memory": history})
                continue
            bot.init_agent(temperature=0.0)
            bot.set_mode("accuracy")
            audit.wrap_client(bot.agent, seed=args.seed)
            audit.wrap_phase(bot, "plan_and_exe", "planning_and_execution")
            audit.wrap_phase(bot, "_summarize_recommendation", "reader_response")
            before_tools, before_calls = audit.tool_calls, audit.client_calls
            start = time.monotonic()
            response, error, diagnostic = "", None, None
            try:
                with get_openai_tokens() as counter:
                    response = bot.run({"input": query}, chat_history=history)
                    diagnostic = dict(counter.get())
            except Exception as exc:
                error = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
            exposed = {alias for call in corpus.map_calls for alias in call["aliases"]}
            parsed = validate_rank(parse_rank(response), set(row["candidate_aliases"].values()), exposed)
            track_names = [entry["tool"] for entry in buffer.tracker]
            rank_before_map = bool(ranker.calls and corpus.map_calls and
                                   ranker.name in track_names and mapper.name in track_names and
                                   track_names.index(ranker.name) < track_names.index(mapper.name))
            cf_aliases = {row["candidate_aliases"][item] for item in state["full"]["ranking"][:10]}
            mapping_audit = audit_map_sequence(corpus.map_calls, state["full"]["ranking"], row["candidate_aliases"])
            valid = bool(not error and parsed["is_valid_list"] and rank_before_map
                         and not mapping_audit["map_sequence_violation"]
                         and not mapping_audit["exposure_outside_cf_top10"])
            result = {"request_id": rid, "user_id": row["user_id"], "arm": arm,
                      "status": "completed" if valid else "completed_with_invalid_output",
                      "valid_protocol_and_list": valid, "error": error, "response": response, "rank": parsed,
                      **mapping_audit,
                      "rank_before_map": rank_before_map, "map_calls": corpus.map_calls,
                      "exposed_unique_count": len(exposed),
                      "cf_top10_exposure_coverage": len(cf_aliases.intersection(exposed)) / 10,
                      "final_cf_top10_coverage": len(cf_aliases.intersection(parsed["aliases"][:10])) / 10,
                      "rank_tool_calls": ranker.calls, "native_tracker": buffer.tracker,
                      "native_plan_record": bot._plan_record_cache,
                      "native_failed_times": bot.failed_times, "memory_history_ids": recent_ids,
                      "memory_scope": "target_domain_only", "query": query, "text_memory": history,
                      "tool_call_count": audit.tool_calls - before_tools,
                      "client_api_invocations": audit.client_calls - before_calls,
                      "usage": audit.usage_summary(case_id), "upstream_token_counter_diagnostic": diagnostic,
                      "elapsed_seconds": time.monotonic() - start}
            results.append(result)
            audit.emit("fixed_candidate_request_end", result=result)
            write_json(audit.output / "requests.json", results)
    if args.preflight_only:
        write_json(audit.output / "requests.json", results)
        return {"status": "preflight_passed", "case_count": len(results), "llm_calls": 0}, 0
    # Labels become accessible only after final outputs and their audit records exist.
    labels = json.loads(args.labels.read_text())
    summaries = score_after_generation(results, rows, states, labels)
    write_json(audit.output / "requests.json", results)
    return {"status": "completed", "case_count": len(results), "arms": summaries,
            "labels_sha256": sha256_file(args.labels), "usage": audit.usage_summary(),
            "quality_scope": manifest["scope"], "recall_ceiling": manifest["recall_ceiling"]}, 0


def main():
    args = parser().parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    audit = Audit(args.output_dir, "interec-fixed-" + uuid.uuid4().hex[:16])
    try:
        result, code = execute(args, audit)
    except Exception as exc:
        result, code = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc),
                        "traceback": traceback.format_exc(), "usage": audit.usage_summary()}, 1
    write_json(audit.output / "result.json", result)
    print(json.dumps({"status": result["status"], "output_dir": str(args.output_dir), "exit_code": code}))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
