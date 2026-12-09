"""Independent catalog/trace checks for the eight synthetic six-tool requests."""
import argparse
from collections import Counter
import hashlib
import html
import json
import math
from pathlib import Path
import re


def read(path):
    return json.loads(path.read_text())


def strict_json_values(value):
    """Serialize unavailable metadata as null after all numeric checks finish."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: strict_json_values(item) for key, item in value.items()}
    if isinstance(value, list):
        return [strict_json_values(item) for item in value]
    return value


def normalize(value):
    return re.sub(r"[^a-z0-9]+", "", html.unescape(str(value)).lower())


def tool_kind(name):
    for text, label in [("storing", "Store"), ("look up", "Lookup"), ("properties", "HardFilter"),
                        ("similarity", "Similar"), ("ranking", "Rank"), ("mapping", "Map")]:
        if text in name.lower():
            return label
    return name


def assess(run, catalog, oracle, ledger):
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    result, manifest = read(run / "result.json"), read(run / "manifest.json")
    source = {q["request_id"]: q for q in manifest["requests"]}
    required = {
        "popular": {"Rank", "Map"}, "price": {"HardFilter", "Rank", "Map"},
        "category": {"HardFilter", "Rank", "Map"}, "preference": {"Rank", "Map"},
        "similarity": {"Similar", "Rank", "Map"}, "preference_price": {"HardFilter", "Rank", "Map"},
        "lookup": {"Lookup"}, "store": {"Store", "Rank", "Map"},
    }
    cases = []
    for row in result["requests"]:
        rid = row["request_id"]
        kind = rid.removeprefix("native-smoke-")
        trace = [e for e in events if e.get("request_id") == rid]
        starts = {e["call_id"]: e for e in trace if e["event"] == "tool_start"}
        tool_results = []
        mapped = []
        for event in trace:
            if event["event"] not in {"tool_end", "tool_error"}:
                continue
            start = starts[event["call_id"]]
            name = tool_kind(start["tool"])
            record = {"tool": name, "native_name": start["tool"], "input": start["inputs"],
                      "candidate_count_before": len(start["candidate_ids_before"]),
                      "candidate_count_after": len(event["candidate_ids_after"]),
                      "output": event.get("output"), "error": event.get("error"),
                      "elapsed_seconds": event.get("elapsed_seconds")}
            if name == "Map" and event["event"] == "tool_end":
                numbers = re.findall(r"-?\d+", str(start["inputs"]))
                count = min(int(numbers[0]) if numbers else 5, 20)
                selected = start["candidate_ids_before"][:count]
                record["mapped_ids_from_buffer"] = selected
                mapped += selected
            tool_results.append(record)
        tools = [t["tool"] for t in tool_results]
        metadata = [{"id": int(item), "title": str(catalog.loc[item, "title"]),
                     "price": float(catalog.loc[item, "price"]), "category": str(catalog.loc[item, "category"]),
                     "visited_num": float(catalog.loc[item, "visited_num"])}
                    for item in mapped if item in catalog.index]
        checks = {
            "required_tools_executed": required[kind].issubset(set(tools)),
            "no_raised_tool_error": all(t["error"] is None for t in tool_results),
            "no_silent_tool_error_output": not any(re.search(r"something went wrong|some thing went wrong|tool is broken|cannot execute|can not seach", str(t["output"]), re.I) for t in tool_results),
            "no_native_failure_reply": not row.get("response", "").startswith("Something went wrong"),
            "store_only_when_user_supplies_candidates": kind == "store" or "Store" not in tools,
            "no_placeholder_items_in_tool_inputs": not any(re.search(r"BEAUTY_PRODUCT\d+", str(t["input"]), re.I) for t in tool_results),
        }
        response = row.get("response", "")
        numbered_entries = re.findall(r"^\s*\d+[.)]\s+(.+)$", response, re.M)
        recommendation_text = "\n".join(numbered_entries) if numbered_entries else response
        if kind == "lookup":
            prices = []
            for tool in tool_results:
                if tool["tool"] == "Lookup":
                    try:
                        records = json.loads(tool["output"])
                        prices += [float(record["price"]) for record in records if "price" in record]
                    except (TypeError, ValueError, KeyError):
                        pass
            expected = oracle["lookup"]["price"]
            checks["lookup_value_matches_catalog"] = bool(prices) and all(math.isclose(v, expected, abs_tol=1e-6) for v in prices)
            checks["final_price_matches_catalog"] = ("%.2f" % expected) in response
            checks["final_product_identified"] = normalize(oracle["lookup"]["title"]) in normalize(response)
        else:
            count = 1 if kind == "store" else 5
            checks["map_exposes_requested_count_unique_known_ids"] = len(mapped) == count and len(set(mapped)) == count and len(metadata) == count
            checks["final_response_contains_all_mapped_titles"] = bool(metadata) and all(normalize(item["title"]) in normalize(recommendation_text) for item in metadata)
            if kind == "popular":
                threshold = float(catalog["visited_num"].nlargest(count).iloc[-1])
                popularity = [item["visited_num"] for item in metadata]
                checks["global_popularity_top_items"] = len(popularity) == count and all(v >= threshold for v in popularity) and popularity == sorted(popularity, reverse=True)
            if kind in {"price", "preference_price"}:
                ceiling = 15 if kind == "price" else 20
                checks["all_mapped_items_satisfy_price"] = bool(metadata) and all(math.isfinite(item["price"]) and 0 < item["price"] < ceiling for item in metadata)
            if kind == "category":
                checks["all_mapped_items_are_skin_care"] = bool(metadata) and all("skin" in item["category"].lower() for item in metadata)
            if kind in {"preference", "preference_price"}:
                history_ids = {1, 2} if kind == "preference" else {1}
                checks["historical_items_excluded"] = not (set(mapped) & history_ids)
                rank_args = []
                for tool in tool_results:
                    if tool["tool"] == "Rank":
                        try:
                            rank_args.append(json.loads(tool["input"]))
                        except (TypeError, ValueError):
                            pass
                titles = {normalize(catalog.loc[item, "title"]) for item in history_ids}
                checks["history_passed_to_preference_ranker"] = any(arg.get("schema") == "preference" and titles.issubset({normalize(t) for t in arg.get("prefer", [])}) for arg in rank_args)
            if kind == "store":
                checks["mapped_items_within_user_pair"] = bool(mapped) and set(mapped).issubset(set(oracle["store"]["allowed_ids"]))
                checks["store_contains_exactly_user_pair"] = any(set(e["candidate_ids_after"]) == set(oracle["store"]["allowed_ids"]) for e in trace if e["event"] == "tool_end" and tool_kind(e["tool"]) == "Store")
        plans = [e["response"]["choices"][0]["message"]["content"] for e in trace
                 if e["event"] == "llm_client_end" and e["stage"] == "planning_and_execution"]
        error_sequences = [e["sequence"] for e in trace if e["event"] == "tool_error" or
                           (e["event"] == "tool_end" and re.search(r"something went wrong|some thing went wrong|tool is broken|can not seach", str(e.get("output")), re.I))]
        first_error = min(error_sequences) if error_sequences else None
        map_after_error = first_error is not None and any(e["event"] == "tool_start" and tool_kind(e["tool"]) == "Map" and e["sequence"] > first_error for e in trace)
        reader_after_error = first_error is not None and any(e["event"] == "llm_client_start" and e["stage"] == "reader_response" and e["sequence"] > first_error for e in trace)
        cases.append({"request_id": rid, "synthetic_query": source[rid]["query"], "actual_tools": tools,
                      "checks": checks, "strict_workflow_pass": all(checks.values()),
                      "failed_checks": [key for key, value in checks.items() if not value],
                      "planner_outputs": plans, "tool_results": tool_results, "mapped_metadata": metadata,
                      "mapped_item_count": len(mapped),
                      "reader_exact_mapped_title_mentions": sum(normalize(item["title"]) in normalize(response) for item in metadata),
                      "reader_recommendation_exact_supported_count": sum(normalize(item["title"]) in normalize(recommendation_text) for item in metadata),
                      "reader_numbered_entries": len(numbered_entries),
                      "error_containment": {"observed_tool_error": first_error is not None,
                                            "map_called_after_error": map_after_error,
                                            "reader_called_after_error": reader_after_error,
                                            "generic_failure_reply": response.startswith("Something went wrong"),
                                            "stopped_before_map_and_reader": first_error is not None and not map_after_error and not reader_after_error},
                      "final_response": response, "usage": row["usage"], "elapsed_seconds": row["elapsed_seconds"]})
    physical = []
    if ledger and ledger.exists():
        physical = [json.loads(line) for line in ledger.read_text().splitlines() if line.strip()]
        physical = [r for r in physical if r.get("client_run_id") == manifest["run_id"] and r.get("record_type") == "physical_completion"]
    return {
        "status": "completed_semantic_workflow_audit", "run_dir": str(run), "run_id": manifest["run_id"],
        "scope": "Eight synthetic requests over real Beauty metadata/tools. No held-out labels or quality metrics.",
        "adapter_scope": ("Raw-array prompt plus declared state/error/ranker guards; see run guard_manifest.json." if "guard_adapter" in manifest else "Only toolbox raw-array prompt format plus existing catalog-ID buffer boundary fix; native parser/plan/tool behavior retained."),
        "case_count": len(cases), "strict_workflow_passes": sum(c["strict_workflow_pass"] for c in cases),
        "tool_call_counts": dict(Counter(t for c in cases for t in c["actual_tools"])),
        "tool_coverage_count": len(set(t for c in cases for t in c["actual_tools"])),
        "cases": cases, "client_usage": result["usage"], "physical_request_records": physical,
        "quality_metrics": None,
        "limits": ["Required-tool checks enforce the published recommendation contract, even if a direct answer could be sensible.",
                   "Full normalized title matching is a strict automated reader grounding check; it can reject shortened product titles.",
                   "Price checks require finite positive listed prices and the user threshold.",
                   "No assertion is made about personal recommendation quality or optimality of similarity/preference outputs.",
                   "The independent direct-tool suite is needed for numerical ranking and similarity correctness; tool invocation alone is insufficient."],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--resource-dir", type=Path, required=True)
    p.add_argument("--oracle", type=Path, required=True)
    p.add_argument("--server-ledger", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import pandas as pd
    catalog = pd.read_feather(args.resource_dir / "products.ftr").set_index("id", drop=False)
    report = assess(args.run_dir, catalog, read(args.oracle), args.server_ledger)
    report["catalog_sha256"] = hashlib.sha256((args.resource_dir / "products.ftr").read_bytes()).hexdigest()
    report = strict_json_values(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    body = ["<h1>Native six-tool Agent: semantic workflow audit</h1>", "<p>" + html.escape(report["scope"]) + "</p>",
            "<p>Strict workflow passes: %d/%d. This is not recommendation accuracy.</p>" % (report["strict_workflow_passes"], report["case_count"]),
            "<table><tr><th>Case</th><th>Actual tools</th><th>Pass</th><th>Failed checks</th></tr>"]
    for c in report["cases"]:
        body.append("<tr><td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>" % tuple(html.escape(str(v)) for v in [c["request_id"], " → ".join(c["actual_tools"]), c["strict_workflow_pass"], "; ".join(c["failed_checks"])]))
    body.append("</table>")
    for c in report["cases"]:
        body.append("<details><summary>" + html.escape(c["request_id"]) + "</summary><pre>" + html.escape(json.dumps(c, ensure_ascii=False, indent=2)) + "</pre></details>")
    body.append("<h2>Limits</h2><ul>" + "".join("<li>" + html.escape(v) + "</li>" for v in report["limits"]) + "</ul>")
    args.output.with_suffix(".html").write_text("<!doctype html><meta charset='utf-8'><style>body{max-width:1150px;margin:2em auto;font-family:sans-serif}td,th{border:1px solid #ccc;padding:8px}table{border-collapse:collapse}pre{white-space:pre-wrap}details{margin:1em 0}</style>" + "\n".join(body))
    print(json.dumps({"output": str(args.output), "passes": report["strict_workflow_passes"], "cases": report["case_count"], "tools": report["tool_call_counts"]}))


if __name__ == "__main__":
    main()
