"""Paired evidence checks for the unchanged-request native/guarded Agent runs."""
import argparse
from datetime import datetime
import json
from pathlib import Path


def load(path):
    return json.loads(path.read_text(), parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def events(run):
    return [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]


def planner_inputs(rows):
    result = {}
    for row in rows:
        if row["event"] == "llm_client_start" and row["stage"] == "planning_and_execution":
            args = dict(row["parameters"])
            args.pop("extra_headers", None)  # run/call correlation IDs must differ
            result[row["request_id"]] = args
    return result


def summarize(audit, rows):
    contained = sum(c["error_containment"]["stopped_before_map_and_reader"] for c in audit["cases"])
    success = audit["strict_workflow_passes"]
    physical = audit["physical_request_records"]
    usage = {key: sum(p["usage"][key] for p in physical) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    assert usage == audit["client_usage"]["successful_response_usage_sum"]
    ready = next(row for row in rows if row["event"] == "native_tools_ready")
    end = [row for row in rows if row["event"] == "request_end"][-1]
    return {"task_success": success, "safe_stops_still_task_failures": contained,
            "other_task_failures": audit["case_count"] - success - contained,
            "tool_calls": sum(audit["tool_call_counts"].values()), "physical_llm_calls": len(physical),
            "physical_tokens": usage, "client_physical_usage_equal": True,
            "request_batch_seconds_after_tools_ready": (datetime.fromisoformat(end["timestamp_utc"]) - datetime.fromisoformat(ready["timestamp_utc"])).total_seconds(),
            "sum_request_seconds": sum(c["elapsed_seconds"] for c in audit["cases"])}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-audit", required=True, type=Path)
    p.add_argument("--guarded-audit", required=True, type=Path)
    p.add_argument("--raw-run", required=True, type=Path)
    p.add_argument("--guarded-run", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    a, b = load(args.raw_audit), load(args.guarded_audit)
    ma, mb = load(args.raw_run / "manifest.json"), load(args.guarded_run / "manifest.json")
    ea, eb = events(args.raw_run), events(args.guarded_run)
    checks = {key + "_identical": ma[key] == mb[key] for key in ["requests", "resource_hashes", "fixed_settings", "demo_sha256", "vendor_commit"]}
    checks["planner_parameters_identical_except_correlation_headers"] = planner_inputs(ea) == planner_inputs(eb)
    checks["planner_outputs_identical"] = {c["request_id"]: c["planner_outputs"] for c in a["cases"]} == {c["request_id"]: c["planner_outputs"] for c in b["cases"]}
    assert all(checks.values()), checks
    report = {"scope": "Paired workflow/safety check on eight synthetic user requests; no recommendation quality claim.",
              "controlled_inputs": checks, "raw": summarize(a, ea), "guarded": summarize(b, eb),
              "artifacts": {"raw_audit": str(args.raw_audit), "guarded_audit": str(args.guarded_audit),
                            "raw_run": str(args.raw_run), "guarded_run": str(args.guarded_run)},
              "interpretation": "Same planner inputs and plans. Guards prevent two invalid executions from reaching Map/reader, but do not improve task completion: both runs complete only the catalog lookup request.",
              "safe_stop_requests": [c["request_id"] for c in b["cases"] if c["error_containment"]["stopped_before_map_and_reader"]],
              "limits": ["Actual tool calls do not imply tool numerical correctness or successful user tasks.",
                         "Reader/plan mistakes remain; safeguards do not correct unsupported candidate selection or hallucinated product descriptions.",
                         "This single frozen batch is an interface acceptance check, not a statistically powered LLM benchmark."]}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
