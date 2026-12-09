"""Reconcile local client calls; this is not a server execution audit."""
import json
from pathlib import Path

USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")


def checked_usage(value, where):
    if not isinstance(value, dict):
        raise ValueError("Missing actual token usage: " + where)
    result = {}
    for key in USAGE_KEYS:
        count = value.get(key)
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("Unknown or invalid %s at %s" % (key, where))
        result[key] = count
    if result["total_tokens"] != result["prompt_tokens"] + result["completion_tokens"]:
        raise ValueError("Inconsistent actual token totals: " + where)
    return result


def sum_usage(values):
    totals = dict.fromkeys(USAGE_KEYS, 0)
    for value in values:
        for key in USAGE_KEYS:
            totals[key] += value[key]
    return totals


def audit_client_ledger(shard_dirs, query_rows, summaries):
    """Account for all successful calls, including unconsumed results.

    Per-row and summary copies reference calls; they are not extra executions.
    Pending or failed calls with unknown usage prohibit a complete-cost claim.
    """
    starts, results = {}, {}
    for directory in sorted({str(Path(p).resolve()) for p in shard_dirs}):
        for suffix, collection in (("started", starts), ("result", results)):
            for path in sorted((Path(directory) / "calls").glob("*." + suffix + ".json")):
                record = json.loads(path.read_text())
                call_id = record.get("client_call_id")
                if not isinstance(call_id, str) or not call_id:
                    raise ValueError("Missing client_call_id: " + str(path))
                if call_id in collection:
                    raise ValueError("Duplicate client call file: " + call_id)
                collection[call_id] = (record, str(path))
    referenced = {}
    for phase, records in (("query", query_rows), ("memory_construction", summaries)):
        for record in records:
            call_id = record.get("client_call_id") or record.get("summary_call_id")
            if not isinstance(call_id, str) or not call_id:
                raise ValueError("Consumed output lacks client call ID: " + phase)
            ref = (phase, checked_usage(record.get("usage"), "consumed " + call_id), record.get("request_id"))
            if call_id in referenced and referenced[call_id] != ref:
                raise ValueError("Conflicting references to call: " + call_id)
            referenced[call_id] = ref
    successful, failed, orphan, unknown_cost, errors = [], [], [], [], []
    for call_id, (result, path) in sorted(results.items()):
        if call_id not in starts:
            errors.append("Result without started record: " + call_id)
        else:
            start = starts[call_id][0]
            for field in ("phase", "request_id", "payload_sha256", "base_url"):
                if field in start and field in result and start[field] != result[field]:
                    errors.append("Started/result %s mismatch: %s" % (field, call_id))
        phase = result.get("phase")
        if result.get("status") != "ok":
            failed.append({"client_call_id": call_id, "status": result.get("status"), "path": path})
            unknown_cost.append(call_id)
            if call_id in referenced:
                errors.append("Consumed a failed call: " + call_id)
            continue
        usage = checked_usage(result.get("usage"), path)
        call = {"client_call_id": call_id, "phase": phase, "usage": usage,
                "request_id": result.get("request_id"), "path": path,
                "elapsed_seconds": result.get("elapsed_seconds"),
                "started_utc": starts.get(call_id, ({}, ""))[0].get("started_utc"),
                "finished_utc": result.get("finished_utc")}
        successful.append(call)
        if call_id in referenced:
            ref_phase, ref_usage, ref_request = referenced[call_id]
            if (phase, usage) != (ref_phase, ref_usage) or (ref_request is not None and ref_request != result.get("request_id")):
                errors.append("Consumed output differs from call result: " + call_id)
        else:
            orphan.append(call)
    pending = sorted(set(starts) - set(results))
    unknown_cost.extend(pending)
    for call_id in sorted(set(referenced) - set(results)):
        errors.append("Consumed output has no call result: " + call_id)
    if unknown_cost:
        errors.append("Calls with unresolved actual cost: " + ", ".join(sorted(set(unknown_cost))))
    consumed_query = [c["usage"] for c in successful if referenced.get(c["client_call_id"], (None,))[0] == "query"]
    consumed_summary = [c["usage"] for c in successful if referenced.get(c["client_call_id"], (None,))[0] == "memory_construction"]
    return {
        "audit_kind": "client_request_ledger_only", "server_execution_reconciled": False,
        "complete": not errors, "errors": errors,
        "started_calls": len(starts), "successful_calls": len(successful),
        "failed_calls": failed, "pending_call_ids": pending,
        "unknown_cost_call_ids": sorted(set(unknown_cost)),
        "consumed_query_calls": len(consumed_query), "consumed_summary_calls": len(consumed_summary),
        "consumed_query_usage": sum_usage(consumed_query),
        "consumed_summary_usage": sum_usage(consumed_summary),
        "orphan_successful_calls": orphan,
        "orphan_successful_usage": sum_usage(c["usage"] for c in orphan),
        "all_successful_usage": sum_usage(c["usage"] for c in successful),
        "successful_call_records": successful,
        "cost_limit": "Successful client responses only; unresolved requests may have consumed additional server tokens.",
    }
