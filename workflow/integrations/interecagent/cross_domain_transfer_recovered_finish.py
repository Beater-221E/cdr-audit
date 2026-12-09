"""Wait for the detached recovery attempt, audit, then run frozen analysis.

No generation or retry is performed. Original failure artifacts are preserved.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.dont_write_bytecode = True


def now():
    return datetime.now(timezone.utc).isoformat()


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def local_path(value):
    text = str(value)
    prefix = "/home/user/agent4rec/"
    return ROOT / text[len(prefix):] if text.startswith(prefix) else Path(text)


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())


def wait_for_attempt(attempt, timeout, poll):
    deadline, heartbeat = time.monotonic() + timeout, 0
    while True:
        failed, complete = attempt / "FAILED.json", attempt / "COMPLETE.json"
        require(not failed.exists(), "recovery attempt has FAILED.json: " + str(failed))
        if complete.exists():
            return read(complete)
        require(time.monotonic() < deadline, "timed out waiting for recovery attempt; no inference retry")
        if time.monotonic() >= heartbeat:
            print(json.dumps({"utc": now(), "state": "waiting_for_attempt", "attempt_dir": str(attempt)}), flush=True)
            heartbeat = time.monotonic() + 60
        time.sleep(min(poll, max(0, deadline - time.monotonic())))


def check_complete(complete, attempt, reader, sidecar):
    lock = read(reader / "EXECUTION_LOCK.json")
    manifest = read(reader / "shard2/manifest.json")
    require(complete["status"] == "PASS", "attempt completion did not pass")
    require(complete["run_id"] == manifest["run_id"], "attempt run identity mismatch")
    require(complete["source_hashes"] == lock["source_hashes"] == manifest["configuration"]["source_hashes"], "attempt source binding mismatch")
    require(complete["sidecar_sha256"] == sha(sidecar), "attempt recovery sidecar changed")
    wrapper = ROOT / "integrations/interecagent/cross_domain_transfer_resume_recovery.py"
    require(complete["wrapper_sha256"] == sha(wrapper), "attempt recovery wrapper changed")
    require(complete["attempt_plan_sha256"] == sha(attempt / "PLAN.json"), "attempt plan changed")
    if "attempt_plan_path" in complete:
        require(local_path(complete["attempt_plan_path"]).resolve() == (attempt / "PLAN.json").resolve(), "attempt plan path differs")
    for name, expected in {"expected_reader_rows": 1056, "unique_reader_rows": 1056,
                           "newly_issued_model_calls": 958, "recovered_server_completions": 1,
                           "original_http_received_calls": 1055}.items():
        require(complete[name] == expected, "attempt count differs: " + name)
    require(complete["original_recovered_result_cache_present"] is False, "recovery fabricated original HTTP cache")
    require(complete["result_ledger_sha256"] == sha(reader / "shard2/results.jsonl"), "completed reader ledger changed")
    return lock


def execute(command, log_path):
    with log_path.open("x") as log:
        result = subprocess.run(command, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)
    require(result.returncode == 0, "offline step failed with exit {}: {}".format(result.returncode, log_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "run-root", "reports", "attempt-dir", "recovery-sidecar"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--capacity-report", type=Path)
    parser.add_argument("--monitor-dir", type=Path)
    parser.add_argument("--wait-timeout-seconds", type=float, default=7200)
    parser.add_argument("--poll-seconds", type=float, default=5)
    args = parser.parse_args()
    require(args.wait_timeout_seconds > 0 and 0 < args.poll_seconds <= 60, "invalid wait bounds")
    for name in ("fixture", "run_root", "reports", "attempt_dir", "recovery_sidecar"):
        setattr(args, name, getattr(args, name).resolve())
    args.reports.mkdir(parents=True, exist_ok=True)
    audit_output = args.reports / "full_recovered_completion_audit.json"
    analysis_output = args.reports / "full_analysis.json"
    marker = args.run_root / "RECOVERED_PIPELINE_{}.json"
    outputs = [Path(str(marker).format(kind)) for kind in ("STARTED", "DONE", "FAILED")]
    outputs += [audit_output, audit_output.with_name(audit_output.stem + ".calls.jsonl"),
                analysis_output, analysis_output.with_suffix(".html"), analysis_output.with_suffix(".REPRODUCE.txt"),
                args.reports / "full_recovered_audit.log", args.reports / "full_recovered_analysis.log"]
    require(not any(p.exists() for p in outputs), "refusing to overwrite existing recovered pipeline outputs")
    if args.monitor_dir:
        args.monitor_dir = args.monitor_dir.resolve()
        require(args.monitor_dir != args.run_root.parent / "monitor", "must preserve original monitor/STOP")
    save(outputs[0], {"status": "STARTED", "started_utc": now(), "pid": os.getpid(),
        "attempt_dir": str(args.attempt_dir), "recovery_sidecar_sha256": sha(args.recovery_sidecar),
        "wait_timeout_seconds": args.wait_timeout_seconds, "source_sha256": sha(__file__),
        "llm_calls_issued_by_finish": 0})
    try:
        complete = wait_for_attempt(args.attempt_dir, args.wait_timeout_seconds, args.poll_seconds)
        lock = check_complete(complete, args.attempt_dir, args.run_root, args.recovery_sidecar)
        capacity = args.capacity_report or args.reports / "preflight_integrity_token_capacity_v2.json"
        audit_script = ROOT / "integrations/interecagent/cross_domain_transfer_recovered_completion_audit.py"
        execute([sys.executable, "-B", str(audit_script), "--fixture-dir", str(args.fixture),
                 "--run-root", str(args.run_root), "--capacity-report", str(capacity),
                 "--recovery-sidecar", str(args.recovery_sidecar), "--output", str(audit_output)],
                args.reports / "full_recovered_audit.log")
        audit = read(audit_output)
        require(audit["passed"] and not audit["errors"], "full recovery audit did not pass")
        for key, expected in {"checked_reader_rows": 3184, "passed_reader_rows": 3184,
                "original_http_received_rows": 3183, "server_recovered_rows": 1,
                "historical_delivery_failure_rows": 1, "delivery_failure_rows": 1,
                "unresolved_delivery_failure_rows": 0, "duplicate_physical_generations": 0}.items():
            require(audit[key] == expected, "completion accounting differs: " + key)
        analysis_script = ROOT / "integrations/interecagent/cross_domain_transfer_analysis.py"
        require(sha(analysis_script) == lock["analysis_source_sha256"], "frozen analysis changed")
        configuration = lock["analysis_configuration"]
        require(configuration["bootstrap_replicates"] == 10000 and configuration["bootstrap_seed"] == 20261111,
                "frozen bootstrap settings differ")
        execute([sys.executable, "-B", str(analysis_script), "--fixture", str(args.fixture),
                 "--run-root", str(args.run_root), "--output", str(analysis_output),
                 "--bootstrap-replicates", "10000", "--bootstrap-seed", "20261111"],
                args.reports / "full_recovered_analysis.log")
        require(analysis_output.is_file() and analysis_output.with_suffix(".html").is_file(), "analysis outputs incomplete")
        done = {"status": "PASS", "finished_utc": now(), "attempt_complete_sha256": sha(args.attempt_dir / "COMPLETE.json"),
                "recovery_sidecar_sha256": sha(args.recovery_sidecar), "audit_path": str(audit_output),
                "audit_sha256": sha(audit_output), "analysis_path": str(analysis_output),
                "analysis_sha256": sha(analysis_output), "analysis_html_sha256": sha(analysis_output.with_suffix(".html")),
                "analysis_source_sha256": sha(analysis_script), "reader_rows": 3184,
                "original_http_received_rows": 3183, "server_recovered_rows": 1,
                "historical_delivery_failure_rows": 1, "unresolved_delivery_failure_rows": 0,
                "actual_usage": audit["actual_usage"], "gpu_utilization_claim": None,
                "llm_calls_issued_by_finish": 0, "original_failure_artifacts_preserved": True}
        save(outputs[1], done)
        print(json.dumps(done, ensure_ascii=False), flush=True)
    except Exception as exc:
        save(outputs[2], {"status": "FAIL", "failed_utc": now(), "error": str(exc),
            "traceback": traceback.format_exc(), "llm_calls_issued_by_finish": 0,
            "original_failure_artifacts_preserved": True})
        raise
    finally:
        if args.monitor_dir:
            args.monitor_dir.mkdir(parents=True, exist_ok=True)
            stop = args.monitor_dir / "STOP"
            if not stop.exists():
                with stop.open("x") as stream:
                    stream.write(now() + "\n")


if __name__ == "__main__":
    main()
