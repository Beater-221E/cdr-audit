"""Bind smoke evidence and detach the full experiment plus final audits once."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from reader_memory_run import file_hash, now, read, save_new

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-report", type=Path, required=True)
    parser.add_argument("--runtime-report", type=Path, required=True)
    args = parser.parse_args()
    run_root = ROOT / "runs/cross_domain_transfer_v1/reader"
    fixture = ROOT / "runs/cross_domain_transfer_v1/fixture"
    reports = ROOT / "reports/cross_domain_transfer_v1"
    physical = read(args.runtime_report)
    integrity = read(args.execution_report)
    assert physical["passed"] and not physical["errors"]
    for key in ("unique_client_call_ids", "physical_completion_rows", "client_result_rows", "calls_with_known_physical_usage"):
        assert physical[key] == 32, key
    assert physical["delivery_failure_rows"] == 0 and physical["unknown_usage_call_ids"] == []
    assert integrity["passed"] and not integrity.get("errors")
    assert integrity["checked_reader_rows"] == integrity["passed_reader_rows"] == 32
    assert not (run_root / "FULL_PIPELINE_STARTED.json").exists(), "full run already started; inspect instead of relaunching"
    save_new(run_root / "SMOKE_GATE.json", {"status": "PASS", "created_utc": now(),
        "execution_lock_sha256": file_hash(run_root / "EXECUTION_LOCK.json"),
        "physical_report": str(args.runtime_report.resolve()), "physical_report_sha256": file_hash(args.runtime_report),
        "execution_report": str(args.execution_report.resolve()), "execution_report_sha256": file_hash(args.execution_report),
        "actual_calls": 32, "quality_used_for_gate": False, "invalid_rankings_do_not_fail_gate": True})
    command = [sys.executable, "-B", "-u", str(ROOT / "integrations/interecagent/cross_domain_transfer_finish.py"),
        "--fixture", str(fixture), "--run-root", str(run_root), "--reports", str(reports),
        "--monitor-dir", str(ROOT / "runs/cross_domain_transfer_v1/monitor")]
    with (run_root / "full_pipeline.log").open("x") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    value = {"pid": process.pid, "started_utc": now(), "command": command,
             "expected_users": 398, "expected_total_reader_calls": 3184, "reused_smoke_calls": 32,
             "new_calls_expected": 3152, "post_run": "physical reconciliation, actual payload/output audit, epochs, frozen analysis"}
    save_new(run_root / "FULL_PIPELINE_PROCESS.json", value)
    print(json.dumps(value), flush=True)


if __name__ == "__main__":
    main()
