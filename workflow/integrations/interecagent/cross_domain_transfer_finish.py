"""Run the frozen full cohort and its post-run audits without automatic retries."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[2]


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def execute(name, command, directory):
    with (directory / (name + ".log")).open("x") as log:
        print(json.dumps({"stage": name, "event": "started", "time": stamp(), "command": command}), flush=True)
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    print(json.dumps({"stage": name, "event": "finished", "time": stamp(), "exit_code": result.returncode}), flush=True)
    if result.returncode:
        raise RuntimeError(name + " failed; preserve outputs and reconcile before any resume")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--monitor-dir", type=Path, required=True)
    args = parser.parse_args()
    fixture, run_root, reports = args.fixture.resolve(), args.run_root.resolve(), args.reports.resolve()
    monitor_dir = args.monitor_dir.resolve()
    gate = json.loads((run_root / "SMOKE_GATE.json").read_text())
    if gate.get("status") != "PASS":
        raise ValueError("smoke gate has not passed")
    reports.mkdir(parents=True, exist_ok=True)
    save(run_root / "FULL_PIPELINE_STARTED.json", {"pid": os.getpid(), "started_utc": stamp(),
        "fixture": str(fixture), "expected_users": 398, "expected_reader_rows": 3184,
        "new_calls_beyond_32_smoke": 3152, "automatic_retries": 0})
    try:
        execute("full_launcher", [sys.executable, "-B", "-u", str(ROOT / "integrations/interecagent/reader_memory_launch.py"),
            "--mode", "full", "--run-root", str(run_root), "--fixture-dir", str(fixture),
            "--runner-script", str(ROOT / "integrations/interecagent/cross_domain_transfer_run.py")], run_root)
        physical_path = reports / "full_physical_runtime.json"
        execute("full_physical_reconciliation", [sys.executable, "-B", str(ROOT / "integrations/interecagent/reconcile_reader_runtime.py"),
            "--run-dir", str(run_root), "--monitor-dir", str(monitor_dir), "--output", str(physical_path)], run_root)
        physical = json.loads(physical_path.read_text())
        if not physical.get("passed") or physical.get("errors"):
            raise ValueError("full physical runtime reconciliation did not pass")
        for key in ("unique_client_call_ids", "physical_completion_rows", "client_result_rows", "calls_with_known_physical_usage"):
            if physical.get(key) != 3184:
                raise ValueError("full physical count mismatch: " + key)
        if physical.get("delivery_failure_rows") != 0 or physical.get("unknown_usage_call_ids") != []:
            raise ValueError("physical delivery/usage is not fully reconciled")
        integrity_path = reports / "full_execution_integrity.json"
        execute("full_execution_integrity", [sys.executable, "-B", str(ROOT / "integrations/interecagent/cross_domain_transfer_execution_audit.py"),
            "--stage", "full", "--fixture-dir", str(fixture), "--run-root", str(run_root),
            "--capacity-report", str(reports / "preflight_integrity_token_capacity_v2.json"),
            "--runtime-report", str(physical_path), "--output", str(integrity_path)], run_root)
        integrity = json.loads(integrity_path.read_text())
        if not integrity.get("passed") or integrity.get("checked_reader_rows") != 3184 or integrity.get("passed_reader_rows") != 3184:
            raise ValueError("full actual-payload/output integrity audit did not pass")
        execute("full_runtime_epochs", [sys.executable, "-B", str(ROOT / "integrations/interecagent/reader_runtime_epochs.py"),
            "--runtime-report", str(physical_path), "--monitor-dir", str(monitor_dir),
            "--output", str(reports / "full_runtime_epochs.json")], run_root)
        lock = json.loads((run_root / "EXECUTION_LOCK.json").read_text())
        import hashlib
        analysis_path = ROOT / "integrations/interecagent/cross_domain_transfer_analysis.py"
        if hashlib.sha256(analysis_path.read_bytes()).hexdigest() != lock["analysis_source_sha256"]:
            raise ValueError("frozen analysis source changed; review before analysis")
        execute("full_analysis", [sys.executable, "-B", str(ROOT / "integrations/interecagent/cross_domain_transfer_analysis.py"),
            "--fixture", str(fixture), "--run-root", str(run_root),
            "--output", str(reports / "full_analysis.json"), "--bootstrap-replicates", "10000",
            "--bootstrap-seed", "20261111"], run_root)
        save(run_root / "FULL_PIPELINE_DONE.json", {"status": "reader_physical_audit_and_analysis_complete",
             "finished_utc": stamp(), "report": str(reports / "full_analysis.json"),
             "physical_runtime_reconciliation": str(physical_path)})
    except Exception as exc:
        save(run_root / "FULL_PIPELINE_FAILED.json", {"status": "stopped_no_automatic_retry", "finished_utc": stamp(),
             "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
        raise
    finally:
        if monitor_dir.exists() and not (monitor_dir / "STOP").exists():
            (monitor_dir / "STOP").write_text("Cross-domain pipeline stopped at " + stamp() + "\n")


if __name__ == "__main__":
    main()
