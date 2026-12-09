"""Bind passed preflight evidence and launch the fixed 32-call smoke once."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from reader_memory_run import file_hash, now, read, save_new

ROOT = Path(__file__).resolve().parents[2]


def main():
    run_root = ROOT / "runs/cross_domain_transfer_v1/reader"
    fixture = ROOT / "runs/cross_domain_transfer_v1/fixture"
    reports = ROOT / "reports/cross_domain_transfer_v1"
    data_path = reports / "data_integrity_gate.json"
    capacity_path = reports / "preflight_integrity_token_capacity_v2.json"
    data, capacity = read(data_path), read(capacity_path)
    assert data.get("status") == "passed", "data integrity gate has not passed"
    assert data["checks"] and all(value is True for value in data["checks"].values()), "data integrity check failed"
    assert not data.get("errors"), "data gate reports errors"
    assert capacity["passed"] and capacity["token_capacity_passed"]
    assert capacity["users"] == 398 and capacity["audited_prompts"] == capacity["passed_prompts"] == 3184
    assert capacity["max_prompt_plus_reserved_output"] <= 32768
    assert not capacity.get("errors")
    manifests = [read(run_root / ("shard" + str(i)) / "manifest.json") for i in range(3)]
    config = manifests[0]["configuration"]
    for manifest in manifests:
        assert len(manifest["configuration"]["cohort_request_ids"]) == 398
        for key in ("source_hashes", "fixture_inputs"):
            assert manifest["configuration"][key] == config[key]
    for name, value in config["source_hashes"].items():
        assert file_hash(ROOT / name) == value, "runner source changed after preflight"
    for name, value in config["fixture_inputs"].items():
        assert file_hash(fixture / name) == value, "fixture changed after preflight"
    assert len(read(fixture / "selection.json")["smoke_request_ids"]) == 4
    assert not list(run_root.glob("shard*/calls/*.started.json")), "model calls already exist; inspect and resume explicitly"
    subprocess.run([sys.executable, "-B", str(ROOT / "integrations/interecagent/cross_domain_transfer_ingest_check.py"),
                    "--fixture", str(fixture), "--check-contracts"], cwd=ROOT, check=True)
    lock = {"status": "PASS", "created_utc": now(), "fixture_inputs": config["fixture_inputs"],
            "source_hashes": config["source_hashes"],
            "audit_evidence_sha256": {str(p.relative_to(ROOT)): file_hash(p) for p in (data_path, capacity_path)},
            "analysis_source_sha256": file_hash(ROOT / "integrations/interecagent/cross_domain_transfer_analysis.py"),
            "analysis_configuration": {"bootstrap_replicates": 10000, "bootstrap_seed": 20261111,
                "primary": ["D-C", "D-C1_native"], "ci_level_each": 0.975, "practical_delta": 0.01},
            "source_alpha": read(fixture / "manifest.json")["source_alpha"],
            "expected_confirm_users": 398, "expected_full_reader_rows": 3184, "expected_smoke_reader_rows": 32,
            "smoke_quality_used_as_gate": False}
    save_new(run_root / "EXECUTION_LOCK.json", lock)
    save_new(run_root / "SMOKE_START.json", {"started_utc": now(), "new_calls_expected": 32,
             "execution_lock_sha256": file_hash(run_root / "EXECUTION_LOCK.json")})
    command = [sys.executable, "-B", "-u", str(ROOT / "integrations/interecagent/reader_memory_launch.py"),
        "--mode", "smoke", "--run-root", str(run_root), "--fixture-dir", str(fixture),
        "--runner-script", str(ROOT / "integrations/interecagent/cross_domain_transfer_run.py")]
    print(json.dumps({"stage": "smoke", "status": "starting", "expected_calls": 32}), flush=True)
    raise SystemExit(subprocess.run(command, cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
