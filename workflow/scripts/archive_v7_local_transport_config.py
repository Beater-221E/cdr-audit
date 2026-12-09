#!/usr/bin/env python3
"""Preserve a zero-inference setup before a documented technical correction."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--archive-name',default='local_qwen7b_v1_podip_config_only')
p.add_argument('--reason',default='Headnode cannot reach pod IP; use localhost kubectl port-forward.')
a=p.parse_args()
assert Path(a.archive_name).name==a.archive_name and a.archive_name!='local_qwen7b_v1'
run=root/'runs/evidence_coverage_v7/local_qwen7b_v1'
archive=run.with_name(a.archive_name)
protocol=root/'configs/evidence_coverage_v7_local_qwen7b_v1.json'
assert not archive.exists()
assert not (run/'api/call_cache').exists(), 'Any model call forbids a configuration-only archive'
freeze=json.loads((run/'local_freeze.json').read_text())
shutil.copy2(protocol,run/'provenance/protocol.json')
for name,expected in freeze['code_sha256'].items():
    path=root/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    target=run/'provenance/frozen_code'/name
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(path,target)
def controls(phase):
    path=run/'api'/phase/'dry_run.json'
    return json.loads(path.read_text()).get('controls_passed') if path.exists() else None
record=dict(status='archived_configuration_only',reason=a.reason,
    old_endpoint=freeze['base_url'],replacement_endpoint='http://127.0.0.1:18080/v1',
    physical_model_calls=0,development_controls_passed=controls('development'),confirmation_controls_passed=controls('confirmation'),
    old_freeze_sha256=hashlib.sha256((run/'local_freeze.json').read_bytes()).hexdigest(),
    original_protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest(),scientific_code_changed=False)
(run/'TRANSPORT_CONFIG_DIAGNOSTIC.json').write_text(json.dumps(record,indent=2)+'\n')
run.rename(archive)
protocol.unlink()  # Byte-exact archived copy above; no generated scientific output exists.
print(json.dumps(dict(status='archived',directory=str(archive),physical_calls=0)))
