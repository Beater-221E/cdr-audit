#!/usr/bin/env python3
"""Freeze the already-tested v8 release; never approves or starts API calls."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if read(path)!=value:raise ValueError('Existing frozen artifact differs: '+str(path))
    else:path.write_text(json.dumps(value,indent=2)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--validated-config',default='/tmp/v8_release_validation_20261108/config.json')
    p.add_argument('--v7-epoch',default='recovery_v3')
    p.add_argument('--output',default=str(ROOT/'runs/evidence_complement_v8/gates/formal_v1.json'))
    a=p.parse_args();base=ROOT/'runs/evidence_complement_v8'
    proof=ROOT/'reports/evidence_complement_v8/inference_validation_2026_11_08.json'
    validated=read(proof);context=read(a.validated_config)
    if validated['status']!='passed' or validated['new_api_calls']!=0:raise ValueError('Successful offline validation required')
    expected={str(ROOT/k):v for source in (validated['final_sha256'],context['code_sha256'],context['reference_tokenizer_sha256']) for k,v in source.items()}
    for path,value in expected.items():
        if sha(path)!=value:raise ValueError('Changed after final validation: '+path)
    snapshot=base/'inference_config_snapshot_v1.json';save(snapshot,context)
    extra=[Path(__file__),proof,snapshot,ROOT/'configs/evidence_complement_v8_protocol.json',
        base/'prepared/manifest.json',base/'baseline_assets_v2/manifest.json',
        ROOT/'runs/evidence_coverage_v7/recovery_v1/api/provider_identity.json']
    for path in extra:expected[str(path)]=sha(path)
    v7=ROOT/'runs/evidence_coverage_v7'/a.v7_epoch
    gate=dict(approved=False,status='ready_not_executed',budget_restoration_required=True,new_api_calls=0,
        v7_completion=str(v7/'SCIENTIFIC_DONE.json'),v7_status=str(v7/'execution_status.json'),v7_api=str(v7/'api'),
        v7_validity_paths=[str(v7/'api/confirmation'/name) for name in ('confirmation_VALIDITY.json','auxiliary_VALIDITY.json')],
        v7_report_json=str(ROOT/'reports/evidence_coverage_v7'/('confirmation_'+a.v7_epoch)/'results.json'),
        development_assets=str(base/'baseline_assets_v2/development.json'),reserve_assets=str(base/'baseline_assets_v2/confirmation_reserve.json'),
        overlay=str(ROOT/'configs/evidence_complement_v8_inference_v1.json'),prepared=str(base/'prepared'),
        validation_report=str(proof),expected_sha256=expected,planned_physical_call_upper_bound=8512)
    save(Path(a.output),gate)
    print(json.dumps(dict(gate=a.output,sha256=sha(a.output),bound_files=len(expected),status='ready_not_executed',new_api_calls=0)))

if __name__=='__main__':main()
