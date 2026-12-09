#!/usr/bin/env python3
"""Offline origin-aware physical cost audit, including the Hello diagnostic."""
from datetime import datetime,timezone
import json
from pathlib import Path
import run_evidence_coverage_recovery_epoch2 as epoch

def ledger(path):return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]

def audit(extra_epoch=None,output=None):
    base=epoch.BASE
    original=ledger(base/'api_v3/calls.jsonl')
    first=ledger(base/'recovery_v1/api/calls.jsonl')
    second=ledger(base/'recovery_v2/api/calls.jsonl')
    imported1={r['call_id'] for r in epoch.previous.read(base/'recovery_v1/imported_writer_provenance.json')}
    imported2={(r['call_id'],r['attempt']) for r in epoch.previous.read(base/'recovery_v2/imported_attempt_origins.json')}
    groups,unique=epoch.physical_union(original,first,second,imported1,imported2)
    hello=epoch.previous.read(base/'recovery_v2/independent_hello_diagnostic.json')
    hello_row=dict(hello,call_id='independent-hello-diagnostic',attempt=1,stage='technical_diagnostic',phase='diagnostic',
        input_tokens=None,output_tokens=None,reasoning_tokens=None,usage_known=hello.get('usage_known',False))
    groups.append(('recovery_v2/independent_hello',[hello_row]))
    unique.append(dict(hello_row,physical_run_namespace='recovery_v2/independent_hello'))
    if extra_epoch:
        extra_epoch=Path(extra_epoch)
        inherited={(r['call_id'],r['attempt']) for r in epoch.previous.read(extra_epoch/'imported_attempt_origins.json')}
        fresh=[r for r in ledger(extra_epoch/'api/calls.jsonl') if (r['call_id'],r['attempt']) not in inherited]
        namespace=str(extra_epoch.relative_to(base))+'/api'
        groups.append((namespace,fresh));unique.extend(dict(r,physical_run_namespace=namespace) for r in fresh)
    keys=[(r['physical_run_namespace'],r['call_id'],r['attempt']) for r in unique]
    if len(keys)!=len(set(keys)):raise RuntimeError('Duplicate physical attempt origins')
    def summary(rows):return dict(physical_attempts=len(rows),usage_unknown_attempts=sum(not r.get('usage_known',False) for r in rows),
        input_tokens_known=sum(r.get('input_tokens') or 0 for r in rows),output_tokens_known=sum(r.get('output_tokens') or 0 for r in rows),
        reasoning_tokens_known=sum(r.get('reasoning_tokens') or 0 for r in rows),complete_invoice_claim=all(r.get('usage_known',False) for r in rows))
    result=dict(status='offline_audited',created_utc=datetime.now(timezone.utc).isoformat(),
        by_origin_namespace={name:summary(rows) for name,rows in groups},combined_unique_physical=summary(unique),
        by_phase={phase:summary([r for r in unique if r.get('phase')==phase]) for phase in ('confirmation','development','diagnostic')},
        inherited_attempts_counted_once_at_origin=True,unknown_usage_never_zero=True,independent_hello_included=True,
        physical_identity=['origin_run_namespace','call_id','attempt'])
    if output:
        output=Path(output);output.mkdir(parents=True,exist_ok=True)
        epoch.previous.v7.write(output/'combined_cost_audit.json',result)
        epoch.previous.v7.write_jsonl(output/'combined_physical_attempts.jsonl',unique)
    return result

if __name__=='__main__':print(json.dumps(audit(output=epoch.BASE/'recovery_v2'),indent=2))
