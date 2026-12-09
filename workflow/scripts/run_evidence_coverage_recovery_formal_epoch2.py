#!/usr/bin/env python3
"""Same formal execution with explicit cache lineage after a technical halt."""
import json
import run_evidence_coverage_recovery_epoch2 as epoch
epoch.configure_namespace()
import run_evidence_coverage_recovery_formal as formal

formal.REPORT=epoch.ROOT/'reports/evidence_coverage_v7/confirmation_recovery_v2'
_execute=formal.execute

def execute(name,command):
    command=['scripts/run_evidence_coverage_recovery_epoch2.py' if x=='scripts/run_evidence_coverage_recovery.py' else x for x in command]
    return _execute(name,command)
formal.execute=execute

def cost_audit():
    read=epoch.previous.read
    def ledger(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    original=ledger(epoch.previous.OLD/'calls.jsonl')
    first=ledger(epoch.SOURCE/'api/calls.jsonl')
    second=ledger(epoch.OUTPUT/'calls.jsonl')
    original_imports={r['call_id'] for r in read(epoch.SOURCE/'imported_writer_provenance.json')}
    second_imports={(r['call_id'],r['attempt']) for r in read(epoch.RECOVERY/'imported_attempt_origins.json')}
    groups,unique=epoch.physical_union(original,first,second,original_imports,second_imports)
    def summary(rows):return dict(physical_attempts=len(rows),usage_unknown_attempts=sum(not r.get('usage_known',False) for r in rows),
        input_tokens_known=sum(r.get('input_tokens') or 0 for r in rows),output_tokens_known=sum(r.get('output_tokens') or 0 for r in rows),
        cost_is_complete=all(r.get('usage_known',False) for r in rows))
    result=dict(status='audited',by_origin_namespace={n:summary(rows) for n,rows in groups},combined_unique_physical=summary(unique),
        unknown_usage_never_treated_as_zero=True,inherited_attempts_counted_only_at_origin=True,
        physical_identity='(origin_run_namespace, call_id, attempt)')
    epoch.previous.v7.write(epoch.RECOVERY/'combined_cost_audit.json',result)
    epoch.previous.v7.write_jsonl(epoch.RECOVERY/'combined_physical_attempts.jsonl',unique)
    epoch.verify_imported_files()
    return result
formal.cost_audit=cost_audit

if __name__=='__main__':
    try:formal.main()
    except BaseException as error:
        formal.status('halted',error_type=type(error).__name__,reason=str(error));raise
