#!/usr/bin/env python3
"""Explicit resume: fresh health gate, then unfinished frozen v7 calls."""
import argparse
import fcntl
import json
import signal
import sys
import run_evidence_coverage_recovery_epoch3 as epoch
epoch.configure_namespace()
import run_evidence_coverage_recovery_formal as formal
import audit_v7_recovery_costs as costs
formal.REPORT=epoch.ROOT/'reports/evidence_coverage_v7/confirmation_recovery_v3'
_execute=formal.execute
def execute(name,command):
    command=['scripts/run_evidence_coverage_recovery_epoch3.py' if x=='scripts/run_evidence_coverage_recovery.py' else x for x in command]
    return _execute(name,command)
formal.execute=execute
def cost_audit():
    result=costs.audit(extra_epoch=epoch.RECOVERY,output=epoch.RECOVERY)
    epoch.lineage.verify_imported_files()
    return result
formal.cost_audit=cost_audit
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm-budget-restored',action='store_true',help='Acknowledge the external budget condition, not new permission.')
    parser.add_argument('--check-ready',action='store_true',help='Verify frozen inputs only; no API calls.')
    args=parser.parse_args()
    if not args.check_ready and not args.confirm_budget_restored:
        parser.error('Use --confirm-budget-restored only after replenishment. No request sent.')
    epoch.previous.verify()
    if args.check_ready:
        print(json.dumps(dict(status='offline_ready',new_api_calls=0,remaining_confirmation_calls=11115)));return
    gate=epoch.previous.read(epoch.RECOVERY/'ROOT_APPROVED.json')
    if not gate.get('approved') or gate.get('overlay_sha256')!=epoch.previous.sha(epoch.RECOVERY/'recovery_overlay.json'):
        raise RuntimeError('Frozen technical review condition mismatch')
    if (epoch.OUTPUT/'HALTED.json').exists():raise RuntimeError('Existing halt preserved; cannot silently retry this epoch')
    with (epoch.RECOVERY/'resume_entry.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,formal.interrupted)
        if (epoch.RECOVERY/'SCIENTIFIC_DONE.json').exists():
            print('Already scientifically completed; no calls repeated');return
        receipt=epoch.RECOVERY/'FRESH_PREFLIGHT_VALIDATED.json'
        if not receipt.exists():
            execute('preflight',[sys.executable,'-B','-X','faulthandler','scripts/run_evidence_coverage_recovery_epoch3.py','preflight','--confirm-budget-restored'])
            fresh=[r for r in costs.ledger(epoch.OUTPUT/'calls.jsonl') if r.get('phase')=='development']
            if len(fresh)!=9 or not all(r['status']=='response_saved' and r['usage_known'] and r.get('reasoning_tokens')==0 for r in fresh):
                raise RuntimeError('Exactly nine fresh healthy technical calls required')
            epoch.previous.validate_completed_stage(epoch.OUTPUT,'preflight')
            epoch.previous.v7.freeze(receipt,dict(valid=True,fresh_physical_calls=9,preflight_sha256=epoch.previous.sha(epoch.OUTPUT/'PREFLIGHT.json'),
                call_ids=[r['call_id'] for r in fresh],provider=epoch.previous.read(epoch.OUTPUT/'provider_identity.json')))
        formal.main()
if __name__=='__main__':
    try:main()
    except BaseException as error:
        if not isinstance(error,SystemExit) or error.code not in (0,2):formal.status('halted',error_type=type(error).__name__,reason=str(error))
        raise
