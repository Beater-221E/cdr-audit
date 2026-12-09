#!/usr/bin/env python3
"""Durable, validity-gated recovery of the unchanged 2,000-user v7 experiment."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import run_evidence_coverage_recovery as recovery

ROOT,BASE,RECOVERY,OUTPUT=recovery.ROOT,recovery.BASE,recovery.RECOVERY,recovery.OUTPUT
REPORT=ROOT/'reports/evidence_coverage_v7/confirmation_recovery_v1'
CHILD=None
STAGE='initializing'

def status(state,**extra):
    health=recovery.read(OUTPUT/'health.json') if (OUTPUT/'health.json').exists() else None
    recovery.v7.write(RECOVERY/'execution_status.json',dict(status=state,stage=STAGE,pid=os.getpid(),
        child_pid=CHILD.pid if CHILD else None,updated_utc=datetime.now(timezone.utc).isoformat(),
        response_health=health,**extra))

def execute(name,command):
    global CHILD,STAGE
    STAGE=name;recovery.verify()
    log=RECOVERY/'logs'/f'{name}.log';log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('ab') as stream:
        CHILD=subprocess.Popen(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,
            env=dict(os.environ,SSL_CERT_FILE='/etc/ssl/certs/ca-certificates.crt',PYTHONDONTWRITEBYTECODE='1'))
        while CHILD.poll() is None:
            status('running',log=str(log));time.sleep(10)
        code=CHILD.returncode;CHILD=None
    if code:raise RuntimeError(f'{name} exited {code}; see {log}')
    status('running',stage_completed=True)

def cost_audit():
    imported={r['call_id'] for r in recovery.read(RECOVERY/'imported_writer_provenance.json')}
    old=[json.loads(x) for x in (recovery.OLD/'calls.jsonl').read_text().splitlines() if x.strip()]
    new=[json.loads(x) for x in (OUTPUT/'calls.jsonl').read_text().splitlines() if x.strip()]
    fresh=[r for r in new if r['call_id'] not in imported]
    unique=[dict(r,physical_run_namespace='api_v3') for r in old]+[dict(r,physical_run_namespace='recovery_v1/api') for r in fresh]
    def summary(rows):
        return dict(physical_attempts=len(rows),usage_unknown_attempts=sum(not r.get('usage_known',False) for r in rows),
            input_tokens_known=sum(r.get('input_tokens') or 0 for r in rows),
            output_tokens_known=sum(r.get('output_tokens') or 0 for r in rows),
            cost_is_complete=all(r.get('usage_known',False) for r in rows))
    result=dict(status='audited',original_all=summary(old),original_confirmation=summary([r for r in old if r['phase']=='confirmation']),
        recovery_new_physical=summary(fresh),combined_unique_physical=summary(unique),
        reused_successful_writer_calls=len(imported),unknown_usage_never_treated_as_zero=True,
        physical_identity='(run_namespace, call_id, attempt); explicitly imported writer attempts counted only in original namespace')
    recovery.v7.write(RECOVERY/'combined_cost_audit.json',result)
    recovery.v7.write_jsonl(RECOVERY/'combined_physical_attempts.jsonl',unique)
    return result

def interrupted(signum,frame):
    if CHILD and CHILD.poll() is None:CHILD.terminate()
    status('halted',reason='signal',signal=signum);raise SystemExit(128+signum)

def main():
    global STAGE
    recovery.configure_ca();recovery.verify()
    gate=recovery.read(RECOVERY/'ROOT_APPROVED.json')
    if not gate.get('approved') or gate.get('overlay_sha256')!=recovery.sha(RECOVERY/'recovery_overlay.json'):
        raise RuntimeError('Matching root approval required')
    if not recovery.read(OUTPUT/'PREFLIGHT.json').get('ready'):raise RuntimeError('Fresh technical preflight missing')
    with (RECOVERY/'execution.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupted)
        for command in ('confirmation','auxiliary'):
            execute(command,[sys.executable,'-B','-X','faulthandler','scripts/run_evidence_coverage_recovery.py',command])
        execute('report',[sys.executable,'-B','-X','faulthandler','scripts/report_evidence_coverage.py',
            '--requests',str(BASE/'prepared/confirmation_v3/requests.json'),
            '--predictions',str(OUTPUT/'confirmation/predictions.jsonl'),
            '--scores',str(BASE/'scored/confirmation_pool/scores.json'),
            '--plan',str(ROOT/'reports/evidence_coverage_v7/power_v3/sample_size_plan.json'),
            '--checkpoint',str(BASE/'backend/cf.npz'),'--protocol',str(recovery.PROTOCOL),
            '--calls',str(OUTPUT/'calls.jsonl'),'--call-results',str(OUTPUT/'call_results.jsonl'),
            '--auxiliary-provenance',str(BASE/'auxiliary_v3/provenance.json'),'--output',str(REPORT)])
        recovery.validate_completed_stage(OUTPUT,'confirmation');recovery.validate_completed_stage(OUTPUT,'auxiliary')
        costs=cost_audit();recovery.verify();STAGE='completed'
        recovery.v7.freeze(RECOVERY/'SCIENTIFIC_DONE.json',dict(status='valid_completed_recovery',selected_users=2000,
            finished_utc=datetime.now(timezone.utc).isoformat(),report=str(REPORT/'index.html'),
            overlay_sha256=recovery.sha(RECOVERY/'recovery_overlay.json'),
            report_sha256=recovery.sha(REPORT/'results.json'),combined_cost=costs,
            original_invalid_results_unchanged=True))
        status('completed',report=str(REPORT/'index.html'))

if __name__=='__main__':
    try:main()
    except BaseException as error:
        status('halted',error_type=type(error).__name__,reason=str(error));raise
