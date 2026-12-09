#!/usr/bin/env python3
"""Durable local development, confirmation, auxiliary and verified reporting."""
from __future__ import annotations
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import run_evidence_coverage_local as local
CHILD=None
STAGE='initializing'

def status(state,**extra):
    local.write(local.RUN/'execution_status.json',dict(status=state,stage=STAGE,pid=os.getpid(),
        child_pid=CHILD.pid if CHILD else None,updated_utc=datetime.now(timezone.utc).isoformat(),
        model=local.MODEL,independent_local_replication=True,**extra))

def execute(stage,command):
    global CHILD,STAGE
    STAGE=stage;local.verify()
    log=local.RUN/'logs'/f'{stage}.log';log.parent.mkdir(parents=True,exist_ok=True)
    with log.open('ab') as stream:
        env={k:v for k,v in os.environ.items() if k not in ('TRITONAI_API_KEY','OPENAI_API_KEY')}
        env['PYTHONDONTWRITEBYTECODE']='1'
        CHILD=subprocess.Popen(command,cwd=local.ROOT,stdout=stream,stderr=subprocess.STDOUT,env=env)
        while CHILD.poll() is None:status('running',log=str(log));time.sleep(10)
        code=CHILD.returncode;CHILD=None
    if code:raise RuntimeError(f'{stage} exited {code}; see {log}')
    status('running',stage_completed=True)

def costs():
    rows=[json.loads(s) for s in (local.OUTPUT/'calls.jsonl').read_text().splitlines() if s.strip()]
    ids=[(r['call_id'],r['attempt']) for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError('Duplicate physical local calls')
    def summary(group):
        return dict(physical_attempts=len(group),unknown_usage_attempts=sum(not r.get('usage_known',False) for r in group),
            input_tokens_known=sum(r.get('input_tokens') or 0 for r in group),
            output_tokens_known=sum(r.get('output_tokens') or 0 for r in group),
            cost_complete=all(r.get('usage_known',False) for r in group))
    result=dict(namespace='local_qwen7b_v1/api',all_physical=summary(rows),
        development=summary([r for r in rows if r['phase']=='development']),
        confirmation=summary([r for r in rows if r['phase']=='confirmation']),
        hosted_generations_imported=0,unknown_usage_is_not_zero=True,gpu_compute_is_not_zero_cost=True)
    local.write(local.RUN/'cost_audit.json',result);return result

def interrupted(signum,frame):
    if CHILD and CHILD.poll() is None:CHILD.terminate()
    status('halted',reason='signal',signal=signum);raise SystemExit(128+signum)

def main():
    global STAGE
    local.verify();gate=local.read(local.RUN/'ROOT_APPROVED.json')
    if not gate.get('approved') or gate.get('freeze_sha256')!=local.sha(local.RUN/'local_freeze.json'):
        raise ValueError('Matching root technical review is required')
    if not local.read(local.OUTPUT/'PREFLIGHT.json').get('ready'):raise ValueError('Fresh local nine-call preflight required')
    with (local.RUN/'execution.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupted)
        for stage in ('pilot','repeats','confirmation','auxiliary'):
            execute(stage,[sys.executable,'-B','scripts/run_evidence_coverage_local.py',stage])
        execute('report',[sys.executable,'-B','scripts/report_evidence_coverage_local.py'])
        for stage in ('pilot','repeats'):local.validate(local.OUTPUT,stage,'development')
        for stage in ('confirmation','auxiliary'):local.validate(local.OUTPUT,stage,'confirmation')
        audit=costs();local.verify()
        report=local.ROOT/'reports/evidence_coverage_v7/local_qwen7b_v1'
        local.freeze(local.RUN/'SCIENTIFIC_DONE.json',dict(status='valid_completed_independent_local_replication',
            selected_users=2000,model=local.MODEL,finished_utc=datetime.now(timezone.utc).isoformat(),
            freeze_sha256=local.sha(local.RUN/'local_freeze.json'),report_sha256=local.sha(report/'results.json'),
            report=str(report/'index.html'),cost_audit=audit,hosted_results_pooled=False))
        STAGE='completed';status('completed',report=str(report/'index.html'))

if __name__=='__main__':
    try:main()
    except BaseException as error:status('halted',error_type=type(error).__name__,reason=str(error));raise
