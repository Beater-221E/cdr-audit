#!/usr/bin/env python3
"""Launch only a technically reviewed, metered local preflight configuration."""
from datetime import datetime, timezone
import argparse
import fcntl
import os
import subprocess
import sys
import run_evidence_coverage_local as local

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--approved-freeze-sha256',required=True)
a=p.parse_args()
local.verify()
actual=local.sha(local.RUN/'local_freeze.json')
if a.approved_freeze_sha256!=actual:raise ValueError('Technical approval refers to another freeze')
if (local.OUTPUT/'HALTED.json').exists():raise ValueError('Preserved local HALT forbids launch')
if not local.read(local.OUTPUT/'PREFLIGHT.json').get('ready'):raise ValueError('Successful real local preflight required')
local.validate(local.OUTPUT,'preflight','development')
with (local.RUN/'launch.lock').open('w') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    previous=local.RUN/'launcher.json'
    if previous.exists():
        pid=local.read(previous).get('pid')
        try:os.kill(pid,0)
        except ProcessLookupError:pass
        else:raise ValueError('Existing launcher process remains alive; inspect before another launch')
    local.write(local.RUN/'ROOT_APPROVED.json',dict(approved=True,freeze_sha256=actual,
        preflight_sha256=local.sha(local.OUTPUT/'PREFLIGHT.json'),approved_by='root_technical_review',
        created_utc=datetime.now(timezone.utc).isoformat(),scope='Fixed local pilot, repeats, 2000-user confirmation and auxiliary report'))
    command=[sys.executable,'-B','-X','faulthandler','scripts/run_evidence_coverage_local_formal.py']
    env={k:v for k,v in os.environ.items() if k not in ('TRITONAI_API_KEY','OPENAI_API_KEY')}
    with (local.RUN/'formal_launcher.log').open('ab') as log:
        child=subprocess.Popen(command,cwd=local.ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
    local.write(previous,dict(pid=child.pid,command=command,model=local.MODEL,freeze_sha256=actual,
        started_utc=datetime.now(timezone.utc).isoformat(),credential_sources_used=[]))
    print('LOCAL V7 DURABLE DRIVER STARTED',child.pid,flush=True)
