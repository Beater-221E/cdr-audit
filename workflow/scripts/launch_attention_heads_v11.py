#!/usr/bin/env python3
"""Detach v11 inference and complete-result analysis using the inherited GPU environment."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
RUN = ROOT/'runs/attention_heads_v11/pilot_v1'
JOB, LOCK, LOG = (RUN/n for n in ('job.json','job.lock','job.log'))
INFERENCE = ROOT/'scripts/run_attention_heads_v11.py'
ANALYSIS = ROOT/'scripts/analyze_attention_heads_v11.py'

def now():
    return datetime.now(timezone.utc).isoformat()

def read_job():
    return json.loads(JOB.read_text()) if JOB.exists() else {}

def write_job(data):
    temporary = JOB.with_name(f'.job.{os.getpid()}.tmp')
    with temporary.open('w') as handle:
        json.dump(dict(data,updated_utc=now()),handle,indent=2,allow_nan=False)
        handle.write('\n');handle.flush();os.fsync(handle.fileno())
    os.replace(temporary,JOB)

def event(data):
    with (RUN/'job_events.jsonl').open('a') as handle:
        handle.write(json.dumps(dict(data,time_utc=now()),allow_nan=False)+'\n')
        handle.flush();os.fsync(handle.fileno())

def process_matches(pid,script,worker=False):
    if not isinstance(pid,int) or pid<=0:return False
    try:args=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError,ProcessLookupError,PermissionError):return False
    return os.fsencode(str(script)) in args and (not worker or b'--worker' in args)

def acquire_lock(inherited_fd=None):
    handle=LOCK.open('a+') if inherited_fd is None else os.fdopen(inherited_fd,'a+',closefd=True)
    if inherited_fd is not None:
        a,b=os.fstat(handle.fileno()),LOCK.stat()
        if (a.st_dev,a.st_ino)!=(b.st_dev,b.st_ino):
            handle.close();raise RuntimeError('Inherited descriptor is not the job lock')
    try:fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:handle.close();return None
    return handle

def worker(inherited_fd):
    lock=acquire_lock(inherited_fd)
    if lock is None:
        print(json.dumps({'status':'duplicate_worker_declined'}),flush=True);return 75
    # Close only: explicit LOCK_UN would also release an orphan child's lock.
    with lock:
        old=read_job()
        state=dict(schema='attention-heads-v11-job-v1',pid=os.getpid(),host=socket.gethostname(),
            launcher_pid=old.get('launcher_pid'),script=str(SCRIPT),log=str(LOG),
            started_utc=old.get('started_utc',now()),worker_started_utc=now(),
            status='running',phase='inference',inference_returncode=None,analysis_returncode=None,
            active_child_pid=None,active_child_script=None,
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
        commands=[('inference',[sys.executable,'-u','-B',str(INFERENCE)]),
                  ('analysis',[sys.executable,'-u','-B',str(ANALYSIS),'--require-complete'])]
        state['commands']=dict(commands);write_job(state)
        event(dict(status='worker_started',pid=os.getpid()));stage='inference'
        try:
            for stage,command in commands:
                state.update(phase=stage,status='running');write_job(state)
                child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,
                    pass_fds=(lock.fileno(),))
                state.update(active_child_pid=child.pid,active_child_script=command[3])
                state[stage+'_pid']=child.pid;write_job(state)
                event(dict(status=stage+'_started',pid=child.pid,worker_pid=os.getpid()))
                code=child.wait();state[stage+'_returncode']=code
                state.update(active_child_pid=None,active_child_script=None)
                event(dict(status=stage+'_exited',pid=child.pid,returncode=code))
                if code:
                    state.update(status=stage+'_failed',phase=stage+'_failed',finished_utc=now())
                    write_job(state);print(json.dumps(state),flush=True)
                    return code if code>0 else 1
            state.update(status='completed',phase='completed',finished_utc=now())
            write_job(state);event(dict(status='completed',pid=os.getpid()))
            print(json.dumps(state),flush=True);return 0
        except Exception as exc:
            state.update(status=stage+'_failed',phase=stage+'_failed',finished_utc=now(),
                error_type=type(exc).__name__,error=str(exc))
            write_job(state);event(dict(status=stage+'_failed',error=str(exc)))
            traceback.print_exc();return 1

def launch():
    RUN.mkdir(parents=True,exist_ok=True)
    for path in (INFERENCE,ANALYSIS):
        if not path.is_file():raise FileNotFoundError(f'Missing experiment program: {path}')
    current=read_job()
    if current.get('status')=='completed':
        print(json.dumps(dict(status='already_completed',job=str(JOB))),flush=True);return 0
    if current.get('host',socket.gethostname())!=socket.gethostname() and current.get('status') in ('launching','running'):
        raise RuntimeError('Active job belongs to another host; inspect that host before relaunching')
    child_script=current.get('active_child_script')
    if process_matches(current.get('pid'),SCRIPT,worker=True) or (child_script and process_matches(current.get('active_child_pid'),Path(child_script))):
        print(json.dumps(dict(status='already_running',pid=current.get('pid'),
            active_child_pid=current.get('active_child_pid'),job=str(JOB))),flush=True);return 0
    lock=acquire_lock()
    if lock is None:
        print(json.dumps(dict(status='already_running_lock_held',job=str(JOB))),flush=True);return 0
    # Transfer this same locked descriptor without a gap before worker startup.
    with lock:
        state=dict(schema='attention-heads-v11-job-v1',status='launching',phase='launching',
            pid=None,launcher_pid=os.getpid(),host=socket.gethostname(),script=str(SCRIPT),
            started_utc=now(),inference_returncode=None,analysis_returncode=None,log=str(LOG),
            cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
        write_job(state)
        try:
            with LOG.open('ab',buffering=0) as output:
                process=subprocess.Popen([sys.executable,'-u','-B',str(SCRIPT),'--worker','--lock-fd',str(lock.fileno())],
                    cwd=ROOT,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,
                    start_new_session=True,close_fds=True,pass_fds=(lock.fileno(),))
        except Exception as exc:
            write_job(dict(state,status='launch_failed',phase='launch_failed',
                error_type=type(exc).__name__,error=str(exc),finished_utc=now()));raise
        event(dict(status='detached_worker_spawned',pid=process.pid,launcher_pid=os.getpid()))
        print(json.dumps(dict(status='started',pid=process.pid,job=str(JOB),log=str(LOG))),flush=True)
    return 0

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--status',action='store_true',help='Print job.json without starting processes')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--lock-fd',type=int,help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args.status:print(json.dumps(read_job(),indent=2),flush=True);return 0
    if args.worker:RUN.mkdir(parents=True,exist_ok=True);return worker(args.lock_fd)
    if args.lock_fd is not None:parser.error('--lock-fd requires --worker')
    return launch()

if __name__=='__main__':sys.exit(main())
