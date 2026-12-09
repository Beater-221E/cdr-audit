#!/usr/bin/env python3
"""Durable serial v8 driver, gated on a root-reviewed v7 completion reference.

The gate supplies explicit paths for the active recovery epoch; no old incident
marker is silently removed or ignored. Every subprocess and wait has a heartbeat.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PYTHON=Path('$PROJECT_HOME/.conda/envs/bias/bin/python')


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def alive(pid):
    if not isinstance(pid,int) or pid<=0:return False
    try:os.kill(pid,0);return True
    except ProcessLookupError:return False


class Driver:
    def __init__(self,args):
        self.args=args;self.out=Path(args.output);self.out.mkdir(parents=True,exist_ok=True)
        self.child=None;self.stage='starting';self.gate=read(args.gate)
        self.gate_hash=sha(args.gate)
        if self.gate.get('approved') is not True:raise ValueError('Root-reviewed execution gate required')
        required=('v7_completion','v7_status','v7_api','v7_validity_paths','v7_report_json','development_assets','reserve_assets','expected_sha256')
        if any(key not in self.gate for key in required):raise ValueError('Execution gate is incomplete')
        self.verify_gate()
        signal.signal(signal.SIGTERM,self.stop);signal.signal(signal.SIGINT,self.stop)
    def verify_gate(self):
        if sha(self.args.gate)!=self.gate_hash:raise ValueError('Execution gate changed while driver was active')
        for path,expected in self.gate['expected_sha256'].items():
            if sha(path)!=expected:raise ValueError('Reviewed input/code changed: '+path)
    def state(self,status,**extra):
        write(self.out/'execution_status.json',dict(status=status,stage=self.stage,pid=os.getpid(),
            child_pid=self.child.pid if self.child and self.child.poll() is None else None,
            updated_utc=datetime.now(timezone.utc).isoformat(),updated_unix=time.time(),gate_sha256=sha(self.args.gate),**extra))
    def stop(self,signum,frame):
        if self.child and self.child.poll() is None:
            self.child.terminate()
            try:self.child.wait(timeout=20)
            except subprocess.TimeoutExpired:self.child.kill();self.child.wait()
        self.state('paused_by_signal',signal=signum)
        raise SystemExit(128+signum)
    def wait_for_v7(self):
        self.stage='waiting_for_verified_v7'
        marker=Path(self.gate['v7_completion']);status_path=Path(self.gate['v7_status'])
        while True:
            self.verify_gate()
            if (Path(self.gate['v7_api'])/'HALTED.json').exists():
                raise RuntimeError('Active v7 recovery is halted; root must review a new epoch gate')
            status=read(status_path) if status_path.exists() else {}
            if status.get('status') in ('halted','failed','paused_by_signal'):
                raise RuntimeError('Active v7 recovery is not eligible: '+status['status'])
            if marker.exists() and not alive(status.get('child_pid')):
                done=read(marker)
                if done.get('status') not in ('valid_completed_recovery','valid_completed','complete_valid'):
                    raise ValueError('V7 completion marker is not scientifically valid')
                if done.get('report_sha256') != sha(self.gate['v7_report_json']):
                    raise ValueError('V7 final report hash does not match completion marker')
                for path in self.gate['v7_validity_paths']:
                    validity=read(path)
                    if validity.get('status') not in ('valid_completed','valid_completed_recovery','complete_valid'):
                        raise ValueError('V7 completed-stage validity failed')
                    methods=validity.get('by_method',{})
                    if not methods or any(value['rows']<=0 or value['valid']/value['rows']<.95 for value in methods.values()):
                        raise ValueError('V7 per-method valid response rate below 95%')
                self.state('v7_verified',v7_completion_sha256=sha(marker));return
            self.state('waiting')
            time.sleep(20)
    def command(self,stage,arguments):
        self.verify_gate()
        self.stage=stage
        log=self.out/'logs'/f'{stage}.log';log.parent.mkdir(parents=True,exist_ok=True)
        env=os.environ.copy();env['SSL_CERT_FILE']='/etc/ssl/certs/ca-certificates.crt';env['PYTHONDONTWRITEBYTECODE']='1'
        with log.open('a') as handle:
            self.child=subprocess.Popen([str(PYTHON),'-B',*arguments],cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT)
            self.state('running',log=str(log))
            while self.child.poll() is None:
                time.sleep(20);self.state('running',log=str(log))
            returncode=self.child.returncode
        self.child=None
        if returncode:raise RuntimeError(stage+' failed with exit '+str(returncode)+'; inspect '+str(log))
        self.verify_gate()
        self.state('stage_completed',log=str(log))
    def run(self):
        self.wait_for_v7()
        api=str(self.out/'api')
        overlay=self.gate.get('overlay',str(ROOT/'configs/evidence_complement_v8_inference_v1.json'))
        prepared=self.gate.get('prepared',str(ROOT/'runs/evidence_complement_v8/prepared'))
        freeze=str(self.out/'confirmation_freeze.json')
        baseline=['--prepared',prepared,'--output',api,'--overlay',overlay,'--suite','all']
        for stage,command in [('preflight','preflight'),('development','run')]:
            self.command(stage,['scripts/run_evidence_complement_api.py',command,*baseline,'--phase','development','--assets',self.gate['development_assets']])
        self.command('reserve_freeze',['scripts/report_evidence_complement.py','freeze','--prepared',prepared,'--api',api,
            '--overlay',overlay,'--assets',self.gate['development_assets'],'--output',freeze])
        self.command('confirmation',['scripts/run_evidence_complement_api.py','run',*baseline,'--phase','confirmation',
            '--assets',self.gate['reserve_assets'],'--confirmation-freeze',freeze])
        report=str(self.out/'report')
        self.command('report',['scripts/report_evidence_complement.py','report','--prepared',prepared,'--api',api,
            '--overlay',overlay,'--assets',self.gate['reserve_assets'],'--confirmation-freeze',freeze,'--output',report])
        final=read(Path(report)/'DONE.json')
        if final.get('status')!='complete_valid':raise RuntimeError('Report did not pass scientific validity')
        self.stage='complete'
        self.state('complete_valid')
        write(self.out/'SCIENTIFIC_DONE.json',dict(status='complete_valid',report=str(Path(report)/'index.html'),
            report_sha256=sha(Path(report)/'results.json'),gate_sha256=sha(self.args.gate),
            completed_utc=datetime.now(timezone.utc).isoformat()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gate',required=True)
    parser.add_argument('--output',default=str(ROOT/'runs/evidence_complement_v8/formal_v1'))
    args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    with (out/'.driver.lock').open('w') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        driver=Driver(args)
        try:driver.run()
        except Exception as error:
            driver.state('halted',error_type=type(error).__name__,error=str(error))
            raise


if __name__=='__main__':main()
