#!/usr/bin/env python3
"""Durable local v8 driver, independent of v7 on a separately allocated pod."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import fcntl
from pathlib import Path
import signal
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_evidence_complement_formal as original
from run_evidence_complement_local import LOCAL_ROOT
read, sha, write, ROOT = original.read, original.sha, original.write, original.ROOT


class Driver(original.Driver):
    def __init__(self, args):
        self.args, self.out = args, Path(args.output)
        if self.out.resolve() != LOCAL_ROOT.resolve():
            raise ValueError('Local driver output must be the distinct local namespace')
        self.out.mkdir(parents=True, exist_ok=True)
        self.child, self.stage = None, 'starting'
        self.gate, self.gate_hash = read(args.gate), sha(args.gate)
        if self.gate.get('approved') is not True or self.gate.get('backend') != 'local_qwen25_7b':
            raise ValueError('Root-reviewed local execution gate required')
        required = ('overlay', 'prepared', 'provider_reference', 'model_manifest',
                    'development_assets', 'reserve_assets', 'expected_sha256')
        if any(key not in self.gate for key in required):
            raise ValueError('Local gate incomplete')
        self.verify_gate()
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)

    def run(self):
        api=str(self.out/'api')
        overlay=self.gate.get('overlay',str(ROOT/'configs/evidence_complement_v8_inference_v1.json'))
        prepared=self.gate.get('prepared',str(ROOT/'runs/evidence_complement_v8/prepared'))
        freeze=str(self.out/'confirmation_freeze.json')
        baseline=['--prepared',prepared,'--output',api,'--overlay',overlay,'--suite','all',
            '--provider-reference',self.gate['provider_reference'],'--model-manifest',self.gate['model_manifest'],
            '--gate',self.args.gate]
        for stage,command in [('preflight','preflight'),('development','run')]:
            self.command(stage,['scripts/run_evidence_complement_local.py',command,*baseline,'--phase','development','--assets',self.gate['development_assets']])
        self.command('reserve_freeze',['scripts/report_evidence_complement_local.py','freeze','--prepared',prepared,'--api',api,
            '--overlay',overlay,'--assets',self.gate['development_assets'],'--output',freeze])
        self.command('confirmation',['scripts/run_evidence_complement_local.py','run',*baseline,'--phase','confirmation',
            '--assets',self.gate['reserve_assets'],'--confirmation-freeze',freeze])
        report=str(self.out/'report')
        self.command('report',['scripts/report_evidence_complement_local.py','report','--prepared',prepared,'--api',api,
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
    parser.add_argument('--output',default=str(LOCAL_ROOT))
    args=parser.parse_args();out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    with (out/'.driver.lock').open('w') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        driver=Driver(args)
        try:driver.run()
        except Exception as error:
            driver.state('halted',error_type=type(error).__name__,error=str(error))
            raise


if __name__=='__main__':main()
