#!/usr/bin/env python3
"""Durable one-shot supplement job; receipts live on the shared filesystem."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import urllib.request

from run_memory_boundary_supplement_v1 import ROOT, RUN, verify_freeze
import run_cross_domain_memory_use as base


def main(experiment):
    directory = RUN / experiment
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'background.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / 'STARTED.json').exists():
            raise RuntimeError('This experiment already has a launch receipt; do not relaunch automatically')
        verify_freeze()
        base.frozen_json(directory / 'STARTED.json', {'started_utc': base.now(), 'pid': os.getpid(),
                         'experiment': experiment, 'freeze_sha256': base.digest(json.loads((RUN / 'FREEZE.json').read_text()))})
        server = None
        result = {'passed': False, 'error': None, 'model_calls_retried': 0}

        def status(stage, **extra):
            base.atomic_json(directory / 'JOB_STATUS.json', {'stage': stage, 'updated_utc': base.now(), **extra})

        try:
            if experiment == 'p1_reader_replication':
                status('waiting_for_model_download')
                deadline = time.monotonic() + 6 * 3600
                while not (RUN / 'MODEL_DOWNLOAD.json').exists():
                    process = json.loads((RUN / 'model_download.process.json').read_text())
                    cmdline = Path('/proc') / str(process['pid']) / 'cmdline'
                    if not cmdline.exists() or b'fetch_supplement_mistral_v1.py' not in cmdline.read_bytes():
                        raise RuntimeError('Model downloader exited before verification receipt; inspect model_download.log')
                    if time.monotonic() > deadline:
                        raise TimeoutError('Model download exceeded six hours')
                    time.sleep(10)
                status('starting_dedicated_reader')
                with (directory / 'server.log').open('x') as log:
                    server = subprocess.Popen([sys.executable, '-B', '-u', str(ROOT / 'scripts/serve_supplement_mistral_v1.py')],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                base.frozen_json(directory / 'SERVER_PROCESS.json', {'pid': server.pid, 'owner': 'this_supplement_job'})
                deadline = time.monotonic() + 25 * 3600
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                while True:
                    if server.poll() is not None:
                        raise RuntimeError('Dedicated reader exited during initialization; inspect server.log')
                    try:
                        health = json.load(opener.open('http://127.0.0.1:18110/health', timeout=5))
                        if health.get('status') == 'ready' and health.get('model') == 'Mistral-7B-Instruct-v0.3':
                            break
                    except OSError:
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError('Dedicated reader did not become ready')
                    time.sleep(10)
            status('running_readers')
            with (directory / 'reader.log').open('x') as log:
                subprocess.run([sys.executable, '-B', '-u', str(ROOT / 'scripts/run_memory_boundary_supplement_v1.py'),
                    '--experiment', experiment], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            status('analyzing_complete_population')
            with (directory / 'analysis.log').open('x') as log:
                subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/analyze_memory_boundary_supplement_v1.py'),
                    '--experiment', experiment], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            verify_freeze()
            result['passed'] = True
            result['analysis'] = str(directory / 'analysis.json')
            status('complete')
        except Exception as exc:
            result['error'] = type(exc).__name__ + ': ' + str(exc)
            status('halted_technical_error', error=result['error'])
            traceback.print_exc()
        finally:
            # This Popen is owned by this job. No pre-existing service is stopped.
            if server is not None and server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=30)
                result['own_server_exit_code'] = server.returncode
            result['finished_utc'] = base.now()
            base.frozen_json(directory / 'FINISHED.json', result)
        return 0 if result['passed'] else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True, choices=('p1_reader_replication', 'p2_cf_fields'))
    args = parser.parse_args()
    sys.exit(main(args.experiment))
