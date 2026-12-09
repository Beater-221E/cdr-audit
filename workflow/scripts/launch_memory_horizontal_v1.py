#!/usr/bin/env python3
"""Background supervisor for data readiness, both experiments and final audit."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import run_cross_domain_memory_use as base
from run_memory_horizontal_v1 import ROOT, RUN, read, sha, verify

REMOTE = '/home/user/agent4rec'
PYTHON = '/home/user/.conda/envs/bias/bin/python'


def remote(pod, script, *args):
    command = ['kubectl', 'exec', pod, '--', PYTHON, '-u', REMOTE + '/scripts/' + script, *args]
    subprocess.run(command, check=True)


def alt_writer(protocol):
    remote(protocol['mistral_writer']['pod'], 'execute_horizontal_writer_service_v1.py')
    remote(protocol['qwen']['pod'], 'run_memory_horizontal_v1.py',
           '--experiment', 'alt_writer', '--stage', 'reader')
    return 'alt_writer'


def new_domain(protocol):
    done = RUN / 'new_domain/DATA_FINISHED.json'
    deadline = time.monotonic() + 24 * 3600
    while not done.exists():
        if time.monotonic() >= deadline:
            raise TimeoutError('New domain data readiness exceeded 24 hours; no automatic replacement')
        time.sleep(15)
    # DATA_FINISHED is an exclusive, small file from the data preparer. Give
    # its initial write a bounded chance to finish; never retry a model call.
    for attempt in range(6):
        try:
            receipt = read(done)
            break
        except json.JSONDecodeError:
            if attempt == 5:
                raise
            time.sleep(1)
    if receipt.get('passed') is not True:
        raise RuntimeError('New domain data preparation failed: ' + str(receipt.get('error')))
    prepared = RUN / 'new_domain/prepared/confirmation.json'
    if sha(prepared) != receipt['prepared_sha256']:
        raise RuntimeError('Prepared data/receipt mismatch')
    rows = base.prepare_rows(prepared)
    if not 0 < len(rows) <= 840 or len(rows) != receipt['n_users']:
        raise RuntimeError('New domain cohort count mismatch')
    files = [prepared, done, RUN / 'new_domain/DATA_SELECTION_PLAN.json']
    # Freeze all immutable data-selection/preparation provenance, without
    # repeatedly hashing raw multi-GB downloads at every model request stage.
    for path in sorted((RUN / 'new_domain').rglob('*.json')):
        if path in files or path.name in ('DATA_STATUS.json', 'INPUT_FREEZE.json'):
            continue
        if any(part in ('writer', 'reader') for part in path.relative_to(RUN / 'new_domain').parts):
            continue
        files.append(path)
    base.frozen_json(RUN / 'new_domain/INPUT_FREEZE.json', {
        'created_utc': base.now(), 'n_users': len(rows),
        'by_target_domain': receipt['by_target_domain'],
        'files': {str(p.relative_to(ROOT)): sha(p) for p in files}})
    for stage in ('writer', 'reader'):
        remote(protocol['qwen']['pod'], 'run_memory_horizontal_v1.py',
               '--experiment', 'new_domain', '--stage', stage)
    return 'new_domain'


def main():
    protocol = verify()
    with (RUN / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (RUN / 'STARTED.json').exists():
            raise RuntimeError('Horizontal supervisor already started; do not duplicate launch')
        base.frozen_json(RUN / 'STARTED.json', {'pid': os.getpid(), 'started_utc': base.now(),
                         'freeze_sha256': sha(RUN / 'FREEZE.json'), 'automatic_retries': 0})
        status = {'stage': 'running', 'experiments_completed': [], 'errors': {}, 'updated_utc': base.now()}
        base.atomic_json(RUN / 'STATUS.json', status)
        # The services differ; each Qwen stage obtains the shared service lock.
        # A failure in one branch does not cancel independent authorized work.
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            pending = {pool.submit(alt_writer, protocol): 'alt_writer',
                       pool.submit(new_domain, protocol): 'new_domain'}
            for future in concurrent.futures.as_completed(pending):
                name = pending[future]
                try:
                    future.result()
                    status['experiments_completed'].append(name)
                except Exception as exc:
                    status['errors'][name] = type(exc).__name__ + ': ' + str(exc)
                status['updated_utc'] = base.now()
                base.atomic_json(RUN / 'STATUS.json', status)
        passed = not status['errors'] and len(status['experiments_completed']) == 2
        if passed:
            try:
                subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/analyze_memory_horizontal_v1.py')],
                               cwd=ROOT, check=True)
                verify()
                status['stage'] = 'all_experiments_and_analysis_complete'
            except Exception as exc:
                passed = False
                status['errors']['analysis'] = type(exc).__name__ + ': ' + str(exc)
                status['stage'] = 'experiments_complete_analysis_failed'
        else:
            status['stage'] = 'partial_completion_technical_failure'
        status['updated_utc'] = base.now()
        base.atomic_json(RUN / 'STATUS.json', status)
        base.frozen_json(RUN / 'FINISHED.json', {'passed': passed, **status})
        if not passed:
            raise RuntimeError('Horizontal experiment/audit not fully complete; see preserved STATUS and logs')


if __name__ == '__main__':
    main()
