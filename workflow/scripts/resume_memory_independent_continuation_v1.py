#!/usr/bin/env python3
"""One explicitly authorized infrastructure recovery; no replay of sent calls."""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_memory_independent_continuation_v1 as c

r = c.r
RUN, ROOT, ORIGINAL = c.RUN, c.ROOT, c.ORIGINAL
SCRIPT = Path(__file__).resolve()
RECOVERY = RUN / 'recovery_1'
BASE_VERIFY = r.verify


def verify():
    BASE_VERIFY()
    for name, digest in r.read(RECOVERY / 'FREEZE.json')['files'].items():
        assert r.sha(ROOT / name) == digest, 'Recovery frozen input changed: ' + name


def ledger_check():
    c.original_check()
    attempts = [json.loads(s) for s in (RUN / 'attempts.jsonl').read_text().splitlines()]
    records = [r.read(p) for p in (RUN / 'records').glob('*.json')]
    sent = [r.read(p) for p in (RUN / 'sent').glob('*.json')]
    assert len(attempts) == len(records) == len(sent) == 392
    ids = {x['call_id'] for x in attempts}
    assert len(ids) == 392 and ids == {x['call_id'] for x in records} == {x['call_id'] for x in sent}
    assert all(x['stage'] == 'layout' and x['model'] == r.QWEN for x in attempts)
    assert all(x['physical_record_reconciled'] and not x['execution_unknown'] for x in records)
    assert r.read(RUN / 'stages/layout.result.json')['passed']
    for name in ['mistral_technical', 'mistral_core', 'positive_v2']:
        assert not (RUN / 'stages' / (name + '.result.json')).exists()
        reqs = r.read(RUN / 'stages' / (name + '.json'))
        assert not ids.intersection(x['call_id'] for x in reqs)
    for server in r.MSERVERS:
        path = ROOT / server['log']
        assert not path.exists() or path.stat().st_size == 0, 'Unexpected physical Mistral records: reconcile before recovery'
    return attempts


def resource_check():
    assert socket.gethostname() == 'user-1928703'
    memory = c.gpu_memory()
    assert all(v >= 23500 for v in memory.values()), str(memory)
    for port in [18120, 18122]:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', port))
    for server in r.SERVERS:
        assert r.health(server)[0]['model'] == r.QWEN
    return memory


def prepare():
    c.configure()
    BASE_VERIFY()
    assert not (RECOVERY / 'FREEZE.json').exists()
    assert r.read(RUN / 'STATUS.json')['status'] == 'HALTED'
    ledger_check()
    memory = resource_check()
    manifest = {
        'schema': 'memory-independent-continuation-infrastructure-recovery-1',
        'utc': r.now(),
        'authorization': 'Persistent user authorization to finish all necessary remaining experiments; current status request does not revoke it.',
        'failure': 'New Mistral service creates requests.jsonl only on first request, while the receipt dispatcher stats it before first dispatch.',
        'repair': 'Exclusively create an empty physical request-log file for each newly started owned service before dispatch. Do not fabricate a request or receipt.',
        'original_halted_status': r.read(RUN / 'STATUS.json'),
        'no_mistral_requests_sent_before_recovery': True,
        'completed_layout_calls_preserved': 392,
        'remaining_calls': 1578,
        'remaining_mistral_reader': 1388,
        'remaining_qwen_reader': 190,
        'cumulative_call_cap': 3956,
        'request_payloads_and_ids_unchanged': True,
        'frozen_code_and_protocol_unchanged': True,
        'unchanged': ['users', 'texts', 'models', 'decoding', 'exact-ten parser', 'invalid gates', 'metrics', 'CI families'],
        'automatic_retries': 0,
        'free_MiB': memory,
        'prior_attempts_sha256': r.sha(RUN / 'attempts.jsonl'),
        'prior_servers_manifest_sha256': {str(p.relative_to(ROOT)): r.sha(p)
            for p in RUN.glob('mistral_server_gpu*/server_manifest.json')},
    }
    r.frozen(RECOVERY / 'protocol.json', manifest)
    r.frozen(RECOVERY / 'FREEZE.json', {'created_utc': r.now(), 'files': {
        str(p.relative_to(ROOT)): r.sha(p) for p in [SCRIPT, RECOVERY / 'protocol.json', RUN / 'FREEZE.json']}})
    print(json.dumps({'status': 'RECOVERY_PREPARED', 'remaining_calls': 1578, 'free_MiB': memory}), flush=True)


def start_owned():
    resource_check()
    owned = []
    # The original dispatcher needs an inode and offset before it can send the
    # first call. Empty-file initialization is not a model request or receipt.
    initialized = []
    for server in r.MSERVERS:
        path = ROOT / server['log']
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open('xb'):
                pass
        assert path.stat().st_size == 0
        initialized.append({'path': str(path.relative_to(ROOT)), 'inode': path.stat().st_ino, 'bytes': 0})
    r.frozen(RECOVERY / 'empty_log_initialization.json', {'utc': r.now(), 'files': initialized})
    try:
        for gpu in [0, 1]:
            with (RECOVERY / f'mistral_gpu{gpu}.stdout.log').open('xb') as log:
                owned.append(subprocess.Popen([sys.executable, '-B', '-u', str(c.SCRIPT), '--mistral-server', '--gpu', str(gpu)],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        r.frozen(RECOVERY / 'owned_processes.json', {'utc': r.now(), 'pids': [p.pid for p in owned]})
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            if any(p.poll() is not None for p in owned):
                raise RuntimeError('Owned Mistral service exited during loading')
            try:
                if all(r.health(s)[0]['model'] == r.MISTRAL for s in r.MSERVERS):
                    return owned
            except Exception:
                pass
            time.sleep(5)
        raise TimeoutError('Owned Mistral loading timed out')
    except Exception:
        c.stop_owned(owned)
        raise


def worker():
    c.configure()
    r.verify = verify
    owned = []
    with (RUN / 'WORKFLOW.lock').open('a') as lock, (ORIGINAL / 'WORKFLOW.lock').open('a') as oldlock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(oldlock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            verify()
            attempts = ledger_check()
            r.DISPATCHED.clear()
            r.DISPATCHED['qwen_reader'] = len(attempts)
            assert not r.STOP.is_set()
            r.save(RUN / 'STATUS.json', {'status': 'RECOVERY_LOADING_MISTRAL', 'utc': r.now(), 'remaining_calls': 1578})
            owned = start_owned()
            mt = r.tok_load(r.MISTRAL)
            r.dispatch('mistral_technical', r.read(RUN / 'stages/mistral_technical.json'), r.MSERVERS, mt, technical=True)
            r.dispatch('mistral_core', r.read(RUN / 'stages/mistral_core.json'), r.MSERVERS, mt)
            c.stop_owned(owned)
            owned = []
            c.analyze()
            qt = r.tok_load()
            r.dispatch('positive_v2', r.read(RUN / 'stages/positive_v2.json'), r.SERVERS, qt)
            c.analyze()
            verify()
            assert sum(r.DISPATCHED.values()) == 1970
            r.save(RUN / 'STATUS.json', {'status': 'COMPLETED', 'utc': r.now(), 'automatic_retries': 0,
                'continuation_calls': dict(r.DISPATCHED), 'infrastructure_recovery': 1,
                'original_status_unchanged': 'HALTED'})
        except Exception as exc:
            r.save(RUN / 'STATUS.json', {'status': 'HALTED', 'utc': r.now(), 'error': repr(exc), 'automatic_retries': 0,
                'infrastructure_recovery': 1})
            try:
                c.analyze()
            except Exception as secondary:
                print('Analysis failure:', repr(secondary), flush=True)
            raise
        finally:
            c.stop_owned(owned)


def launch():
    c.configure()
    verify()
    ledger_check()
    resource_check()
    r.audit.exclusive_json(RECOVERY / 'LAUNCH.json', {'status': 'RESERVED', 'utc': r.now()})
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    with (RECOVERY / 'background.log').open('xb') as log:
        child = subprocess.Popen([sys.executable, '-B', '-u', str(SCRIPT), '--worker'], cwd=ROOT, env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    receipt = {'status': 'LAUNCHED', 'pid': child.pid, 'host': socket.gethostname(), 'utc': r.now(),
        'remaining_calls': 1578, 'recovery_freeze_sha256': r.sha(RECOVERY / 'FREEZE.json')}
    r.save(RECOVERY / 'LAUNCH.json', receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for name in ['prepare', 'launch', 'worker']:
        group.add_argument('--' + name, action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.launch:
        launch()
    else:
        worker()
