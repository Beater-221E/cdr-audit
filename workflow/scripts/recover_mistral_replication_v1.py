#!/usr/bin/env python3
"""One-shot, owned-process-only recovery of the zero-call Mistral replication."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import urllib.request

import run_cross_domain_memory_use as base
import run_memory_boundary_supplement_v1 as runner

ROOT, RUN = runner.ROOT, runner.RUN
P1 = RUN / 'p1_reader_replication'
REC = P1 / 'recovery_v1'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    runner.verify_freeze()
    freeze = read(REC / 'RECOVERY_FREEZE.json')
    if sha(RUN / 'FREEZE.json') != freeze['original_freeze_sha256']:
        raise RuntimeError('Original freeze changed')
    for name, expected in freeze['files'].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError('Recovery code changed: ' + name)
    return read(REC / 'TECHNICAL_ADDENDUM.json')


def assert_zero_requests():
    for path in (P1 / 'requests.jsonl', P1 / 'server/requests.jsonl'):
        if path.exists() and path.stat().st_size:
            raise RuntimeError('P1 requests already exist; automatic zero-call recovery is prohibited')
    if list((P1 / 'readers').glob('*.json')) or (P1 / 'run_config.json').exists() or (P1 / 'analysis.json').exists():
        raise RuntimeError('P1 results/config already exist; reconcile instead of repeating')


def proc(pid):
    path = Path('/proc') / str(pid)
    if not path.exists():
        return None
    command = (path / 'cmdline').read_bytes().split(b'\0')
    stat = (path / 'stat').read_text().split(') ', 1)[1].split()
    return {'pid': pid, 'argv': [v.decode() for v in command if v], 'ppid': int(stat[1]),
            'start_ticks': int(stat[19]), 'state': stat[0]}


def status(stage, **extra):
    base.atomic_json(REC / 'STATUS.json', {'stage': stage, 'updated_utc': base.now(), **extra})


def stop_owned_waiter():
    server_pid = read(P1 / 'SERVER_PROCESS.json')['pid']
    supervisor_pid = read(P1 / 'LAUNCH.json')['pid']
    server = proc(server_pid)
    supervisor = proc(supervisor_pid)
    if server is not None and server['state'] != 'Z':
        expected = str(ROOT / 'scripts/serve_supplement_mistral_v1.py')
        if expected not in server['argv'] or server['ppid'] != supervisor_pid:
            raise RuntimeError('Cannot establish ownership of waiting server')
        if supervisor is None or str(ROOT / 'scripts/background_memory_boundary_supplement_v1.py') not in supervisor['argv']:
            raise RuntimeError('Cannot establish ownership of original supervisor')
        assert_zero_requests()
        base.frozen_json(REC / 'OLD_PROCESS_OWNERSHIP.json', {'server': server, 'supervisor': supervisor,
                         'checked_utc': base.now(), 'requests_before_stop': 0})
        # Recheck the OS start tick immediately before signalling this exact PID.
        checked = proc(server_pid)
        if checked is None or any(checked[k] != server[k] for k in ('pid', 'argv', 'ppid', 'start_ticks')):
            raise RuntimeError('Process identity changed before signal')
        os.kill(server_pid, signal.SIGTERM)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        a, b = proc(server_pid), proc(supervisor_pid)
        if (a is None or a['state'] == 'Z') and (b is None or b['state'] == 'Z'):
            if not (P1 / 'FINISHED.json').exists():
                raise RuntimeError('Original supervisor exited without a terminal receipt')
            base.frozen_json(REC / 'ORIGINAL_TERMINAL_RECEIPT.json', read(P1 / 'FINISHED.json'))
            return
        time.sleep(2)
    raise TimeoutError('Original supervisor has not exited; no second execution is started')


def main():
    REC.mkdir(parents=True, exist_ok=True)
    with (REC / 'recovery.lock').open('a') as own_lock:
        fcntl.flock(own_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (REC / 'STARTED.json').exists():
            raise RuntimeError('Recovery already started; do not restart automatically')
        addendum = verify()
        assert_zero_requests()
        base.frozen_json(REC / 'STARTED.json', {'pid': os.getpid(), 'started_utc': base.now(),
            'recovery_freeze_sha256': sha(REC / 'RECOVERY_FREEZE.json')})
        base.atomic_json(P1 / 'ACTIVE_EXECUTION.json', {'kind': 'technical_recovery_v1',
            'status': 'recovery_v1/STATUS.json', 'terminal_receipt': 'recovery_v1/FINISHED.json',
            'original_receipts_preserved': True})
        server = None
        result = {'passed': False, 'error': None, 'model_requests_retried': 0}
        try:
            status('stopping_verified_zero_call_waiter')
            stop_owned_waiter()
            with (P1 / 'background.lock').open('a') as background_lock:
                fcntl.flock(background_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                assert_zero_requests()
                # The native reader loop acquires P1/run.lock for the complete inference stage.
                with (P1 / 'run.lock').open('a') as check_lock:
                    fcntl.flock(check_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                verify()
                status('loading_recovery_server')
                with (REC / 'server.log').open('x') as log:
                    server = subprocess.Popen([sys.executable, '-B', '-u', str(ROOT / 'scripts/serve_supplement_mistral_recovery_v1.py')],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                base.frozen_json(REC / 'SERVER_PROCESS.json', {'pid': server.pid, 'owned_by_recovery_pid': os.getpid()})
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                deadline = time.monotonic() + 1200
                while True:
                    if server.poll() is not None:
                        raise RuntimeError('Recovery server exited before ready; inspect recovery server.log')
                    try:
                        h = json.load(opener.open('http://127.0.0.1:18110/health', timeout=5))
                        identity = {'model': h['model'], **{k: h['manifest'][k] for k in
                            ('reference_manifest_sha256', 'server_source_sha256', 'chat_template_sha256')}}
                        if h.get('status') == 'ready':
                            if identity != addendum['expected_server_identity_effective']:
                                raise RuntimeError('Unexpected service on recovery port')
                            break
                    except (OSError, ValueError):
                        pass
                    if time.monotonic() > deadline:
                        raise TimeoutError('Recovery server did not become ready')
                    time.sleep(5)
                verify()
                original_read = runner.read

                def effective_read(path):
                    value = original_read(path)
                    if Path(path).resolve() == (RUN / 'protocol.json').resolve():
                        original_identity = value['experiments']['p1_reader_replication']['expected_server_identity']
                        if original_identity != addendum['expected_server_identity_original']:
                            raise RuntimeError('Original protocol identity changed')
                        value['experiments']['p1_reader_replication']['expected_server_identity'] = addendum['expected_server_identity_effective']
                    return value

                runner.read = effective_read
                base.frozen_json(REC / 'EFFECTIVE_RUNTIME.json', {
                    'original_protocol_sha256': sha(RUN / 'protocol.json'),
                    'recovery_addendum_sha256': sha(REC / 'TECHNICAL_ADDENDUM.json'),
                    'recovery_driver_sha256': sha(__file__), 'expected_server_identity': identity,
                    'overlay': 'Expected server_source_sha256 only; no scientific input or parameter change.'})
                status('running_readers')
                with (REC / 'reader.log').open('x') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    runner.run('p1_reader_replication')
                status('analyzing_complete_population')
                with (REC / 'analysis.log').open('x') as log:
                    subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/analyze_memory_boundary_supplement_v1.py'),
                        '--experiment', 'p1_reader_replication'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                verify()
                base.frozen_json(P1 / 'analysis_recovery_provenance.json', {
                    'analysis_sha256': sha(P1 / 'analysis.json'), 'recovery_freeze_sha256': sha(REC / 'RECOVERY_FREEZE.json'),
                    'effective_runtime_sha256': sha(REC / 'EFFECTIVE_RUNTIME.json'), 'original_files_unchanged': True})
                result['passed'] = True
                result['analysis'] = str(P1 / 'analysis.json')
                status('complete')
        except Exception as exc:
            result['error'] = type(exc).__name__ + ': ' + str(exc)
            status('halted_technical_error', error=result['error'])
            traceback.print_exc()
        finally:
            if server is not None and server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait(timeout=30)
                result['own_server_exit_code'] = server.returncode
            result['finished_utc'] = base.now()
            base.frozen_json(REC / 'FINISHED.json', result)
        return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
