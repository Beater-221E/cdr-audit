#!/usr/bin/env python3
"""One-shot isolated restart after verified cross-GPU copy corruption."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback
import urllib.request

import run_cross_domain_memory_use as base
import run_memory_boundary_supplement_v1 as runner

ROOT, ORIGINAL_RUN = runner.ROOT, runner.RUN
P1 = ORIGINAL_RUN / 'p1_reader_replication'
REC = P1 / 'recovery_v2'
EXECUTION = REC / 'execution'
CURRENT = EXECUTION / 'p1_reader_replication'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    saved_run = runner.RUN
    try:
        runner.RUN = ORIGINAL_RUN
        runner.verify_freeze()
    finally:
        runner.RUN = saved_run
    freeze = read(REC / 'RECOVERY_FREEZE.json')
    if sha(ORIGINAL_RUN / 'FREEZE.json') != freeze['original_freeze_sha256']:
        raise RuntimeError('Original freeze changed')
    for mapping in ('files', 'previous_attempt_files'):
        for name, expected in freeze[mapping].items():
            if sha(ROOT / name) != expected:
                raise RuntimeError('Recovery or preserved prior artifact changed: ' + name)
    for name in ('protocol.json', 'FREEZE.json'):
        if (EXECUTION / name).read_bytes() != (ORIGINAL_RUN / name).read_bytes():
            raise RuntimeError('Execution manifest is not an exact original copy')
    return read(REC / 'TECHNICAL_ADDENDUM.json')


def status(stage, **extra):
    base.atomic_json(REC / 'STATUS.json', {'stage': stage, 'updated_utc': base.now(), **extra})


def assert_old_exited():
    if read(P1 / 'recovery_v1/FINISHED.json').get('passed') is not False:
        raise RuntimeError('Previous recovery is not terminal and failed')
    for name in ('STARTED.json', 'SERVER_PROCESS.json'):
        pid = read(P1 / 'recovery_v1' / name)['pid']
        path = Path('/proc') / str(pid) / 'stat'
        if path.exists() and path.read_text().split(') ', 1)[1].split()[0] != 'Z':
            raise RuntimeError('A previous recovery PID is still active; no process is terminated by v2')


def assert_new_execution():
    if any((CURRENT / name).exists() for name in ('run_config.json', 'requests.jsonl', 'analysis.json')):
        raise RuntimeError('New execution already has requests/config/results')
    if list((CURRENT / 'readers').glob('*.json')):
        raise RuntimeError('New execution already has reader records')


def canary(opener, addendum):
    spec = addendum['canary']
    payload = {'model': addendum['expected_server_identity_effective']['model'],
               'temperature': 0, 'stream': False, 'max_tokens': 256,
               'messages': spec['messages']}
    call_id = base.digest({'kind': 'recovery-v2-technical-canary', 'payload': payload})
    base.frozen_json(REC / 'CANARY_REQUEST.json', {
        'payload': payload, 'client_run_id': spec['run_id'], 'client_call_id': call_id,
        'acceptance': spec['acceptance'], 'excluded_from_recommendation_metrics': True})
    request = urllib.request.Request('http://127.0.0.1:18110/v1/chat/completions',
        data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json',
        'X-Experiment-Run': spec['run_id'], 'X-Experiment-Client-Call': call_id})
    started = time.monotonic()
    result = {'passed': False, 'client_run_id': spec['run_id'], 'client_call_id': call_id,
              'started_utc': base.now(), 'automatic_retries': 0}
    try:
        with opener.open(request, timeout=900) as response:
            result['http_status'] = response.status
            result['response'] = json.load(response)
        raw = result['response']
        content = raw['choices'][0]['message']['content']
        result['usage'] = raw.get('usage')
        result['returned_content'] = content
        result['passed'] = isinstance(content, str) and content.strip() == 'OK'
        if not result['passed']:
            raise RuntimeError('Fixed technical canary failed; production is not started')
    except Exception as exc:
        result['error'] = type(exc).__name__ + ': ' + str(exc)
        raise
    finally:
        result['elapsed_seconds'] = time.monotonic() - started
        result['finished_utc'] = base.now()
        base.frozen_json(REC / 'CANARY_RESULT.json', result)


def main():
    REC.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as stack:
        for path in (REC / 'recovery.lock', P1 / 'background.lock', P1 / 'run.lock'):
            handle = stack.enter_context(path.open('a'))
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((REC / name).exists() for name in ('STARTED.json', 'LAUNCH.json', 'FINISHED.json')):
            raise RuntimeError('Recovery v2 is one-shot; refusing an automatic restart')
        addendum = verify()
        assert_old_exited()
        assert_new_execution()
        with socket.socket() as probe:
            probe.settimeout(1)
            if probe.connect_ex(('127.0.0.1', 18110)) == 0:
                raise RuntimeError('Recovery port is occupied; no existing service will be stopped')
        base.frozen_json(REC / 'LAUNCH.json', {'pid': os.getpid(), 'hostname': socket.gethostname(),
            'executable': sys.executable, 'started_utc': base.now(), 'driver_sha256': sha(__file__)})
        base.frozen_json(REC / 'STARTED.json', {'pid': os.getpid(), 'started_utc': base.now(),
            'recovery_freeze_sha256': sha(REC / 'RECOVERY_FREEZE.json')})
        base.atomic_json(P1 / 'ACTIVE_EXECUTION.json', {'kind': 'technical_recovery_v2',
            'status': 'recovery_v2/STATUS.json',
            'reader_status': 'recovery_v2/execution/p1_reader_replication/STATUS.json',
            'results': 'recovery_v2/execution/p1_reader_replication/readers',
            'analysis': 'recovery_v2/execution/p1_reader_replication/analysis.json',
            'terminal_receipt': 'recovery_v2/FINISHED.json',
            'previous_attempts_preserved_and_excluded': True})
        server = None
        saved_read, saved_run = runner.read, runner.RUN
        result = {'passed': False, 'error': None, 'planned_production_calls': 2520,
                  'planned_canary_calls': 1, 'previous_attempts_overwritten': False}
        try:
            status('loading_cpu_staged_server')
            with (REC / 'server.log').open('x') as log:
                server = subprocess.Popen([sys.executable, '-B', '-u',
                    str(ROOT / 'scripts/serve_supplement_mistral_recovery_v2.py')],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            base.frozen_json(REC / 'SERVER_PROCESS.json', {'pid': server.pid, 'owned_by_recovery_pid': os.getpid()})
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            deadline = time.monotonic() + 1200
            while True:
                if server.poll() is not None:
                    raise RuntimeError('Recovery v2 server exited before ready')
                try:
                    with opener.open('http://127.0.0.1:18110/health', timeout=5) as response:
                        health = json.load(response)
                    identity = {'model': health['model'], **{k: health['manifest'][k] for k in
                        ('reference_manifest_sha256', 'server_source_sha256', 'chat_template_sha256')}}
                    if health.get('status') == 'ready':
                        if identity != addendum['expected_server_identity_effective']:
                            raise RuntimeError('Unexpected service identity on recovery port')
                        if health['manifest'].get('host_bridge_sha256') != addendum['host_bridge_sha256']:
                            raise RuntimeError('Unexpected active host bridge')
                        break
                except (OSError, ValueError):
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError('Recovery v2 server did not become ready')
                time.sleep(5)
            verify()
            status('checking_fixed_technical_canary')
            canary(opener, addendum)
            verify()

            def effective_read(path):
                value = saved_read(path)
                if Path(path).resolve() == (EXECUTION / 'protocol.json').resolve():
                    spec = value['experiments']['p1_reader_replication']
                    if spec['expected_server_identity'] != addendum['expected_server_identity_original']:
                        raise RuntimeError('Original identity changed in copied protocol')
                    if spec['server_log'] != addendum['server_log_original']:
                        raise RuntimeError('Original server log path changed in copied protocol')
                    spec['expected_server_identity'] = addendum['expected_server_identity_effective']
                    spec['server_log'] = addendum['server_log_effective']
                return value

            runner.RUN, runner.read = EXECUTION, effective_read
            base.frozen_json(REC / 'EFFECTIVE_RUNTIME.json', {
                'execution_root': str(EXECUTION), 'original_protocol_sha256': sha(ORIGINAL_RUN / 'protocol.json'),
                'copied_protocol_sha256': sha(EXECUTION / 'protocol.json'),
                'recovery_addendum_sha256': sha(REC / 'TECHNICAL_ADDENDUM.json'),
                'expected_server_identity': identity, 'server_log': addendum['server_log_effective'],
                'overlay': 'Only expected_server_identity and server_log; all scientific payloads/parameters are unchanged.',
                'canary_result_sha256': sha(REC / 'CANARY_RESULT.json')})
            status('running_readers', planned=2520, canary_passed=True)
            with (REC / 'reader.log').open('x') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                runner.run('p1_reader_replication')
            status('analyzing_isolated_complete_population')
            with (REC / 'analysis.log').open('x') as log:
                subprocess.run([sys.executable, '-B', str(ROOT / 'scripts/analyze_mistral_recovery_v2.py'),
                    '--experiment', 'p1_reader_replication'], cwd=ROOT, stdout=log,
                    stderr=subprocess.STDOUT, check=True)
            verify()
            base.frozen_json(CURRENT / 'analysis_recovery_provenance.json', {
                'analysis_sha256': sha(CURRENT / 'analysis.json'),
                'recovery_freeze_sha256': sha(REC / 'RECOVERY_FREEZE.json'),
                'effective_runtime_sha256': sha(REC / 'EFFECTIVE_RUNTIME.json'),
                'original_and_previous_attempt_files_unchanged': True,
                'prior_corrupted_attempt_excluded': True, 'technical_canary_excluded': True})
            result['passed'] = True
            result['analysis'] = str(CURRENT / 'analysis.json')
            status('complete', planned=2520, completed=2520)
        except Exception as exc:
            result['error'] = type(exc).__name__ + ': ' + str(exc)
            status('halted_technical_error', error=result['error'])
            traceback.print_exc()
        finally:
            runner.read, runner.RUN = saved_read, saved_run
            if server is not None:
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait(timeout=30)
                result['own_server_exit_code'] = server.returncode
            result['client_records'] = len(list((CURRENT / 'readers').glob('*.json')))
            result['finished_utc'] = base.now()
            base.frozen_json(REC / 'FINISHED.json', result)
        return 0 if result['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
