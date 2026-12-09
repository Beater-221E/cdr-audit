#!/usr/bin/env python3
"""Receipt-driven technical recovery; every scientific runner stays frozen."""
import argparse
import ctypes
import fcntl
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import threading
import time

import run_cross_domain_memory_use as base
from run_memory_boundary_supplement_v1 import AuditedClient
import run_memory_horizontal_v1 as h

ROOT, RUN = h.ROOT, h.RUN
REC = RUN / 'execution_recovery_v1'
REMOTE = '/home/user/agent4rec'
PYTHON = '/home/user/.conda/envs/bias/bin/python'


def pidfd_open(pid):
    if hasattr(os, 'pidfd_open'):
        return os.pidfd_open(pid)
    # This environment's Python was built against libc without pidfd symbols.
    # Both supported Linux architectures assign 434 to pidfd_open.
    if sys.platform != 'linux' or platform.machine() not in ('x86_64', 'aarch64'):
        raise RuntimeError('No supported pidfd interface; do not adopt service')
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.syscall(ctypes.c_long(434), ctypes.c_int(pid), ctypes.c_uint(0))
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


def pidfd_signal(fd, sig):
    if hasattr(signal, 'pidfd_send_signal'):
        return signal.pidfd_send_signal(fd, sig)
    if sys.platform != 'linux' or platform.machine() not in ('x86_64', 'aarch64'):
        raise RuntimeError('No supported pidfd signal interface')
    libc = ctypes.CDLL(None, use_errno=True)
    rc = libc.syscall(ctypes.c_long(424), ctypes.c_int(fd), ctypes.c_int(sig),
                      ctypes.c_void_p(0), ctypes.c_uint(0))
    if rc < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))


def verify():
    protocol = h.verify()
    freeze = h.read(REC / 'FREEZE.json')
    for name, expected in freeze['files'].items():
        if h.sha(ROOT / name) != expected:
            raise RuntimeError('Recovery dependency changed: ' + name)
    return protocol


def process_info(pid):
    p = Path('/proc') / str(pid)
    if not p.exists():
        return None
    fields = (p / 'stat').read_text().split(') ', 1)[1].split()
    return {'pid': pid, 'state': fields[0], 'startticks': int(fields[19]),
            'command': (p / 'cmdline').read_bytes().decode().split('\0')[:-1]}


def port_owner(pid, port):
    sockets = set()
    for path in (Path('/proc') / str(pid) / 'fd').iterdir():
        try:
            value = str(path.readlink())
        except FileNotFoundError:
            continue
        if value.startswith('socket:['):
            sockets.add(value[8:-1])
    listeners = []
    for name in ('tcp', 'tcp6'):
        for line in (Path('/proc/net') / name).read_text().splitlines()[1:]:
            fields = line.split()
            if fields[3] == '0A' and int(fields[1].rsplit(':', 1)[1], 16) == port:
                listeners.append(fields[9])
    if not listeners or not set(listeners).issubset(sockets):
        raise RuntimeError('Declared server PID does not own the listening port')
    return listeners


def physical_rows(path, run_id=None):
    if not path.exists():
        return []
    return [v for line in path.read_text().splitlines() for v in [json.loads(line)]
            if v.get('record_type') == 'physical_completion'
            and (run_id is None or v.get('client_run_id') == run_id)]


def complete(experiment, stage):
    directory = RUN / experiment / stage
    return all((directory / name).exists() and h.read(directory / name).get('passed') is True
               for name in ('FINISHED.json', 'SERVER_RECONCILIATION.json'))


def checked_writer(experiment):
    if not complete(experiment, 'writer'):
        raise RuntimeError('Complete reconciled writers required')
    rows = h.verify_inputs(experiment)
    base.MODEL = h.QWEN
    # This checks every writer DONE/result hash before creating SUMMARY_FREEZE.
    h.make_tasks(rows, experiment, 'reader')


def heartbeat(directory, stop):
    while not stop.is_set():
        base.atomic_json(directory / 'HEARTBEAT.json', {'pid': os.getpid(), 'updated_utc': base.now(),
                                                     'unix': time.time()})
        stop.wait(20)


def adopted_writer(protocol):
    directory = RUN / 'alt_writer'
    with (directory / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        prior = h.read(directory / 'SERVICE_STARTED.json')
        old = process_info(prior['pid'])
        if old and old['state'] != 'Z' and any('execute_horizontal_writer_service_v1.py' in x for x in old['command']):
            raise RuntimeError('Original supervisor is still alive')
        expected_pid = h.read(directory / 'SERVER_PROCESS.json')['pid']
        info = process_info(expected_pid)
        if info is None or info['state'] == 'Z':
            raise RuntimeError('Expected existing writer service is absent')
        expectation = h.read(REC / 'PROCESS_ADOPTION_EXPECTATION.json')
        if (protocol['mistral_writer']['pod'] != expectation['pod']
                or any(info[key] != expectation['process'][key]
                       for key in ('pid', 'startticks', 'command'))):
            raise RuntimeError('Server differs from independently recorded process identity')
        expected_script = str(ROOT / 'scripts/serve_horizontal_mistral_writer_v1.py')
        if info['command'] != [sys.executable, '-u', expected_script]:
            raise RuntimeError('Server command differs from recorded owned service')
        listeners = port_owner(expected_pid, 18120)
        base.MODEL = h.MISTRAL
        client = base.LocalClient(protocol['mistral_writer']['base_url'], 900)
        health, identity = client.health()
        if identity != protocol['mistral_writer']['expected_server_identity']:
            raise RuntimeError('Existing server identity differs from frozen identity')
        log_path = ROOT / protocol['mistral_writer']['server_log']
        for name in ('CANARY_REQUEST.json', 'CANARY_RESULT.json', 'writer/requests.jsonl'):
            if (directory / name).exists():
                raise RuntimeError('Prior request evidence exists; no automatic resubmission')
        if physical_rows(log_path):
            raise RuntimeError('Prior physical completion exists; reconcile before adopting')
        if list((directory / 'writer/writers').glob('*.json')):
            raise RuntimeError('Prior writer results exist')
        base.frozen_json(REC / 'OWNERSHIP_VERIFIED.json', {
            'checked_utc': base.now(), 'process': info, 'listening_socket_inodes': listeners,
            'health': health, 'original_supervisor': old, 'prior_physical_completions': 0,
            'prior_writer_requests': 0, 'original_start_sha256': h.sha(directory / 'SERVICE_STARTED.json'),
            'server_process_record_sha256': h.sha(directory / 'SERVER_PROCESS.json')})
        # pidfd fixes process identity even if the numeric PID is later reused.
        pidfd = pidfd_open(expected_pid)
        try:
            fresh = process_info(expected_pid)
            if fresh is None or fresh['startticks'] != info['startticks'] or fresh['command'] != info['command']:
                raise RuntimeError('Owned server changed during adoption')
            payload = {k: v for k, v in protocol['canary'].items() if k != 'acceptance'}
            call_id = base.digest({'kind': 'horizontal-writer-canary', 'payload': payload})
            run_id = 'memory_horizontal_v1/alt_writer/technical_canary'
            base.frozen_json(directory / 'CANARY_REQUEST.json', {
                'call_id': call_id, 'run_id': run_id, 'request_payload': payload,
                'excluded_from_recommendation_metrics': True})
            response = AuditedClient(client.base_url, 900).complete_with_id(payload, call_id, run_id)
            passed = not base.completion_errors(response) and response['raw_output'].strip() == 'OK'
            base.frozen_json(directory / 'CANARY_RESULT.json', {
                'passed': passed, 'call_id': call_id, 'run_id': run_id, **response})
            if not passed:
                raise RuntimeError('Unique planned canary failed; no retry')
            actual = physical_rows(log_path, run_id)
            if (len(actual) != 1 or actual[0]['client_call_id'] != call_id
                    or actual[0]['requested'] != payload or actual[0]['usage'] != response['usage']
                    or actual[0]['request_id'] != response['response_id']):
                raise RuntimeError('Canary physical reconciliation failed')
            base.frozen_json(directory / 'CANARY_RECONCILIATION.json', {
                'passed': True, 'physical_completions': 1, 'call_id': call_id,
                'response_id': response['response_id'], 'excluded_from_recommendation_metrics': True})
            subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/run_memory_horizontal_v1.py'),
                            '--experiment', 'alt_writer', '--stage', 'writer'], check=True, cwd=ROOT)
            checked_writer('alt_writer')
        finally:
            # Only the exact, port-owning process verified above is eligible.
            current = process_info(expected_pid)
            if current and current['state'] != 'Z' and current['startticks'] == info['startticks'] and current['command'] == info['command']:
                port_owner(expected_pid, 18120)
                pidfd_signal(pidfd, signal.SIGTERM)
                base.frozen_json(REC / 'OWNED_SERVER_STOP_REQUEST.json', {
                    'pid': expected_pid, 'startticks': info['startticks'], 'signal': 'SIGTERM',
                    'sent_utc': base.now(), 'pidfd_used': True})
            os.close(pidfd)


def worker(kind, experiment):
    protocol = verify()
    directory = REC / kind
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'worker.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (directory / 'STARTED.json').exists():
            raise RuntimeError('Recovery worker is one-shot; no repeat requests')
        base.frozen_json(directory / 'STARTED.json', {'started_utc': base.now(), 'process': process_info(os.getpid())})
        stop = threading.Event()
        thread = threading.Thread(target=heartbeat, args=(directory, stop), daemon=True)
        thread.start()
        result = {'passed': False}
        try:
            if kind == 'adopt_writer':
                adopted_writer(protocol)
            else:
                checked_writer(experiment)
                # A failed pre-writer invocation created no reader requests.
                reader = RUN / experiment / 'reader'
                if (reader / 'requests.jsonl').exists() or list((reader / 'readers').glob('*.json')):
                    raise RuntimeError('Existing reader requests require manual reconciliation')
                subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/run_memory_horizontal_v1.py'),
                                '--experiment', experiment, '--stage', 'reader'], cwd=ROOT, check=True)
                if not complete(experiment, 'reader'):
                    raise RuntimeError('Reader returned without validated completion')
            result['passed'] = True
        except Exception as exc:
            result['error'] = type(exc).__name__ + ': ' + str(exc)
            raise
        finally:
            stop.set()
            thread.join(timeout=5)
            base.frozen_json(directory / 'FINISHED.json', {**result, 'finished_utc': base.now()})


def remote_launch(pod, kind, experiment):
    code = '''import json,subprocess,sys
from pathlib import Path
root=Path('/home/user/agent4rec')
out=root/'runs/memory_horizontal_v1/execution_recovery_v1'/sys.argv[1]
out.mkdir(parents=True,exist_ok=True)
if (out/'LAUNCH.json').exists() or (out/'worker.log').exists():
    raise RuntimeError('Detached worker already launched')
command=[sys.executable,'-u','-B',str(root/'scripts/recover_horizontal_execution_v1.py'),'--mode','worker','--kind',sys.argv[1],'--experiment',sys.argv[2]]
with (out/'worker.log').open('x') as log:
    p=subprocess.Popen(command,cwd=root,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
with (out/'LAUNCH.json').open('x') as stream:
    json.dump({'pid':p.pid,'command':command},stream,indent=2)
print(json.dumps({'pid':p.pid,'kind':sys.argv[1],'launched_only_not_completed':True}))
'''
    subprocess.run(['kubectl', 'exec', pod, '--', PYTHON, '-c', code, kind, experiment], check=True)


def wait_worker(kind):
    directory = REC / kind
    deadline = time.monotonic() + 12 * 3600
    launched = time.monotonic()
    while not (directory / 'FINISHED.json').exists():
        beat = directory / 'HEARTBEAT.json'
        if beat.exists() and time.time() - h.read(beat)['unix'] > 600:
            raise RuntimeError('Recovery worker heartbeat stale; do not resubmit')
        if not beat.exists() and time.monotonic() - launched > 1800:
            raise RuntimeError('Recovery worker did not start; inspect process before any retry')
        if time.monotonic() > deadline:
            raise TimeoutError('Recovery worker exceeded 12h; no automatic retry')
        time.sleep(15)
    if h.read(directory / 'FINISHED.json').get('passed') is not True:
        raise RuntimeError('Recovery worker failed: ' + kind)


def controller():
    protocol = verify()
    with (REC / 'recovery.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (REC / 'STARTED.json').exists():
            raise RuntimeError('Recovery controller already started')
        base.frozen_json(REC / 'STARTED.json', {'pid': os.getpid(), 'started_utc': base.now()})
        stop = threading.Event()
        thread = threading.Thread(target=heartbeat, args=(REC, stop), daemon=True)
        thread.start()
        result = {'passed': False}
        try:
            base.atomic_json(REC / 'STATUS.json', {'stage': 'adopting_existing_writer_service', 'updated_utc': base.now()})
            remote_launch(protocol['mistral_writer']['pod'], 'adopt_writer', 'alt_writer')
            wait_worker('adopt_writer')
            checked_writer('alt_writer')
            base.atomic_json(REC / 'STATUS.json', {'stage': 'alternative_reader_running', 'updated_utc': base.now()})
            remote_launch(protocol['qwen']['pod'], 'alt_reader', 'alt_writer')
            wait_worker('alt_reader')
            base.atomic_json(REC / 'STATUS.json', {'stage': 'waiting_for_original_new_domain_branch', 'updated_utc': base.now()})
            deadline = time.monotonic() + 12 * 3600
            while not complete('new_domain', 'reader'):
                if (RUN / 'FINISHED.json').exists():
                    # Do not automatically restart an ambiguous original stage.
                    raise RuntimeError('Original new-domain branch ended incomplete; reconcile its records before repair')
                if time.monotonic() > deadline:
                    raise TimeoutError('New-domain completion exceeded 12h; no automatic retry')
                time.sleep(15)
            if not all(complete(exp, stage) for exp in ('new_domain', 'alt_writer') for stage in ('writer', 'reader')):
                raise RuntimeError('All four stages must be reconciled before analysis')
            base.atomic_json(REC / 'STATUS.json', {'stage': 'auditing_and_analyzing_completed_experiments', 'updated_utc': base.now()})
            subprocess.run([sys.executable, '-u', str(ROOT / 'scripts/analyze_memory_horizontal_v1.py')], cwd=ROOT, check=True)
            verify()
            result['passed'] = True
        except Exception as exc:
            result['error'] = type(exc).__name__ + ': ' + str(exc)
            raise
        finally:
            stop.set()
            thread.join(timeout=5)
            result['finished_utc'] = base.now()
            base.frozen_json(REC / 'FINISHED.json', result)
            base.atomic_json(REC / 'STATUS.json', {'stage': 'all_experiments_and_analysis_complete' if result['passed'] else 'technical_error_requires_reconciliation', **result})


def prepare():
    h.verify()
    REC.mkdir(parents=True, exist_ok=True)
    if (REC / 'FREEZE.json').exists():
        raise RuntimeError('Recovery already frozen')
    # Independently read from the specified pod before any recovery launch.
    # A later same-command service with a recycled PID must not be adopted.
    base.frozen_json(REC / 'PROCESS_ADOPTION_EXPECTATION.json', {
        'recorded_utc': base.now(), 'pod': 'user-1929223',
        'process': {'pid': 141296, 'startticks': 997383543,
                    'command': [PYTHON, '-u', REMOTE + '/scripts/serve_horizontal_mistral_writer_v1.py']},
        'verification': 'Read-only kubectl exec /proc snapshot; listening socket 296389271; frozen health identity matched; zero physical completions.'})
    evidence = [RUN / 'FREEZE.json', RUN / 'protocol.json',
                RUN / 'alt_writer/SERVICE_STARTED.json', RUN / 'alt_writer/SERVER_PROCESS.json',
                RUN / 'alt_writer/server/manifest.json', REC / 'PROCESS_ADOPTION_EXPECTATION.json']
    for name in ('CANARY_REQUEST.json', 'CANARY_RESULT.json', 'writer/requests.jsonl'):
        if (RUN / 'alt_writer' / name).exists():
            raise RuntimeError('Unexpected prior writer request; reconcile instead of retrying')
    base.frozen_json(REC / 'TECHNICAL_ADDENDUM.json', {
        'created_utc': base.now(), 'authorization': 'User explicitly requested fixing the problem and continuing experiments.',
        'observed_problem': 'Original Mistral supervisor disappeared without terminal receipt; its exact child server remains ready. No canary/writer requests existed. Original controller advanced to reader before writer completion and recorded an error.',
        'cause_of_supervisor_exit': 'Unknown; not attributed to transport or kubectl without evidence.',
        'repair': 'Adopt verified existing service; detach supervisors with persistent logs; advance only after completion, physical reconciliation and writer result-hash verification.',
        'scientific_parameters_changed': [], 'original_frozen_files_changed': [],
        'production_runner': 'Original frozen run_memory_horizontal_v1.py; same output directories, payloads, model identity and run IDs.',
        'canary': 'The original unique canary, with unchanged payload/call_id/run_id; no new calibration condition.',
        'new_domain': 'Original branch continues; recovery only observes its completion.',
        'expected_formal_calls_total': 3168, 'expected_technical_canary_total': 1,
        'automatic_model_retries': 0, 'failure_history_preserved': True,
        'evidence': {str(p.relative_to(ROOT)): h.sha(p) for p in evidence}})
    files = evidence + [Path(__file__).resolve(), REC / 'TECHNICAL_ADDENDUM.json']
    base.frozen_json(REC / 'FREEZE.json', {'created_utc': base.now(),
        'files': {str(p.relative_to(ROOT)): h.sha(p) for p in files}})
    print('Frozen technical recovery; model calls in preparation: 0', flush=True)


def launch():
    verify()
    with (REC / 'launch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (REC / 'LAUNCH.json').exists() or (REC / 'STARTED.json').exists():
            raise RuntimeError('Recovery already launched')
        command = [sys.executable, '-u', '-B', str(Path(__file__).resolve()), '--mode', 'controller']
        with (REC / 'controller.log').open('x') as log:
            p = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        base.frozen_json(REC / 'LAUNCH.json', {'pid': p.pid, 'started_utc': base.now(), 'command': command})
        base.frozen_json(RUN / 'ACTIVE_EXECUTION.json', {
            'active_status': 'execution_recovery_v1/STATUS.json',
            'recovery': 'execution_recovery_v1', 'original_status_retained_as_failure_history': True})
        print(json.dumps({'recovery_controller_pid': p.pid}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=('prepare', 'launch', 'controller', 'worker'))
    parser.add_argument('--kind', choices=('adopt_writer', 'alt_reader'))
    parser.add_argument('--experiment', default='alt_writer', choices=('alt_writer',))
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
    elif args.mode == 'launch':
        launch()
    elif args.mode == 'controller':
        controller()
    else:
        worker(args.kind, args.experiment)
