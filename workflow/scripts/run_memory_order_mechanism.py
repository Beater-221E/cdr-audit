#!/usr/bin/env python3
"""Frozen, bounded candidate-order experiment; no automatic inference retries."""
from __future__ import annotations
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

import run_cross_domain_memory_use as base
import run_memory_revision as legacy

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/memory_order_mechanism_v1'
REPORT = ROOT / 'reports/memory_order_mechanism_v1'
RUN_ID = 'memory_order_mechanism_v1'
SERVERS = legacy.SERVERS
SEED = 'memory-order-v1-20261115'
SOURCES = [
    'scripts/run_memory_order_mechanism.py', 'scripts/prepare_memory_order_mechanism.py',
    'scripts/analyze_memory_order_mechanism.py', 'scripts/run_cross_domain_memory_use.py',
    'scripts/run_memory_revision.py', 'integrations/interecagent/serve_local.py',
]
read, sha, atomic = legacy.read, legacy.sha, legacy.atomic


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def verify_freeze():
    frozen = read(RUN / 'FREEZE.json')
    for group in ['source_sha256', 'metadata_sha256']:
        for path, expected in frozen[group].items():
            if sha(ROOT / path) != expected:
                raise RuntimeError('Frozen file changed: ' + path)
    for path, expected in read(RUN / 'inputs.json')['files'].items():
        if sha(ROOT / path) != expected:
            raise RuntimeError('Frozen input changed: ' + path)
    return frozen


def make_technical_requests(episodes):
    dev_root = ROOT / 'runs/cross_domain_memory_use_v1'
    dev = {r['user_id']: r for r in read(dev_root / 'prepared/development.json')}
    candidates = []
    for path in (dev_root / 'reader/development/readers').glob('*__LF.json'):
        record = read(path)
        candidates.append((base.digest([SEED, 'replay', record['user_id']]), path, record))
    selected = sorted(candidates, key=lambda x: x[0])[:2]
    cv = [r for r in episodes if r['cohort'] == 'CV']
    cv_domains = sorted({r['target_domain'] for r in cv})
    requests = []
    for server_index, (_, lf_path, lf_record) in enumerate(selected):
        row = dev[lf_record['user_id']]
        sources = [(lf_path.with_name(lf_path.name.replace('__LF.json', '__L0.json')), row, 'IO'),
                   (lf_path, row, 'IO')]
        cv_row = min((r for r in cv if r['target_domain'] == cv_domains[server_index]),
                     key=lambda r: base.digest([SEED, 'cv-replay', r['user_id']]))
        sources.append((ROOT / cv_row['baseline_records']['LF'], cv_row, 'CV'))
        for slot, (path, episode, cohort) in enumerate(sources):
            old = read(path)
            payload = old['request_payload']
            target = next(c['alias'] for c in episode['candidates'] if c['item_id'] == episode['target_item_id'])
            requests.append({
                'request_id': f'mo1-technical-{server_index}-{slot}', 'condition': 'replay',
                'cohort': cohort, 'user_id': episode['user_id'], 'target_domain': episode['target_domain'],
                'target_alias': target, 'payload': payload, 'prompt_hash': base.digest(payload),
                'candidate_aliases': [c['alias'] for c in episode['candidates']],
                'fallback_ranking': episode['cf_ranking'][:10],
                'baseline_record': relative(path), 'server_index': server_index,
            })
    assert len(requests) == 6
    return requests


def freeze():
    if (RUN / 'FREEZE.json').exists():
        verify_freeze()
        print('Existing freeze verified', flush=True)
        return
    preflight = read(RUN / 'prepared/preflight.json')
    if preflight.get('status') != 'passed':
        raise RuntimeError('Preparation preflight is not passed')
    protocol = read(RUN / 'protocol.json')
    requests = read(RUN / 'prepared/requests.json')
    episodes = read(RUN / 'prepared/episodes.json')
    assert len(requests) == 2424 and len(episodes) == 1212
    assert len({r['request_id'] for r in requests}) == 2424
    for cohort, count in [('IO', 840), ('CV', 372)]:
        for condition in ['LF_hash', 'LM_hash']:
            assert sum(r['cohort'] == cohort and r['condition'] == condition for r in requests) == count
    protocol['status'] = 'prespecified'
    protocol['freeze_record'] = 'runs/memory_order_mechanism_v1/FREEZE.json'
    atomic(RUN / 'protocol.json', protocol)
    technical = make_technical_requests(episodes)
    atomic(RUN / 'technical/requests.json', technical)
    inputs = read(RUN / 'inputs.json')
    for request in technical:
        path = request['baseline_record']
        inputs['files'][path] = sha(ROOT / path)
    inputs['files']['runs/cross_domain_memory_use_v1/prepared/development.json'] = sha(
        ROOT / 'runs/cross_domain_memory_use_v1/prepared/development.json')
    inputs['n_files'] = len(inputs['files'])
    atomic(RUN / 'inputs.json', inputs)
    metadata = ['protocol.json', 'inputs.json', 'prepared/episodes.json', 'prepared/requests.json',
                'prepared/preflight.json', 'technical/requests.json']
    atomic(RUN / 'FREEZE.json', {
        'schema': 'memory-order-freeze-v1', 'created_utc': base.now(),
        'formal_reader_budget': 2424, 'technical_reader_budget': 6, 'inference_retry_budget': 0,
        'new_writer_budget': 0, 'source_sha256': {p: sha(ROOT / p) for p in SOURCES},
        'metadata_sha256': {relative(RUN / p): sha(RUN / p) for p in metadata},
        'resource_policy': 'Reuse two verified existing Qwen services; no process stops or model replacement.',
    })
    verify_freeze()
    print(json.dumps({'status': 'frozen', 'formal': 2424, 'technical': 6}), flush=True)


def health(server):
    return legacy.health(server)


def infer(request, server_index, technical=False):
    server = SERVERS[server_index]
    scope = RUN / ('technical' if technical else 'reader')
    path = scope / 'records' / request['condition'] / (request['request_id'] + '.json')
    started = scope / 'started' / (request['request_id'] + '.json')
    done = scope / 'done' / (request['request_id'] + '.json')
    payload_hash = base.digest(request['payload'])
    assert payload_hash == request['prompt_hash']
    if path.exists():
        record = read(path)
        if not done.exists() or read(done)['sha256'] != sha(path):
            raise RuntimeError('Existing result not reconciled: ' + str(path))
        if not started.exists() or read(started)['freeze_sha256'] != sha(RUN / 'FREEZE.json'):
            raise RuntimeError('Existing result has wrong/missing freeze')
        assert record['payload_hash'] == payload_hash and record['request_id'] == request['request_id']
        return record
    if started.exists() or done.exists():
        raise RuntimeError('Execution uncertain; refusing duplicate request: ' + request['request_id'])
    _, identity = health(server)
    log = ROOT / server['log']
    offset = log.stat().st_size
    atomic(started, {'started_utc': base.now(), 'request_id': request['request_id'],
        'payload_hash': payload_hash, 'server': server, 'physical_log_offset': offset,
        'freeze_sha256': sha(RUN / 'FREEZE.json')})
    before = time.monotonic()
    http_request = urllib.request.Request(server['url'] + '/v1/chat/completions',
        data=base.canonical(request['payload']).encode(), method='POST',
        headers={'Content-Type': 'application/json', 'X-Experiment-Run': RUN_ID,
                 'X-Experiment-Client-Call': request['request_id']})
    # Transport failure leaves STARTED. Never retry an unknown physical execution.
    with base.LocalClient.opener().open(http_request, timeout=600) as response:
        raw_response = response.read().decode('utf-8')
        status = response.status
    # Preserve a received response before validation/reconciliation, so a later
    # audit failure can be repaired from evidence without repeating inference.
    atomic(scope / 'responses' / (request['request_id'] + '.json'), {
        'request_id': request['request_id'], 'payload_hash': payload_hash,
        'http_status': status, 'raw_response': raw_response,
        'received_utc': base.now(), 'physical_log_offset': offset, 'server_index': server_index})
    body = json.loads(raw_response)
    assert status == 200 and len(body['choices']) == 1
    result = {'raw_response': raw_response, 'raw_output': body['choices'][0]['message']['content'],
        'response_model': body['model'], 'response_id': body['id'], 'usage': body['usage'],
        'finish_reason': body['choices'][0].get('finish_reason'), 'transport_error': None, 'http_status': status}
    row = {'candidates': [{'alias': a} for a in request['candidate_aliases']],
           'cf_ranking': request['fallback_ranking']}
    validation = base.validate_reader(result, row)
    with log.open('rb') as stream:
        stream.seek(offset)
        entries = [json.loads(line) for line in stream if line.strip()]
    matches = [r for r in entries if r.get('record_type') == 'physical_completion'
               and r.get('request_id') == body['id']]
    if len(matches) != 1:
        raise RuntimeError('Physical completion not unique; do not retry')
    receipt = matches[0]
    assert receipt['client_call_id'] == request['request_id']
    assert receipt['client_run_id'] == RUN_ID
    assert receipt['requested'] == request['payload']
    assert receipt['returned_content'] == result['raw_output']
    assert receipt['usage'] == result['usage'] and receipt['finish_reason'] == result['finish_reason']
    record = {k: v for k, v in request.items() if k != 'payload'}
    record.update(result)
    record.update(validation)
    record.update(payload_hash=payload_hash, server_identity=identity, request_payload=request['payload'],
        server_receipt=receipt, server_receipt_hash=base.digest(receipt),
        physical_server_log=server['log'], physical_log_offset=offset, server_index=server_index,
        elapsed_seconds=time.monotonic() - before, completed_utc=base.now(), formal=not technical)
    atomic(path, record)
    atomic(done, {'request_id': request['request_id'], 'sha256': sha(path),
        'physical_reconciled': True, 'completed_utc': base.now()})
    return record


def technical():
    gate = RUN / 'technical/result.json'
    if gate.exists():
        result = read(gate)
        assert result['status'] == 'passed' and result['freeze_sha256'] == sha(RUN / 'FREEZE.json')
        return result
    requests = read(RUN / 'technical/requests.json')
    checks = []
    for request in requests:
        current = infer(request, request['server_index'], technical=True)
        old = read(ROOT / request['baseline_record'])
        fields = ['raw_output', 'ranking', 'usage', 'finish_reason', 'server_identity', 'valid', 'response_model']
        equal = {field: current[field] == old[field] for field in fields}
        checks.append({'request_id': request['request_id'], 'baseline': request['baseline_record'], 'equal': equal})
        if not all(equal.values()):
            atomic(gate, {'status': 'failed', 'checks': checks, 'freeze_sha256': sha(RUN / 'FREEZE.json')})
            raise RuntimeError('Technical replay mismatch; formal inference not started')
    result = {'status': 'passed', 'completed_utc': base.now(), 'checks': checks,
              'n_calls': len(checks), 'freeze_sha256': sha(RUN / 'FREEZE.json')}
    atomic(gate, result)
    return result


def formal():
    requests = sorted(read(RUN / 'prepared/requests.json'),
                      key=lambda r: base.digest([SEED, 'execution-order', r['request_id']]))
    lock = threading.Lock()
    stop = threading.Event()
    progress = {'completed': 0, 'invalid': 0, 'elapsed_sum': 0.}
    start = time.monotonic()
    def lane(index):
        for request in requests[index::len(SERVERS)]:
            if stop.is_set():
                break
            try:
                result = infer(request, index)
            except BaseException:
                stop.set()
                raise
            with lock:
                progress['completed'] += 1
                progress['invalid'] += int(not result['valid'])
                progress['elapsed_sum'] += result['elapsed_seconds']
                count = progress['completed']
                if count == 1 or count % 10 == 0 or count == len(requests):
                    elapsed = time.monotonic() - start
                    atomic(RUN / 'STATUS.json', {'status': 'running', 'stage': 'formal_reader',
                        'updated_utc': base.now(), 'formal_expected': len(requests),
                        'formal_completed': count, 'invalid_outputs': progress['invalid'],
                        'elapsed_formal_seconds': elapsed,
                        'eta_formal_seconds': elapsed / count * (len(requests) - count),
                        'technical_completed': 6, 'effects_inspected': False})
                    print(json.dumps({'completed': count, 'of': len(requests), 'invalid': progress['invalid']}), flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(lane, i) for i in range(2)]
        for future in futures:
            future.result()
    assert progress['completed'] == len(requests)
    atomic(RUN / 'reader/DONE.json', {'status': 'complete', 'n_calls': len(requests),
        'invalid_outputs': progress['invalid'], 'completed_utc': base.now(),
        'all_records_reconciled_in_runner': True, 'freeze_sha256': sha(RUN / 'FREEZE.json')})


def orchestrate():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'EXECUTION.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            verify_freeze()
            atomic(RUN / 'STATUS.json', {'status': 'running', 'stage': 'technical_replay', 'updated_utc': base.now()})
            for server in SERVERS:
                health(server)
            technical()
            formal()
            atomic(RUN / 'STATUS.json', {'status': 'running', 'stage': 'analysis',
                'updated_utc': base.now(), 'formal_completed': 2424, 'technical_completed': 6})
            subprocess.run([sys.executable, str(ROOT / 'scripts/analyze_memory_order_mechanism.py'),
                '--run-root', str(RUN), '--output-root', str(REPORT)], check=True, cwd=ROOT)
            atomic(RUN / 'STATUS.json', {'status': 'complete', 'updated_utc': base.now(),
                'formal_completed': 2424, 'technical_completed': 6, 'report': relative(REPORT)})
        except BaseException as exc:
            atomic(RUN / 'STATUS.json', {'status': 'stopped', 'updated_utc': base.now(),
                'error_type': type(exc).__name__, 'error': str(exc),
                'retry_policy': 'No automatic inference retry; reconcile before any recovery.'})
            raise


def launch():
    verify_freeze()
    with (RUN / 'LAUNCH.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch_path = RUN / 'LAUNCH.json'
        if launch_path.exists():
            previous = read(launch_path)
            try:
                os.kill(previous['pid'], 0)
                raise RuntimeError('Previously launched process still exists; refusing duplicate launch')
            except ProcessLookupError:
                raise RuntimeError('Prior launch exists; inspect status and reconcile before explicit recovery')
        with (RUN / 'background.log').open('ab', buffering=0) as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'orchestrate'],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, close_fds=True)
        info = {'pid': process.pid, 'created_utc': base.now(), 'host': os.uname().nodename,
                'freeze_sha256': sha(RUN / 'FREEZE.json'), 'formal_budget': 2424, 'technical_budget': 6}
        atomic(launch_path, info)
        print(json.dumps(info), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['freeze', 'verify', 'launch', 'orchestrate'])
    args = parser.parse_args()
    {'freeze': freeze, 'verify': verify_freeze, 'launch': launch, 'orchestrate': orchestrate}[args.command]()


if __name__ == '__main__':
    main()
