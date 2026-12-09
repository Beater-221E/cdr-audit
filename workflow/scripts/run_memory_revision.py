#!/usr/bin/env python3
"""Freeze, execute, and audit the authorized revision suite; never retry inference."""
from __future__ import annotations
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

import run_cross_domain_memory_use as base

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / 'runs/memory_revision_v1'
OLD = REPO / 'runs/cross_domain_memory_use_v1'
REPORT = REPO / 'reports/memory_revision_v1'
SERVERS = [
    {'url': 'http://127.0.0.1:18090', 'log': 'runs/interecagent_reproduction/local_server/requests.jsonl', 'gpu': 1},
    {'url': 'http://127.0.0.1:18092', 'log': 'runs/interecagent_reproduction/local_server_7b_gpu2_0_v2/requests.jsonl', 'gpu': 0},
]
SOURCE_FILES = [
    'scripts/run_memory_revision.py', 'scripts/run_memory_revision_encoder.py',
    'scripts/prepare_memory_revision.py', 'scripts/analyze_memory_revision.py',
    'scripts/run_cross_domain_memory_use.py', 'scripts/prepare_cross_domain_memory_use.py',
    'scripts/audit_cross_domain_transfer_users_v1.py', 'scripts/encode_cross_domain_memory_use.py',
    'scripts/analyze_cross_domain_memory_use.py', 'integrations/interecagent/serve_local.py',
]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, data):
    base.atomic_json(Path(path), data)


def verify_freeze():
    freeze = read(RUN / 'FREEZE.json')
    for relative, expected in freeze['source_sha256'].items():
        if sha(REPO / relative) != expected:
            raise RuntimeError('Frozen source differs: ' + relative)
    for key, path in [('protocol_sha256', RUN / 'protocol.json'),
                      ('input_manifest_sha256', RUN / 'INPUT_MANIFEST.json'),
                      ('encoder_preflight_sha256', RUN / 'encoder/preflight.json')]:
        if sha(path) != freeze[key]:
            raise RuntimeError('Frozen metadata differs: ' + str(path))
    for relative, expected in read(RUN / 'INPUT_MANIFEST.json')['files'].items():
        if sha(REPO / relative) != expected:
            raise RuntimeError('Frozen input differs: ' + relative)
    return freeze


def freeze():
    if (RUN / 'FREEZE.json').exists():
        verify_freeze()
        print('Existing freeze verified; no changes', flush=True)
        return
    for name in ['prepared/DONE.json', 'prepared/preflight.json', 'encoder/preflight.json']:
        info = read(RUN / name)
        if info.get('status') not in {'passed', 'complete'}:
            raise RuntimeError('Preflight has not passed: ' + name)
    requests = read(RUN / 'prepared/requests.json')
    if isinstance(requests, dict):
        requests = requests['requests']
    assert len(requests) == 2520
    assert len({r['request_id'] for r in requests}) == 2520
    counts = {c: sum(r['condition'] == c for r in requests) for c in ['LF_hard5', 'LM_hard5', 'LDF']}
    assert counts == {'LF_hard5': 840, 'LM_hard5': 840, 'LDF': 840}, counts
    for condition in counts:
        rows = [r for r in requests if r['condition'] == condition]
        assert len({r['user_id'] for r in rows}) == len({r['episode_key'] for r in rows}) == 840
    dev = read(OLD / 'prepared/development.json')
    chosen = sorted(dev, key=lambda row: base.digest(['memory-revision-v1-20261114', 'canary', row['user_id']]))[:2]
    canaries = []
    for index, row in enumerate(chosen):
        # Original prepared rows do not necessarily include an episode key.
        key = base.digest([row['target_domain'], row['user_id'], row['request_id']])
        for arm in ['L0', 'LF', 'LM']:
            matches = []
            for file in (OLD / 'reader/development/readers').glob('*__' + arm + '.json'):
                old = read(file)
                if old['user_id'] == row['user_id'] and old['request_id'] == row['request_id']:
                    matches.append((file, old))
            assert len(matches) == 1
            file, old = matches[0]
            canaries.append({'request_id': 'revision-canary-' + str(index) + '-' + arm,
                'condition': arm, 'user_id': row['user_id'], 'target_domain': row['target_domain'],
                'payload': old['request_payload'], 'prompt_hash': base.digest(old['request_payload']),
                'candidate_aliases': [c['alias'] for c in row['candidates']],
                'fallback_ranking': row['cf_ranking'], 'baseline': str(file.relative_to(REPO)),
                'server_index': index})
    atomic(RUN / 'technical_checks/reader_requests.json', canaries)
    protocol = {
        'schema': 'memory-revision-v1', 'created_utc': base.now(),
        'plan': 'paper/aaai_workshop_memory_audit_v1/revision_plan_20261114.md',
        'plan_sha256': sha(REPO / 'paper/aaai_workshop_memory_audit_v1/revision_plan_20261114.md'),
        'previous_confirmation_results_known': True, 'new_independent_cohort': False,
        'conditions': counts, 'new_writer_calls': 0, 'reader_budget': 2520,
        'technical_reader_budget': 6, 'reader_retry_budget': 0,
        'formal_embedding_chunks': 33856, 'technical_embedding_chunk_budget': 256,
        'primary_metric': 'NDCG@10', 'practical_threshold': 0.01,
        'primary_family': {'E': 'BM_end - BM_legacy at lambda=0.5',
            'H': '(LM-LF)_hard5 - (LM-LF)_original', 'P': 'LF - LDF'},
        'statistics': {'bootstrap': 'target-domain-stratified original donor components',
            'replicates': 10000, 'seed': 20261111, 'primary_ci': 1 - .05/3,
            'quantiles': [.05/6, 1-.05/6], 'secondary_ci': .95,
            'shared_bootstrap_draws': True, 'historical_ci_unchanged': True},
        'sensitivity': {'E': ['exclude original own-summary fallback'],
            'H': ['strict-zero over four old/new LF/LM outputs', 'common-valid over those four outputs', 'exclude own-summary fallback'],
            'P': ['strict-zero for LF/LDF', 'common-valid for LF/LDF'],
            'retain_component_ids_after_filtering': True},
        'hard5': {'remove': 'hash-selected five original negatives', 'add': 'top-five eligible CF items outside original pool',
            'keep_positive': True, 'preserve_remaining_45_aliases_and_scores': True,
            'new_aliases': 'hash order assigned to vacated aliases in lexical order',
            'future_observed_exclusion': 'unchanged from original; separately audited'},
        'donor_facts': 'original matched donor source facts; recipient original candidates; no donor warning',
        'encoder': {'content_tokens_per_chunk': 384, 'native_ending_token_id': 151643,
            'batch_size': 8, 'dtype': 'bfloat16', 'attention': 'sdpa', 'gpu': 0,
            'pooling': 'last valid ending token', 'aggregation': 'content-token-count weighted mean with L2',
            'rrf_k': 60, 'fixed_lambda': .5, 'dev_grid': [0,.25,.5,.75,1], 'tie_break': 'smaller lambda'},
        'reader': {'model': base.MODEL, 'temperature': 0, 'max_tokens': 256,
            'servers': SERVERS, 'concurrency': 2, 'one_request_per_server': True,
            'gate': 'six development replays require exact output, ranking, usage and server identity',
            'fallback': 'the CF top10 for the actual candidate pool', 'no_auto_retry': True},
        'analysis_gate': 'all three new stages complete and reconciled before confirmation effects',
        'optional_experiments_excluded': ['extractive summary', 'past-only candidate reader rerun'],
        'unknown_inference_execution': 'stop and require reconciliation; never blindly retry',
    }
    atomic(RUN / 'protocol.json', protocol)
    files = set()
    for folder in ['prepared', 'reader/development', 'reader/confirmation', 'backend']:
        files.update(p for p in (OLD / folder).rglob('*') if p.is_file() and p.suffix in {'.json', '.npz'})
    files.update([OLD / 'protocol.json', OLD / 'embeddings/fusion_confirmation.json',
                  OLD / 'embeddings/competitive_freeze.json', OLD / 'embeddings/encoder_identity.json'])
    files.update(p for p in (RUN / 'prepared').glob('*.json'))
    files.add(RUN / 'technical_checks/reader_requests.json')
    files.add(REPO / protocol['plan'])
    atomic(RUN / 'INPUT_MANIFEST.json', {'created_utc': base.now(),
        'files': {str(p.relative_to(REPO)): sha(p) for p in sorted(files)}})
    atomic(RUN / 'FREEZE.json', {'created_utc': base.now(),
        'source_sha256': {p: sha(REPO / p) for p in SOURCE_FILES},
        'protocol_sha256': sha(RUN / 'protocol.json'),
        'input_manifest_sha256': sha(RUN / 'INPUT_MANIFEST.json'),
        'encoder_preflight_sha256': sha(RUN / 'encoder/preflight.json')})
    verify_freeze()
    print(json.dumps({'status': 'frozen', 'formal_reader_calls': 2520, 'technical_reader_calls': 6}), flush=True)


def health(server):
    h, identity = base.LocalClient(server['url'], 600).health()
    old = read(next((OLD / 'reader/confirmation/readers').glob('*__LF.json')))
    if identity != old['server_identity']:
        raise RuntimeError('Reader server identity differs from original baseline')
    if h['manifest'].get('runtime') != {'torch': '2.11.0+cu128', 'transformers': '5.16.1'}:
        raise RuntimeError('Reader runtime differs from original baseline')
    return h, identity


def infer(request, server, technical=False):
    scope = RUN / ('technical_checks/reader' if technical else 'reader')
    path = scope / 'records' / request['condition'] / (request['request_id'] + '.json')
    start_path = scope / 'started' / (request['request_id'] + '.json')
    done_path = scope / 'done' / (request['request_id'] + '.json')
    expected_hash = base.digest(request['payload'])
    assert expected_hash == request['prompt_hash']
    if path.exists():
        record = read(path)
        if not done_path.exists() or read(done_path)['sha256'] != sha(path):
            raise RuntimeError('Unreconciled existing result: ' + str(path))
        if not start_path.exists() or read(start_path)['freeze_sha256'] != sha(RUN / 'FREEZE.json'):
            raise RuntimeError('Existing result belongs to a different or missing execution freeze')
        assert record['payload_hash'] == expected_hash and record['request_id'] == request['request_id']
        return record
    if start_path.exists() or done_path.exists():
        raise RuntimeError('Prior execution uncertain; refusing repeat: ' + request['request_id'])
    h, identity = health(server)
    log = REPO / server['log']
    offset = log.stat().st_size
    atomic(start_path, {'started_utc': base.now(), 'request_id': request['request_id'],
        'payload_hash': expected_hash, 'server': server, 'physical_log_offset': offset,
        'freeze_sha256': sha(RUN / 'FREEZE.json')})
    before = time.monotonic()
    http_request = urllib.request.Request(server['url'] + '/v1/chat/completions',
        data=base.canonical(request['payload']).encode(), method='POST',
        headers={'Content-Type': 'application/json', 'X-Experiment-Run': 'memory_revision_v1',
                 'X-Experiment-Client-Call': request['request_id']})
    # Any HTTP/transport exception leaves STARTED and halts this lane, without retry.
    with base.LocalClient.opener().open(http_request, timeout=600) as response:
        raw_response = response.read().decode('utf-8')
        http_status = response.status
    body = json.loads(raw_response)
    assert http_status == 200 and len(body['choices']) == 1
    result = {'raw_response': raw_response, 'raw_output': body['choices'][0]['message']['content'],
        'response_model': body['model'], 'response_id': body['id'], 'usage': body['usage'],
        'finish_reason': body['choices'][0].get('finish_reason'), 'transport_error': None,
        'http_status': http_status}
    row = {'candidates': [{'alias': a} for a in request['candidate_aliases']],
           'cf_ranking': request['fallback_ranking']}
    validation = base.validate_reader(result, row)
    # Physical completion is persisted before the service returns its HTTP response.
    with log.open('rb') as stream:
        stream.seek(offset)
        entries = [json.loads(line) for line in stream if line.strip()]
    matches = [r for r in entries if r.get('record_type') == 'physical_completion'
               and r.get('request_id') == body['id']]
    if len(matches) != 1:
        raise RuntimeError('Physical server record not unique; do not retry')
    physical = matches[0]
    assert physical['client_call_id'] == request['request_id']
    assert physical['requested'] == request['payload']
    assert physical['returned_content'] == result['raw_output']
    assert physical['usage'] == result['usage'] and physical['finish_reason'] == result['finish_reason']
    record = {k: v for k,v in request.items() if k != 'payload'}
    record.update(result)
    record.update(validation)
    record.update(payload_hash=expected_hash, server_identity=identity, request_payload=request['payload'],
        server_receipt=physical, server_receipt_hash=base.digest(physical),
        physical_server_log=server['log'], physical_log_offset=offset,
        server_index=SERVERS.index(server), elapsed_seconds=time.monotonic()-before,
        completed_utc=base.now(), formal=not technical)
    atomic(path, record)
    atomic(done_path, {'request_id': request['request_id'], 'sha256': sha(path),
        'physical_reconciled': True, 'completed_utc': base.now()})
    return record


def technical_readers():
    verify_freeze()
    (RUN / 'technical_checks').mkdir(parents=True, exist_ok=True)
    with (RUN / 'technical_checks/READER.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return technical_readers_locked()


def technical_readers_locked():
    target = RUN / 'technical_checks/reader_result.json'
    if target.exists():
        if read(target)['status'] != 'passed':
            raise RuntimeError('Prior reader replay failed; requires investigation')
        if read(target)['freeze_sha256'] != sha(RUN / 'FREEZE.json'):
            raise RuntimeError('Reader replay passed for a different freeze')
        return
    requests = read(RUN / 'technical_checks/reader_requests.json')
    checks = []
    for request in requests:
        record = infer(request, SERVERS[request['server_index']], technical=True)
        baseline = read(REPO / request['baseline'])
        check = {'request_id': request['request_id'], 'server_index': request['server_index'],
                 'matches': {key: record[key] == baseline[key] for key in ['raw_output','ranking','usage','finish_reason','valid','server_identity']},
                 'elapsed_seconds': record['elapsed_seconds']}
        checks.append(check)
        if not all(check['matches'].values()):
            atomic(target, {'status': 'failed', 'checks': checks, 'completed_utc': base.now(),
                            'freeze_sha256': sha(RUN / 'FREEZE.json')})
            raise RuntimeError('Development replay mismatch; no formal readers launched')
    atomic(target, {'status': 'passed', 'checks': checks, 'calls': 6, 'completed_utc': base.now(),
                    'freeze_sha256': sha(RUN / 'FREEZE.json')})


def readers():
    directory = RUN / 'reader'
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / 'RUN.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_freeze()
        technical_readers()
        requests = read(RUN / 'prepared/requests.json')
        if isinstance(requests, dict): requests = requests['requests']
        ordered = sorted(requests, key=lambda r: base.digest(['dispatch', r['request_id']]))
        lanes = [ordered[i::len(SERVERS)] for i in range(len(SERVERS))]
        stopped = threading.Event()
        def lane(index):
            records = []
            try:
                for request in lanes[index]:
                    if stopped.is_set(): break
                    result = infer(request, SERVERS[index])
                    records.append(result)
                    elapsed = [r['elapsed_seconds'] for r in records]
                    atomic(directory / ('progress_' + str(index) + '.json'), {
                        'updated_utc': base.now(), 'server_index': index, 'completed': len(records),
                        'planned': len(lanes[index]), 'seconds_per_call_mean': sum(elapsed)/len(elapsed),
                        'seconds_per_call_recent': sum(elapsed[-20:])/len(elapsed[-20:]),
                        'remaining_seconds_estimate': (len(lanes[index])-len(records))*sum(elapsed[-20:])/len(elapsed[-20:])})
                return records
            except BaseException:
                stopped.set()
                raise
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(lane,i) for i in range(2)]
            results = [r for future in futures for r in future.result()]
        if len(results) != 2520:
            raise RuntimeError('Incomplete reader suite')
        for server in SERVERS: health(server)
        atomic(directory / 'completion.json', {'status': 'complete', 'completed_utc': base.now(),
            'formal_calls': 2520, 'technical_calls': 6, 'physical_reconciled': 2520,
            'server_reconciliation_passed': True,
            'automatic_retries': 0, 'conditions': {c: sum(r['condition']==c for r in results)
                for c in ['LF_hard5','LM_hard5','LDF']},
            'invalid_outputs': sum(not r['valid'] for r in results),
            'confirmation_effects_not_computed': True})


def child(arguments, log_name):
    path = RUN / log_name
    with path.open('a') as log:
        subprocess.run([sys.executable, '-B', '-u', *arguments], cwd=REPO,
                       stdout=log, stderr=subprocess.STDOUT, check=True)


def orchestrate():
    with (RUN / 'ORCHESTRATOR.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify_freeze()
        atomic(RUN / 'STARTED.json', {'pid': os.getpid(), 'started_utc': base.now(), 'host': os.uname().nodename})
        atomic(RUN / 'STATUS.json', {'status': 'running', 'stage': 'technical', 'updated_utc': base.now()})
        try:
            # All readers reuse the original checkpoint and must pass the replay gate.
            technical_readers()
            child(['scripts/run_memory_revision_encoder.py','--mode','technical','--gpu','0'], 'encoder_execution.log')
            atomic(RUN / 'STATUS.json', {'status': 'running', 'stage': 'formal', 'updated_utc': base.now()})
            def encoder_pipeline():
                for phase in ['development','confirmation']:
                    child(['scripts/run_memory_revision_encoder.py','--mode',phase,'--gpu','0'], 'encoder_execution.log')
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                pending = [pool.submit(encoder_pipeline), pool.submit(readers)]
                # Finish independent running work if one fails; never repeat its calls.
                failures = []
                for future in pending:
                    try: future.result()
                    except BaseException as exc: failures.append(str(exc))
                if failures: raise RuntimeError('; '.join(failures))
            verify_freeze()
            child(['scripts/analyze_memory_revision.py','--check-ready'], 'analysis.log')
            child(['scripts/analyze_memory_revision.py','--analyze'], 'analysis.log')
            atomic(RUN / 'STATUS.json', {'status':'complete','updated_utc':base.now(), 'analysis': str(REPORT)})
        except BaseException as exc:
            atomic(RUN / 'STATUS.json', {'status':'stopped','updated_utc':base.now(),
                'error_type':type(exc).__name__,'error':str(exc),'automatic_retry':False})
            raise


def launch():
    with (RUN / 'LAUNCH.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any((RUN / n).exists() for n in ['LAUNCH.json','STARTED.json','background.log']):
            raise RuntimeError('Refusing duplicate launch; inspect existing receipt/status')
        verify_freeze()
        for server in SERVERS: health(server)
        with (RUN / 'background.log').open('x') as log:
            process = subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__)), 'orchestrate'],
                cwd=REPO, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, env={**os.environ, 'OMP_NUM_THREADS':'2',
                    'OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'2','TOKENIZERS_PARALLELISM':'false',
                    'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1'})
        receipt = {'pid':process.pid,'started_utc':base.now(),'host':os.uname().nodename,
            'freeze_sha256':sha(RUN/'FREEZE.json'),'background_log':str(RUN/'background.log'),
            'formal_reader_budget':2520,'technical_reader_budget':6,'writer_budget':0,
            'automatic_analysis':True,'automatic_retry':False}
        atomic(RUN / 'LAUNCH.json', receipt)
        print(json.dumps(receipt),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['freeze','launch','orchestrate','readers','technical-readers','verify'])
    args=parser.parse_args()
    os.chdir(REPO)
    {'freeze':freeze,'launch':launch,'orchestrate':orchestrate,'readers':readers,
     'technical-readers':technical_readers,'verify':verify_freeze}[args.mode]()


if __name__=='__main__': main()
