#!/usr/bin/env python3
"""Authorized bounded pilot: reuse two verified services; no inference retries."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time
import urllib.request

import run_cross_domain_memory_use as base
import run_memory_revision as legacy

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / 'runs/memory_mechanism_v2/pilot_prepared'
RUN = ROOT / 'runs/memory_mechanism_v2/pilot_runtime'
REPORT = ROOT / 'reports/memory_mechanism_v2'
RUN_ID = 'memory_mechanism_v2/pilot_stage_A'
SERVERS = legacy.SERVERS


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def payload_hash(p):
    return hashlib.sha256(json.dumps(p, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def save(p, obj):
    base.atomic_json(p, obj)


def requests():
    return [json.loads(line) for line in (PREP / 'requests.jsonl').read_text().splitlines() if line]


def validate(text, k, aliases, finish, transport=None):
    errors, ranking = [], []
    try:
        obj = json.loads(text)
        assert isinstance(obj, dict) and set(obj) == {'ranking'}, 'exact key ranking required'
        value = obj['ranking']
        assert isinstance(value, list) and len(value) == k, 'wrong ranking length'
        assert all(isinstance(x, str) for x in value), 'aliases must be strings'
        assert len(set(value)) == k and set(value) <= aliases, 'duplicate or unknown alias'
        ranking = value
    except Exception as e:
        errors.append(str(e))
    if finish != 'stop':
        errors.append('finish_reason_not_stop')
    if transport:
        errors.append('transport_error')
    return {'valid': not errors, 'ranking': ranking if not errors else [], 'validation_errors': errors}


def check_freeze():
    frozen = read(RUN / 'FREEZE.json')
    for rel, digest in frozen['files'].items():
        assert sha(ROOT / rel) == digest, 'Changed frozen input/code: ' + rel
    auth = read(RUN / 'AUTHORIZATION.json')
    assert auth['authorized_reader_cap'] == 376 and auth['new_writer_cap'] == 0
    return frozen


def preflight():
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / 'FREEZE.json').exists():
        check_freeze()
        print('Existing execution freeze verified; no inference', flush=True)
        return
    auth = read(RUN / 'AUTHORIZATION.json')
    assert auth['authorized_reader_cap'] == 376
    rr = requests()
    assert len(rr) == 376 and len({r['call_id'] for r in rr}) == 376
    for rel, digest in read(PREP / 'input_manifest.json').items():
        assert sha(ROOT / rel) == digest, 'Preparation input changed: ' + rel
    healths = []
    for s in SERVERS:
        health, identity = legacy.health(s)
        healths.append({'server': s, 'health': health, 'identity': identity,
                        'log_start_offset': (ROOT / s['log']).stat().st_size})
    assert healths[0]['identity'] == healths[1]['identity']
    from transformers import AutoTokenizer
    model = ROOT / 'data/models/Qwen2.5-7B-Instruct'
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    assert hashlib.sha256(tok.chat_template.encode()).hexdigest() == healths[0]['identity']['chat_template_sha256']
    context = read(model / 'config.json')['max_position_embeddings']
    lengths = []
    for r in rr:
        assert r['request_sha256'] == payload_hash(r['payload'])
        tokens = tok.apply_chat_template(r['payload']['messages'], tokenize=True, add_generation_prompt=True, return_dict=False)
        assert isinstance(tokens, list) and all(type(v) is int for v in tokens)
        assert len(tokens) + r['payload']['max_tokens'] <= context
        lengths.append({'call_id': r['call_id'], 'prompt_tokens': len(tokens), 'context': context})
    save(RUN / 'PREFLIGHT.json', {'status': 'PASS', 'new_model_calls': 0,
         'healths': healths, 'requests': len(rr), 'prompt_min': min(v['prompt_tokens'] for v in lengths),
         'prompt_max': max(v['prompt_tokens'] for v in lengths), 'token_lengths': lengths,
         'workers': 2, 'one_request_per_verified_service': True, 'created_utc': base.now()})
    files = [p for p in PREP.iterdir() if p.is_file()] + [RUN / 'AUTHORIZATION.json', RUN / 'PREFLIGHT.json']
    files += [ROOT / p for p in ['scripts/run_memory_measurement_pilot_v2.py',
               'scripts/prepare_memory_measurement_pilot_v2.py', 'scripts/run_memory_revision.py',
               'scripts/run_cross_domain_memory_use.py', 'integrations/interecagent/serve_local.py']]
    save(RUN / 'FREEZE.json', {'created_utc': base.now(), 'reader_cap': 376, 'technical_cap': 16,
         'formal_cap': 360, 'automatic_retries': 0, 'files': {str(p.relative_to(ROOT)): sha(p) for p in files}})
    print(json.dumps({'status': 'PREFLIGHT_PASS', 'inference_calls': 0,
                      'prompt_max': max(v['prompt_tokens'] for v in lengths), 'workers': 2}), flush=True)


def infer(r, server_index):
    server = SERVERS[server_index]
    path = RUN / 'records' / (r['call_id'] + '.json')
    start = RUN / 'started' / (r['call_id'] + '.json')
    done = RUN / 'done' / (r['call_id'] + '.json')
    if path.exists() and done.exists():
        record = read(path)
        assert sha(path) == read(done)['sha256'] and record['request_sha256'] == r['request_sha256']
        assert record['physical_reconciled']
        return record
    if start.exists() or path.exists() or done.exists():
        raise RuntimeError('Unknown previous execution; never retry ' + r['call_id'])
    _, identity = legacy.health(server)
    offset = (ROOT / server['log']).stat().st_size
    start.parent.mkdir(parents=True, exist_ok=True)
    with start.open('x') as f:
        json.dump({'call_id': r['call_id'], 'request_sha256': r['request_sha256'],
                   'server_index': server_index, 'log_offset': offset, 'started_utc': base.now(),
                   'freeze_sha256': sha(RUN / 'FREEZE.json')}, f)
    before = time.monotonic()
    record = {k: v for k, v in r.items() if k != 'payload'}
    record.update(server_index=server_index, server_identity=identity, request_payload=r['payload'],
                  physical_server_log=server['log'], physical_log_offset=offset,
                  transport_error=None, physical_reconciled=False)
    req = urllib.request.Request(server['url'] + '/v1/chat/completions',
          data=json.dumps(r['payload'], ensure_ascii=False, separators=(',', ':')).encode(), method='POST',
          headers={'Content-Type': 'application/json', 'X-Experiment-Run': RUN_ID,
                   'X-Experiment-Client-Call': r['call_id']})
    try:
        with base.LocalClient.opener().open(req, timeout=600) as response:
            raw = response.read().decode()
            status = response.status
        save(RUN / 'responses' / (r['call_id'] + '.json'), {'raw_response': raw, 'http_status': status,
             'request_sha256': r['request_sha256'], 'received_utc': base.now()})
        body = json.loads(raw)
        assert status == 200 and len(body['choices']) == 1
        choice = body['choices'][0]
        record.update(http_status=status, raw_response=raw, raw_output=choice['message']['content'],
                      finish_reason=choice.get('finish_reason'), usage=body['usage'],
                      response_id=body['id'], response_model=body['model'])
        aliases = {c['alias'] for c in json.loads(r['payload']['messages'][1]['content'])['candidates']}
        record.update(validate(record['raw_output'], r['requested_k'], aliases, record['finish_reason']))
        log_entries = []
        with (ROOT / server['log']).open('rb') as f:
            f.seek(offset)
            for line in f:
                if line.strip():
                    log_entries.append(json.loads(line))
        receipts = [x for x in log_entries if x.get('record_type') == 'physical_completion' and x.get('request_id') == body['id']]
        assert len(receipts) == 1, 'Physical receipt not unique'
        receipt = receipts[0]
        assert receipt['client_run_id'] == RUN_ID and receipt['client_call_id'] == r['call_id']
        assert receipt['requested'] == r['payload'] and receipt['returned_content'] == record['raw_output']
        assert receipt['usage'] == record['usage'] and receipt['finish_reason'] == record['finish_reason']
        record.update(server_receipt=receipt, physical_reconciled=True)
    except Exception as e:
        record.update(transport_error=str(e), valid=False, ranking=[], validation_errors=['execution_or_receipt_error'])
        record.setdefault('raw_output', '')
        record.setdefault('finish_reason', None)
        record.setdefault('http_status', None)
        record.setdefault('usage', None)
        record.update(elapsed_seconds=time.monotonic()-before, completed_utc=base.now())
        save(path, record)
        raise
    record.update(elapsed_seconds=time.monotonic()-before, completed_utc=base.now())
    save(path, record)
    save(done, {'call_id': r['call_id'], 'sha256': sha(path), 'physical_reconciled': True})
    return record


def reconciliation():
    pre = read(RUN / 'PREFLIGHT.json')
    records = [read(p) for p in (RUN / 'records').glob('*.json')]
    physical = []
    for hs in pre['healths']:
        with (ROOT / hs['server']['log']).open('rb') as f:
            f.seek(hs['log_start_offset'])
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get('record_type') == 'physical_completion' and r.get('client_run_id') == RUN_ID:
                    physical.append(r)
    assert len(physical) == len(records) == len({r['client_call_id'] for r in physical})
    assert {r['call_id'] for r in records} == {r['client_call_id'] for r in physical}
    assert all(r['physical_reconciled'] for r in records)
    save(RUN / 'SERVER_RECONCILIATION.json', {'status': 'PASS', 'physical_completions': len(physical),
         'client_records': len(records), 'unique_client_calls': len(physical), 'checked_utc': base.now()})


def run():
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / 'EXECUTION.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_freeze()
        previous = read(RUN / 'STATUS.json') if (RUN / 'STATUS.json').exists() else {}
        if previous.get('status', '').startswith('STOP') or previous.get('status') == 'FIRST_STAGE_EXECUTED':
            raise RuntimeError('Terminal stage already recorded; do not relaunch')
        rr = requests()
        completed = 0
        all_records = []
        try:
            for stage in ['technical', 'format']:
                tasks = [r for r in rr if r['stage'] == stage]
                for start in range(0, len(tasks), 2):
                    batch = tasks[start:start+2]
                    assert len(list((RUN / 'started').glob('*.json'))) + sum(not (RUN/'started'/(r['call_id']+'.json')).exists() for r in batch) <= 376
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                        records = list(pool.map(lambda item: infer(item[1], item[0]), enumerate(batch)))
                    all_records.extend(records)
                    completed += len(records)
                    state = {'status': 'RUNNING', 'stage': stage, 'completed': completed,
                             'stage_completed': start+len(batch), 'stage_planned': len(tasks),
                             'reader_cap': 376, 'new_writer_calls': 0, 'updated_utc': base.now()}
                    save(RUN / 'STATUS.json', state)
                    print(json.dumps(state), flush=True)
                    if stage == 'technical' and not all(r['valid'] for r in records):
                        reconciliation()
                        state['status'] = 'STOP_TECHNICAL_FAILED'
                        save(RUN / 'STATUS.json', state)
                        return
                if stage == 'technical':
                    assert len(all_records) == 16 and all(r['valid'] for r in all_records)
                    save(RUN / 'TECHNICAL_GATE.json', {'status': 'PASS', 'valid': 16, 'planned': 16, 'model_calls': 16})
            check_freeze()
            reconciliation()
            for server in SERVERS:
                legacy.health(server)
            save(RUN / 'STATUS.json', {'status': 'FIRST_STAGE_EXECUTED', 'completed': 376,
                 'technical': 16, 'formal': 360, 'new_writer_calls': 0, 'format_gate': 'PENDING_INDEPENDENT_ANALYSIS',
                 'completed_utc': base.now()})
        except Exception as e:
            save(RUN / 'STATUS.json', {'status': 'STOP_EXECUTION_ERROR', 'error': str(e),
                 'started_calls': len(list((RUN / 'started').glob('*.json'))),
                 'recorded_calls': len(list((RUN / 'records').glob('*.json'))), 'updated_utc': base.now()})
            raise


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['preflight', 'run'])
    args = p.parse_args()
    preflight() if args.command == 'preflight' else run()
