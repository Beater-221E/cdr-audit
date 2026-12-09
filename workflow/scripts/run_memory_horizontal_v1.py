#!/usr/bin/env python3
"""Frozen horizontal checks; one process/stage, no automatic model retries."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

import run_cross_domain_memory_use as base
from run_memory_boundary_supplement_v1 import TaggedRunner, DispatchClient

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/memory_horizontal_v1'
OLD = ROOT / 'runs/cross_domain_memory_use_v1'
QWEN = 'Qwen2.5-7B-Instruct'
MISTRAL = 'Mistral-7B-Instruct-v0.3'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    from run_memory_boundary_supplement_v1 import verify_freeze
    verify_freeze()
    frozen = read(RUN / 'FREEZE.json')
    for name, expected in frozen['files'].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError('Horizontal frozen file changed: ' + name)
    return read(RUN / 'protocol.json')


def input_path(experiment):
    if experiment == 'alt_writer':
        return OLD / 'prepared/confirmation.json'
    return RUN / 'new_domain/prepared/confirmation.json'


def verify_inputs(experiment):
    path = RUN / experiment / 'INPUT_FREEZE.json'
    frozen = read(path)
    for name, expected in frozen['files'].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError('Frozen horizontal input changed: ' + name)
    rows = base.prepare_rows(input_path(experiment))
    if len(rows) != frozen['n_users'] or len({r['user_id'] for r in rows}) != len(rows):
        raise RuntimeError('Input count or unique-user mismatch')
    return rows


def stage_spec(protocol, experiment, stage):
    result = dict(protocol['qwen'])
    if experiment == 'alt_writer' and stage == 'writer':
        result = dict(protocol['mistral_writer'])
    return result


def reconcile(directory, stage, run_id, server_log):
    records = [read(p) for p in sorted((directory / ('writers' if stage == 'writer' else 'readers')).glob('*.json'))]
    actual = []
    with Path(server_log).open() as handle:
        for line in handle:
            entry = json.loads(line)
            if entry.get('client_run_id') == run_id and entry.get('record_type') == 'physical_completion':
                actual.append(entry)
    lookup = {r['client_call_id']: r for r in actual}
    if len(actual) != len(records) or len(lookup) != len(records):
        raise RuntimeError('Physical completion/client count mismatch')
    for record in records:
        server = lookup[record['call_id']]
        if (server['usage'] != record['usage'] or server['request_id'] != record['response_id']
                or server['requested'] != record['request_payload']):
            raise RuntimeError('Physical completion identity/payload/usage mismatch')
    base.frozen_json(directory / 'SERVER_RECONCILIATION.json', {
        'passed': True, 'checked_utc': base.now(), 'run_id': run_id,
        'server_log': str(server_log), 'physical_completions': len(actual), 'client_records': len(records),
        'response_ids_sha256': base.digest(sorted(r['response_id'] for r in records))})


def make_tasks(rows, experiment, stage):
    if stage == 'writer':
        return [(row, 'M', base.writer_payload(row), {}) for row in rows]
    for name in ('FINISHED.json', 'SERVER_RECONCILIATION.json'):
        if read(RUN / experiment / 'writer' / name).get('passed') is not True:
            raise RuntimeError('Complete, reconciled writer stage required before reader')
    writer_directory = RUN / experiment / 'writer'
    writer_config = read(writer_directory / 'RUN_CONFIG.json')
    if base.digest(writer_config['config']) != writer_config['config_hash']:
        raise RuntimeError('Writer configuration hash mismatch')
    writer_ledger = base.Ledger(writer_directory / 'requests.jsonl', writer_config['config_hash'])
    if len(writer_ledger.dones) != len(rows) or len(list((writer_directory / 'writers').glob('*.json'))) != len(rows):
        raise RuntimeError('Writer record/ledger population mismatch')
    writers = {row['episode_key']: read(RUN / experiment / 'writer/writers' / (row['episode_key'] + '.json')) for row in rows}
    hashes = []
    tasks = []
    for row in rows:
        writer = writers[row['episode_key']]
        if (writer.get('config_hash') != writer_config['config_hash']
                or writer.get('call_id') not in writer_ledger.dones
                or writer_ledger.dones[writer['call_id']]['result_hash'] != base.digest(writer)
                or writer.get('transport_error') or not writer.get('physical_usage_known')):
            raise RuntimeError('Writer result changed after its completed request')
        if writer['row_hash'] != row['row_hash'] or base.digest(writer['summary']) != writer['summary_hash']:
            raise RuntimeError('Writer/input mismatch')
        hashes.append({'episode_key': row['episode_key'], 'summary_hash': writer['summary_hash'],
                       'writer_result_sha256': sha(RUN / experiment / 'writer/writers' / (row['episode_key'] + '.json'))})
        arms = ['LM'] if experiment == 'alt_writer' else [c for c in row['condition_order'] if c in ('L0', 'LF', 'LM')]
        evidence = {'L0': None, 'LF': row['source_text'], 'LM': writer['summary']}
        for arm in arms:
            payload = base.reader_payload(row, evidence[arm])
            extra = {'own_summary_fallback': writer['summary_fallback'],
                     'memory_fallback': writer['summary_fallback'] if arm == 'LM' else False,
                     'memory_writer_episode_key': row['episode_key'] if arm == 'LM' else None,
                     'memory_summary_hash': writer['summary_hash'] if arm == 'LM' else None,
                     'condition_order': arms}
            tasks.append((row, arm, payload, extra))
    base.frozen_json(RUN / experiment / 'SUMMARY_FREEZE.json', hashes)
    return tasks


def token_audit(tasks, spec, directory):
    from transformers import AutoTokenizer
    folder = MISTRAL + '-pinned' if spec['model'] == MISTRAL else QWEN
    model_path = ROOT / 'data/models' / folder
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    context = read(model_path / 'config.json')['max_position_embeddings']
    template_hash = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
    if template_hash != spec['expected_server_identity']['chat_template_sha256']:
        raise RuntimeError('Local tokenizer differs from frozen service tokenizer')
    lengths = []
    for row, arm, payload, _ in tasks:
        ids = tokenizer.apply_chat_template(payload['messages'], tokenize=True,
                                             add_generation_prompt=True, return_dict=False)
        if not isinstance(ids, list) or any(type(x) is not int for x in ids):
            raise TypeError('Native template did not produce a flat token list')
        if len(ids) + payload['max_tokens'] > context:
            raise RuntimeError('Context overflow; automatic truncation forbidden')
        lengths.append(len(ids))
    base.frozen_json(directory / 'TOKEN_AUDIT.json', {
        'requests': len(tasks), 'model_context': context, 'truncated_tokens': 0,
        'min_prompt_tokens': min(lengths), 'max_prompt_tokens': max(lengths),
        'mean_prompt_tokens': sum(lengths) / len(lengths), 'chat_template_sha256': template_hash})


def run(experiment, stage, dry_run=False):
    protocol = verify()
    rows = verify_inputs(experiment)
    spec = stage_spec(protocol, experiment, stage)
    # The base validator uses a module constant. Each stage is a separate process;
    # no thread ever changes this value while requests are active.
    base.MODEL = spec['model']
    tasks = make_tasks(rows, experiment, stage)
    directory = RUN / experiment / stage
    directory.mkdir(parents=True, exist_ok=True)
    payloads = [{'episode_key': r['episode_key'], 'condition': c, 'payload_sha256': base.digest(p)}
                for r, c, p, _ in tasks]
    base.frozen_json(directory / 'PAYLOAD_MANIFEST.json', payloads)
    token_audit(tasks, spec, directory)
    if dry_run:
        print(base.canonical({'passed': True, 'experiment': experiment, 'stage': stage,
                              'offline_payload_checks': len(tasks), 'model_calls': 0}), flush=True)
        return
    with (directory / 'run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Serialize all new requests to the existing Qwen service. This lock is
        # shared across pods through the project filesystem.
        service_lock = None
        if spec['model'] == QWEN:
            service_lock = (RUN / 'qwen_service.lock').open('a')
            fcntl.flock(service_lock.fileno(), fcntl.LOCK_EX)
        try:
            _run_locked(protocol, rows, tasks, experiment, stage, spec, directory)
        finally:
            if service_lock is not None:
                service_lock.close()


def _run_locked(protocol, rows, tasks, experiment, stage, spec, directory):
    args = argparse.Namespace(phase='confirmation', base_url=spec['base_url'], timeout=900, workers=4)
    health, identity = base.LocalClient(args.base_url, args.timeout).health()
    if identity != spec['expected_server_identity']:
        raise RuntimeError('Unexpected model server identity')
    config = {'experiment': experiment, 'stage': stage, 'model': spec['model'],
              'protocol_sha256': sha(RUN / 'protocol.json'), 'freeze_sha256': sha(RUN / 'FREEZE.json'),
              'input_freeze_sha256': sha(RUN / experiment / 'INPUT_FREEZE.json'),
              'server_identity': identity, 'workers': 4, 'timeout': 900, 'automatic_retries': 0,
              'payload_manifest_sha256': sha(directory / 'PAYLOAD_MANIFEST.json')}
    config_hash = base.digest(config)
    base.frozen_json(directory / 'RUN_CONFIG.json', {'config': config, 'config_hash': config_hash})
    base.frozen_json(directory / 'health_snapshots' / (base.digest(health) + '.json'), health)
    ledger = base.Ledger(directory / 'requests.jsonl', config_hash)
    runner = TaggedRunner(args, rows, {}, directory, config_hash, ledger, health, identity)
    run_id = 'memory_horizontal_v1/' + experiment + '/' + stage
    runner.dispatch = DispatchClient(args.base_url, args.timeout, run_id)
    runner.client = runner.dispatch
    for path in list((directory / 'writers').glob('*.json')) + list((directory / 'readers').glob('*.json')):
        record = read(path)
        if record['call_id'] not in ledger.dones or ledger.dones[record['call_id']]['result_hash'] != base.digest(record):
            raise RuntimeError('Cache/ledger integrity mismatch')
        if record.get('transport_error') or not record.get('physical_usage_known'):
            raise RuntimeError('Previous ambiguous/failed request: manual reconciliation required')
    counts = {'completed': 0, 'invalid': 0}

    def status(state, **extra):
        base.atomic_json(directory / 'STATUS.json', {'stage': state, 'experiment': experiment,
                         'request_stage': stage, 'updated_utc': base.now(), 'planned': len(tasks), **counts, **extra})

    def execute(items):
        iterator = iter(items)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            active = set()
            for _ in range(4):
                task = next(iterator, None)
                if task is not None:
                    active.add(pool.submit(runner.execute, *task))
            while active:
                done, active = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
                # Inspect all completions before submitting any successor.
                results = [future.result() for future in done]
                for result in results:
                    counts['completed'] += 1
                    counts['invalid'] += int(not result['valid'])
                status('running')
                for _ in results:
                    task = next(iterator, None)
                    if task is not None:
                        active.add(pool.submit(runner.execute, *task))

    try:
        status('running')
        gate_size = min(30, len(tasks))
        execute(tasks[:gate_size])
        # Writer failures are scientific pipeline outcomes and use the original
        # raw-fact fallback; do not tune/rewrite them to make a format gate pass.
        if stage == 'reader' and counts['invalid'] >= 3:
            raise RuntimeError('Predeclared reader format gate: >=3 invalid among first <=30 calls')
        base.frozen_json(directory / 'FORMAT_GATE.json', {
            'passed': True, 'production_requests': gate_size, 'invalid': counts['invalid'],
            'writer_gate': 'no format-based exclusion; all failures retain original F fallback',
            'no_quality_metrics_examined': True})
        execute(tasks[gate_size:])
        files = list((directory / ('writers' if stage == 'writer' else 'readers')).glob('*.json'))
        if len(files) != len(tasks) or len(ledger.dones) != len(tasks):
            raise RuntimeError('Incomplete or extra records')
        _, ending = base.LocalClient(args.base_url, args.timeout).health()
        if ending != identity:
            raise RuntimeError('Model server changed during stage')
        reconcile(directory, stage, run_id, ROOT / spec['server_log'])
        verify()
        verify_inputs(experiment)
        base.frozen_json(directory / 'FINISHED.json', {'passed': True, 'finished_utc': base.now(),
                         'n_users': len(rows), 'model_calls': len(tasks), **counts})
        status('complete')
    except Exception as exc:
        status('halted_technical_error', error=type(exc).__name__ + ': ' + str(exc))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True, choices=('new_domain', 'alt_writer'))
    parser.add_argument('--stage', required=True, choices=('writer', 'reader'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    run(args.experiment, args.stage, args.dry_run)
