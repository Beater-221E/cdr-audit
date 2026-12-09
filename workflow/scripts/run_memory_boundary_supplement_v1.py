#!/usr/bin/env python3
"""Follow-up readers only; the original confirmation experiment stays read-only."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import urllib.request

import run_cross_domain_memory_use as base

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/memory_boundary_supplement_v1'
OLD = ROOT / 'runs/cross_domain_memory_use_v1'
ARMS = ('L0', 'LF', 'LM')
CF_SENTENCE = ('Each candidate has a collaborative-filtering score and rank, which are '
               'useful recommendation evidence. ')


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_freeze():
    freeze = read(RUN / 'FREEZE.json')
    for relative, expected in freeze['files'].items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError('Frozen source/input changed: ' + relative)
    return freeze


def payload_for(row, evidence, experiment, model):
    payload = base.reader_payload(row, evidence)
    payload['model'] = model
    if experiment == 'p2_cf_fields':
        if payload['messages'][0]['content'].count(CF_SENTENCE) != 1:
            raise ValueError('Original CF instruction no longer matches')
        payload['messages'][0]['content'] = payload['messages'][0]['content'].replace(CF_SENTENCE, '')
        content = json.loads(payload['messages'][1]['content'])
        content['candidates'] = [{k: v for k, v in c.items() if k not in ('cf_score', 'cf_rank')}
                                 for c in content['candidates']]
        payload['messages'][1]['content'] = base.canonical(content)
    return payload


class AuditedClient(base.LocalClient):
    """Add stable audit headers without changing the original server or payload."""
    def complete_with_id(self, payload, call_id, run_id):
        original_opener = self.opener
        opener = original_opener()
        opener.addheaders = [('X-Experiment-Run', run_id), ('X-Experiment-Client-Call', call_id)]
        # One client instance per request prevents mutable shared-header races.
        client = base.LocalClient(self.base_url, self.timeout)
        client.opener = lambda: opener
        return client.complete(payload)


class TaggedRunner(base.Runner):
    def execute(self, row, condition, payload, additional=None):
        call_id = base.digest({'config_hash': self.config_hash, 'row_hash': row['row_hash'],
                               'condition': condition, 'prompt_hash': base.digest(payload)})
        # Base Runner calls self.client.complete; a thread-local dispatch avoids races.
        self.dispatch.ids.call_id = call_id
        return super().execute(row, condition, payload, additional)


class DispatchClient:
    def __init__(self, url, timeout, run_id):
        self.url, self.timeout, self.run_id = url, timeout, run_id
        self.ids = threading.local()

    def complete(self, payload):
        return AuditedClient(self.url, self.timeout).complete_with_id(payload, self.ids.call_id, self.run_id)


def verify_payloads(rows, writers, experiment, model):
    hashes = []
    for row in rows:
        evidence = {'L0': None, 'LF': row['source_text'], 'LM': writers[row['episode_key']]['summary']}
        for condition in ARMS:
            old = base.reader_payload(row, evidence[condition])
            new = payload_for(row, evidence[condition], experiment, model)
            restored = json.loads(json.dumps(new))
            restored['model'] = old['model']
            if experiment == 'p2_cf_fields':
                content = json.loads(restored['messages'][1]['content'])
                original_content = json.loads(old['messages'][1]['content'])
                assert [x['alias'] for x in content['candidates']] == [x['alias'] for x in original_content['candidates']]
                for c, original in zip(content['candidates'], original_content['candidates']):
                    assert c == {k: original[k] for k in ('alias', 'text')}
                    c.update(cf_score=original['cf_score'], cf_rank=original['cf_rank'])
                restored['messages'][1]['content'] = base.canonical(content)
                restored['messages'][0]['content'] = old['messages'][0]['content']
            assert restored == old
            hashes.append({'episode_key': row['episode_key'], 'condition': condition,
                           'payload_sha256': base.digest(new)})
    return hashes


def reconcile_server(directory, run_id, expected):
    records = [read(p) for p in (directory / 'readers').glob('*.json')]
    server_rows = []
    server_log = Path(expected)
    for line in server_log.open():
        entry = json.loads(line)
        if entry.get('client_run_id') == run_id and entry.get('record_type') == 'physical_completion':
            server_rows.append(entry)
    by_id = {r['client_call_id']: r for r in server_rows}
    if len(server_rows) != len(records) or len(by_id) != len(records):
        raise RuntimeError('Server/client physical completion count mismatch')
    for record in records:
        actual = by_id[record['call_id']]
        if actual['usage'] != record['usage'] or actual['request_id'] != record['response_id']:
            raise RuntimeError('Server/client response identity or usage mismatch')
        if actual['requested'] != record['request_payload']:
            raise RuntimeError('Server/client payload mismatch')
    base.frozen_json(directory / 'server_reconciliation.json', {
        'passed': True, 'physical_completions': len(server_rows), 'client_records': len(records),
        'server_log': str(server_log), 'run_id': run_id, 'checked_utc': base.now()})


def run(experiment, dry_run=False):
    verify_freeze()
    protocol = read(RUN / 'protocol.json')
    spec = protocol['experiments'][experiment]
    model = spec['model']
    base.MODEL = model
    rows = base.prepare_rows(OLD / 'prepared/confirmation.json')
    writers = {r['episode_key']: read(OLD / 'reader/confirmation/writers' / (r['episode_key'] + '.json')) for r in rows}
    assignments = read(OLD / 'reader/confirmation/donors.json')
    for row in rows:
        writer = writers[row['episode_key']]
        if writer['row_hash'] != row['row_hash'] or base.digest(writer['summary']) != writer['summary_hash']:
            raise RuntimeError('Writer/input identity mismatch')
    payloads = verify_payloads(rows, writers, experiment, model)
    directory = RUN / experiment
    directory.mkdir(parents=True, exist_ok=True)
    base.frozen_json(directory / 'payload_manifest.json', payloads)
    if dry_run:
        print(base.canonical({'experiment': experiment, 'offline_payload_checks': len(payloads), 'passed': True}))
        return
    with (directory / 'run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        args = argparse.Namespace(phase='confirmation', base_url=spec['base_url'], timeout=900, workers=4)
        health, identity = base.LocalClient(args.base_url, args.timeout).health()
        for key, wanted in spec['expected_server_identity'].items():
            if identity.get(key) != wanted:
                raise RuntimeError('Unexpected server identity: ' + key)
        config = {'experiment': experiment, 'protocol_sha256': sha(RUN / 'protocol.json'),
                  'freeze_sha256': sha(RUN / 'FREEZE.json'), 'model': model,
                  'server_identity': identity, 'workers': 4, 'timeout': 900,
                  'temperature': 0, 'max_tokens': 256, 'automatic_retries': 0,
                  'reader_system': payload_for(rows[0], None, experiment, model)['messages'][0]['content']}
        config_hash = base.digest(config)
        base.frozen_json(directory / 'run_config.json', {'config': config, 'config_hash': config_hash})
        base.frozen_json(directory / 'health_snapshots' / (base.digest(health) + '.json'), health)
        ledger = base.Ledger(directory / 'requests.jsonl', config_hash)
        runner = TaggedRunner(args, rows, assignments, directory, config_hash, ledger, health, identity)
        run_id = 'memory_boundary_supplement_v1/' + experiment
        runner.dispatch = DispatchClient(args.base_url, args.timeout, run_id)
        runner.client = runner.dispatch
        tasks = []
        for row in rows:
            own = writers[row['episode_key']]
            donor = writers[assignments[row['episode_key']]['donor_episode_key']]
            evidence = {'L0': None, 'LF': row['source_text'], 'LM': own['summary']}
            for condition in [c for c in row['condition_order'] if c in ARMS]:
                extra = {**assignments[row['episode_key']], 'condition_order': [c for c in row['condition_order'] if c in ARMS],
                         'own_summary_fallback': own['summary_fallback'], 'donor_summary_fallback': donor['summary_fallback'],
                         'memory_writer_episode_key': own['episode_key'] if condition == 'LM' else None,
                         'memory_fallback': own['summary_fallback'] if condition == 'LM' else False,
                         'sensitivity_exclude_summary_fallback': own['summary_fallback'] or donor['summary_fallback']}
                tasks.append((row, condition, payload_for(row, evidence[condition], experiment, model), extra))
        # Reject incomplete or failed caches before any new submission.
        for p in (directory / 'readers').glob('*.json'):
            record = read(p)
            if record['call_id'] not in ledger.dones or base.digest(record) != ledger.dones[record['call_id']]['result_hash']:
                raise RuntimeError('Cache integrity failure')
            if record.get('transport_error') or not record.get('physical_usage_known'):
                raise RuntimeError('Previous transport failure requires reconciliation')
        counts = {'completed': 0, 'invalid': 0}

        def status(stage, **extra):
            base.atomic_json(directory / 'STATUS.json', {'stage': stage, 'updated_utc': base.now(),
                             'experiment': experiment, 'planned': len(tasks), **counts, **extra})

        def execute_slice(slice_tasks):
            iterator = iter(slice_tasks)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                active = set()
                for _ in range(4):
                    task = next(iterator, None)
                    if task is not None:
                        active.add(pool.submit(runner.execute, *task))
                while active:
                    done, active = concurrent.futures.wait(active, return_when=concurrent.futures.FIRST_COMPLETED)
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
            execute_slice(tasks[:30])
            if counts['invalid'] >= 3:
                raise RuntimeError('Frozen format gate: at least 3 invalid outputs among first 30 production requests')
            base.frozen_json(directory / 'FORMAT_GATE.json', {'passed': True, 'production_requests': 30,
                              'invalid': counts['invalid'], 'no_quality_metrics_examined': True})
            execute_slice(tasks[30:])
            if len(list((directory / 'readers').glob('*.json'))) != 2520:
                raise RuntimeError('Incomplete experiment')
            _, final_identity = base.LocalClient(args.base_url, args.timeout).health()
            if final_identity != identity:
                raise RuntimeError('Server changed during experiment')
            reconcile_server(directory, run_id, ROOT / spec['server_log'])
            verify_freeze()
            status('readers_complete')
        except Exception as exc:
            status('halted_technical_error', error=type(exc).__name__ + ': ' + str(exc))
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', required=True, choices=('p1_reader_replication', 'p2_cf_fields'))
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    run(args.experiment, args.dry_run)
