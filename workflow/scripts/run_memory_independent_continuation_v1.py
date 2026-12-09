#!/usr/bin/env python3
"""Explicit, bounded continuation after a synthetic-control format halt.

Never modifies the original run. Reuses its frozen inference and receipt code.
"""
from __future__ import annotations
import argparse
from collections import Counter
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_memory_independent_v1 as r

ORIGINAL = ROOT / 'runs/memory_independent_confirmation_v1'
RUN = ROOT / 'runs/memory_independent_continuation_v1'
RUN_ID = 'memory_independent_continuation_v1'
SCRIPT = Path(__file__).resolve()
ANALYZER = ROOT / 'scripts/analyze_memory_independent_continuation_v1.py'
OLD_FREEZE_SHA = '60a7b81ef749a7bcf5f9ad5b1fcaba3eb7f8075d9cb8ce2510552e622956f3fa'


def original_check():
    assert r.sha(ORIGINAL / 'FREEZE.json') == OLD_FREEZE_SHA
    for p, h in r.read(ORIGINAL / 'FREEZE.json')['files'].items():
        assert r.sha(ROOT / p) == h, 'Original frozen file changed: ' + p
    assert r.read(ORIGINAL / 'STATUS.json')['status'] == 'HALTED'
    for stage in ['qwen_technical', 'writer_m1', 'writer_rewrite', 'qwen_core']:
        assert r.read(ORIGINAL / 'stages' / (stage + '.result.json'))['passed']
    assert not r.read(ORIGINAL / 'stages/positive.result.json')['passed']
    attempts = [json.loads(x) for x in (ORIGINAL / 'attempts.jsonl').read_text().splitlines()]
    recs = [r.read(p) for p in (ORIGINAL / 'records').glob('*.json')]
    ids = {x['call_id'] for x in attempts}
    assert len(ids) == len(attempts) == len(recs) == 1986
    assert ids == {x['call_id'] for x in recs}
    assert all(x.get('physical_record_reconciled') and not x.get('execution_unknown') for x in recs)
    assert not (ORIGINAL / 'stages/layout.result.json').exists()
    assert not (ORIGINAL / 'stages/mistral_core.result.json').exists()
    return attempts


def configure():
    r.RUN = RUN
    r.RUN_ID = RUN_ID
    r.audit.RUN_ID = RUN_ID
    r.MSERVERS = [{'url': f'http://127.0.0.1:{18120+2*g}',
                  'log': f'runs/{RUN_ID}/mistral_server_gpu{g}/requests.jsonl'} for g in (0, 1)]


def gpu_memory():
    return {g: int(subprocess.check_output(['nvidia-smi', '-i', str(g),
        '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip()) for g in (0, 1)}


def positive_v2():
    rows = []
    colors = [('red', 'blue'), ('green', 'black'), ('white', 'pink'), ('blue', 'green'), ('black', 'red')]
    for i in range(95):
        good, other = colors[i % 5]
        # All ten compatible items start outside the CF top ten; the two arms
        # see identical candidate scores, aliases and order.
        good_ranks = set(sorted(range(11, 51), key=lambda j: r.digest(['positive-v2-rank', 20261117, i, j]))[:10])
        aliases = sorted(range(50), key=lambda j: r.digest(['positive-v2-alias', 20261117, i, j]))
        candidates = []
        for rank in range(1, 51):
            color = good if rank in good_ranks else other
            candidates.append({'alias': f'X{aliases[rank-1]+1:03}', 'cf_score': round(1-rank/100, 4),
                'cf_rank': rank, 'text': f'Title: Document folder, {color}; Category: Office folders; Brand: Example; Color: {color}'})
        matching = [c['alias'] for c in candidates if c['cf_rank'] in good_ranks]
        assert len(matching) == 10 and len(set(matching)) == 10
        rows.append({'user_id': f'synthetic-v2-{i:03}', 'target_domain': 'Office_Products',
            'candidates': candidates, 'matching_aliases': matching,
            'matching': f'The user explicitly stated a preference for {good} office supplies and a dislike of {other} office supplies.',
            'mismatching': f'The user explicitly stated a preference for {other} office supplies and a dislike of {good} office supplies.'})
    return rows


def prepare():
    assert socket.gethostname() == 'user-1928703', 'Preflight on the existing GPU pod'
    assert not (RUN / 'FREEZE.json').exists() and not (RUN / 'LAUNCH.json').exists()
    original_check()
    with (ORIGINAL / 'WORKFLOW.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        health = {}
        old_ids = r.read(ORIGINAL / 'stages/qwen_core.servers.json')['identities']
        for i, server in enumerate(r.SERVERS):
            h, identity = r.health(server)
            assert identity == old_ids[i], 'Resident Qwen service changed'
            health[server['url'].rsplit(':', 1)[1]] = h
        memory = gpu_memory()
        assert all(v >= 23500 for v in memory.values()), 'Insufficient spare memory for planned Mistral replicas'
        for port in [18120, 18122]:
            with socket.socket() as sock:
                sock.bind(('127.0.0.1', port))
        configure()
        r.frozen(RUN / 'resource_preflight.json', {'utc': r.now(), 'host': socket.gethostname(),
            'free_MiB': memory, 'required_MiB_per_gpu': 23500, 'health': health,
            'existing_services_stopped': False, 'original_workflow_lock_acquired': True})
        rows = r.read(ORIGINAL / 'prepared/confirmation.json')
        texts = r.read(ORIGINAL / 'source_texts.json')
        assert len(rows) == 196 and len(texts) == 196
        qt, mt = r.tok_load(), r.tok_load(r.MISTRAL)
        originals = r.read(ORIGINAL / 'layout_requests.json')
        layout = [r.request({'user_id': x['user_id'], 'target_domain': x['target_domain']},
                           x['arm'], x['payload'], 'layout') for x in originals]
        assert len(layout) == 392
        for a, b in zip(originals, layout):
            assert a['payload'] == b['payload'] and a['request_sha256'] == b['request_sha256']
        cases = positive_v2()
        pos = [r.request(row, arm, r.payload(row, row[key]), 'positive_v2')
               for row in cases for arm, key in [('MATCH', 'matching'), ('MISMATCH', 'mismatching')]]
        r.frozen(RUN / 'positive_control_v2/cases.json', cases)
        stage_requests = {'layout': (layout, qt), 'mistral_technical': (r.technical(rows, r.MISTRAL), mt),
                          'mistral_core': (r.readers(rows, texts, r.MISTRAL), mt), 'positive_v2': (pos, qt)}
        for name, (requests, tok) in stage_requests.items():
            r.make_stage(name, requests, tok)
        all_req = [x for requests, _ in stage_requests.values() for x in requests]
        assert len(all_req) == len({x['call_id'] for x in all_req}) == 1970
        oldids = {json.loads(x)['call_id'] for x in (ORIGINAL / 'attempts.jsonl').read_text().splitlines()}
        assert not oldids.intersection(x['call_id'] for x in all_req)
        core = stage_requests['mistral_core'][0]
        by = {(x['user_id'], x['arm']): x for x in core}
        for row in rows:
            assert by[(row['user_id'], 'M1')]['request_sha256'] == by[(row['user_id'], 'M1r')]['request_sha256']
        protocol = r.read(ORIGINAL / 'protocol.json')
        protocol.update(schema=RUN_ID, original_run=str(ORIGINAL.relative_to(ROOT)),
            original_freeze_sha256=OLD_FREEZE_SHA,
            authorization='User requested completion of remaining necessary experiments on 2026-11-16.',
            caps={'writer': 0, 'qwen_reader': 582, 'mistral_reader': 1388, 'encoder': 0, 'automatic_retries': 0},
            order=['layout', 'mistral_technical', 'mistral_core', 'positive_v2'],
            stages=['Qwen whitespace layout392', 'Mistral technical16 + core1372', 'Revised synthetic positive190', 'Final offline reconciliation and analysis'],
            original_calls_retained=1986, remaining_calls=1970, cumulative_cap=3956,
            positive_control={'version': 2, 'cases': 95, 'calls': 190,
                'primary': 'Mean paired MATCH-minus-MISMATCH fraction of top10 in the fixed ten-item group',
                'ci': '10000 case bootstrap draws, seed20261117,95%; strict-zero and common-valid',
                'selection': '95 deterministic cases, 19 per attribute pair; no outcome selection',
                'candidate_change': '10 compatible and40 incompatible candidates, all ten compatible initially outside CFtop10',
                'scope': 'Synthetic preference responsiveness, not real-user accuracy or memory factuality',
                'old_control': '10 old calls, including5 invalid, remain unmodified and unpooled',
                'passing_effect_threshold': None},
            amendment={'reason': 'Original single-compatible-item synthetic design triggered exact-ten compliance failure. Completed Qwen results remain intact. Unexecuted independent branches are retained; revised synthetic control is run last.',
                       'old_global_stop_preserved': True, 'new_stage_gates': 'Original technical/invalid/transport gates remain in force for every new stage; no auto-resume after a new failure.',
                       'no_new_writers_or_encoders': True})
        r.frozen(RUN / 'protocol.json', protocol)
        files = dict(r.read(ORIGINAL / 'FREEZE.json')['files'])
        for p in [ORIGINAL / 'FREEZE.json', ORIGINAL / 'STATUS.json', ORIGINAL / 'source_texts.json',
                  ORIGINAL / 'writer_fallbacks.json', ORIGINAL / 'attempts.jsonl', SCRIPT, ANALYZER,
                  RUN / 'INTENT.json', RUN / 'resource_preflight.json', RUN / 'protocol.json',
                  RUN / 'positive_control_v2/cases.json']:
            files[str(p.relative_to(ROOT))] = r.sha(p)
        for p in (RUN / 'stages').glob('*.json'):
            files[str(p.relative_to(ROOT))] = r.sha(p)
        r.frozen(RUN / 'FREEZE.json', {'created_utc': r.now(), 'files': files})
        r.verify()
        r.save(RUN / 'STATUS.json', {'status': 'PREPARED_NOT_LAUNCHED', 'utc': r.now(), 'remaining_calls': 1970})
        print(json.dumps({'status': 'PREPARED', 'remaining_calls': 1970, 'free_MiB': memory,
                          'freeze': r.sha(RUN / 'FREEZE.json')}), flush=True)


def start_mistral():
    memory = gpu_memory()
    assert all(v >= 23500 for v in memory.values()), f'Insufficient spare memory: {memory}'
    for port in [18120, 18122]:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', port))
    r.frozen(RUN / 'MISTRAL_ADMISSION.json', {'free_MiB': memory, 'utc': r.now(), 'no_existing_process_stopped': True})
    owned = []
    try:
        for gpu in [0, 1]:
            with (RUN / f'mistral_server_gpu{gpu}.log').open('xb') as log:
                owned.append(subprocess.Popen([sys.executable, '-B', '-u', str(SCRIPT), '--mistral-server', '--gpu', str(gpu)],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        r.frozen(RUN / 'MISTRAL_PROCESS.json', {'pids': [p.pid for p in owned], 'owned_by': RUN_ID, 'utc': r.now()})
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            if any(p.poll() is not None for p in owned):
                raise RuntimeError('Owned Mistral server exited during loading')
            try:
                if all(r.health(s)[0]['model'] == r.MISTRAL for s in r.MSERVERS):
                    return owned
            except Exception:
                pass
            time.sleep(5)
        raise TimeoutError('Mistral model loading timed out')
    except Exception:
        stop_owned(owned)
        raise


def stop_owned(processes):
    for p in processes:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=30)


def analyze():
    subprocess.run([sys.executable, '-B', str(ANALYZER)], cwd=ROOT, check=True)


def worker():
    configure()
    with (RUN / 'WORKFLOW.lock').open('a') as lock, (ORIGINAL / 'WORKFLOW.lock').open('a') as oldlock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(oldlock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        owned = []
        try:
            original_check()
            r.verify()
            assert not (RUN / 'attempts.jsonl').exists(), 'No automatic resume or replay'
            qt = r.tok_load()
            r.dispatch('layout', r.read(RUN / 'stages/layout.json'), r.SERVERS, qt)
            analyze()
            r.save(RUN / 'STATUS.json', {'status': 'LOADING_MISTRAL', 'utc': r.now()})
            owned = start_mistral()
            mt = r.tok_load(r.MISTRAL)
            r.dispatch('mistral_technical', r.read(RUN / 'stages/mistral_technical.json'), r.MSERVERS, mt, technical=True)
            r.dispatch('mistral_core', r.read(RUN / 'stages/mistral_core.json'), r.MSERVERS, mt)
            stop_owned(owned)
            owned = []
            analyze()
            r.dispatch('positive_v2', r.read(RUN / 'stages/positive_v2.json'), r.SERVERS, qt)
            analyze()
            r.verify()
            r.save(RUN / 'STATUS.json', {'status': 'COMPLETED', 'utc': r.now(), 'automatic_retries': 0,
                'original_status_unchanged': 'HALTED', 'continuation_calls': dict(r.DISPATCHED)})
        except Exception as exc:
            r.save(RUN / 'STATUS.json', {'status': 'HALTED', 'utc': r.now(), 'error': repr(exc), 'automatic_retries': 0})
            try:
                analyze()
            except Exception as secondary:
                print('Analysis failure:', repr(secondary), flush=True)
            raise
        finally:
            stop_owned(owned)


def launch():
    assert socket.gethostname() == 'user-1928703'
    configure()
    original_check()
    r.verify()
    assert not (RUN / 'LAUNCH.json').exists() and not (RUN / 'attempts.jsonl').exists()
    r.audit.exclusive_json(RUN / 'LAUNCH.json', {'status': 'RESERVED', 'utc': r.now()})
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    with (RUN / 'background.log').open('xb') as log:
        p = subprocess.Popen([sys.executable, '-B', '-u', str(SCRIPT), '--worker'], cwd=ROOT, env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    receipt = {'status': 'LAUNCHED', 'pid': p.pid, 'host': socket.gethostname(), 'utc': r.now(),
               'remaining_calls': 1970, 'total_budget': 3956, 'freeze_sha256': r.sha(RUN / 'FREEZE.json')}
    r.save(RUN / 'LAUNCH.json', receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    flags = parser.add_mutually_exclusive_group(required=True)
    for flag in ['prepare', 'launch', 'worker', 'mistral-server']:
        flags.add_argument('--' + flag, action='store_true')
    parser.add_argument('--gpu', type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.launch:
        launch()
    elif args.worker:
        worker()
    else:
        configure()
        r.mistral_server(args.gpu)
