#!/usr/bin/env python3
"""Offline cross-check of the bounded pilot, physical logs, and exported metrics."""
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREP = ROOT / 'runs/memory_mechanism_v2/pilot_prepared'
RUN = ROOT / 'runs/memory_mechanism_v2/pilot_runtime'
OUT = ROOT / 'reports/memory_mechanism_v2'


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate():
    assert read(RUN / 'STATUS.json')['status'] == 'FIRST_STAGE_EXECUTED'
    for rel, expected in read(RUN / 'FREEZE.json')['files'].items():
        assert digest(ROOT / rel) == expected, rel
    for rel, expected in read(PREP / 'input_manifest.json').items():
        assert digest(ROOT / rel) == expected, rel
    requests = [json.loads(line) for line in (PREP / 'requests.jsonl').read_text().splitlines()]
    labels = {(x['stage'], x['user_id']): x for x in read(PREP / 'evaluation_labels.json')}
    ids = {r['call_id'] for r in requests}
    assert len(requests) == len(ids) == 376
    assert Counter(r['stage'] for r in requests) == {'technical': 16, 'format': 360}
    assert read(RUN / 'AUTHORIZATION.json')['authorized_reader_cap'] == 376
    for directory in ['started', 'responses', 'records', 'done']:
        assert {p.stem for p in (RUN / directory).glob('*.json')} == ids, directory
    preflight = read(RUN / 'PREFLIGHT.json')
    physical = {}
    server_counts = Counter()
    for index, health in enumerate(preflight['healths']):
        with (ROOT / health['server']['log']).open('rb') as stream:
            stream.seek(health['log_start_offset'])
            for line in stream:
                row = json.loads(line)
                if row.get('record_type') != 'physical_completion' or row.get('client_run_id') != 'memory_mechanism_v2/pilot_stage_A':
                    continue
                key = row['client_call_id']
                assert key not in physical, 'Duplicate physical completion: ' + key
                physical[key] = (index, row)
                server_counts[index] += 1
    assert set(physical) == ids
    with (OUT / 'pilot_top20_results.csv').open() as stream:
        exported = list(csv.DictReader(stream))
    assert len(exported) == 376
    csv_rows = {r['call_id']: r for r in exported}
    assert set(csv_rows) == ids
    analyses = read(OUT / 'pilot_analysis.json')
    rankings, valid, checks, numeric_checks = {}, {}, 0, 0
    starts, ends = {'technical': [], 'format': []}, {'technical': [], 'format': []}
    for request in requests:
        key, k = request['call_id'], request['requested_k']
        path = RUN / 'records' / (key + '.json')
        record = read(path)
        assert digest(path) == read(RUN / 'done' / (key + '.json'))['sha256']
        assert digest(path) == analyses['inputs']['record_sha256'][path.name]
        started = read(RUN / 'started' / (key + '.json'))
        starts[request['stage']].append(started['started_utc'])
        ends[request['stage']].append(record['completed_utc'])
        index, receipt = physical[key]
        assert record['server_index'] == index
        assert record['server_identity'] == preflight['healths'][index]['identity']
        assert receipt == record['server_receipt']
        assert receipt['requested'] == request['payload'] == record['request_payload']
        raw = read(RUN / 'responses' / (key + '.json'))
        assert raw['http_status'] == record['http_status'] == 200
        assert raw['raw_response'] == record['raw_response']
        body = json.loads(raw['raw_response'])
        choice = body['choices'][0]
        assert choice['message']['content'] == record['raw_output'] == receipt['returned_content']
        assert body['id'] == record['response_id'] == receipt['request_id']
        assert body['usage'] == record['usage'] == receipt['usage']
        aliases = {c['alias'] for c in json.loads(request['payload']['messages'][1]['content'])['candidates']}
        try:
            obj = json.loads(choice['message']['content'])
            ranking = obj['ranking']
            ok = (set(obj) == {'ranking'} and isinstance(ranking, list) and len(ranking) == k
                  and all(isinstance(x, str) for x in ranking) and len(set(ranking)) == k
                  and set(ranking) <= aliases and choice['finish_reason'] == 'stop'
                  and not record.get('transport_error'))
        except (ValueError, KeyError, TypeError):
            ranking, ok = [], False
        valid[key] = ok
        rankings[key] = ranking if ok else []
        assert ok == record['valid'] == (csv_rows[key]['valid_independent'] == 'True')
        label = labels[(request['stage'], request['user_id'])]
        target = label['target_alias']
        assert csv_rows[key]['bucket'] == label['target_cf_bucket']
        rank = ranking.index(target) + 1 if ok and target in ranking else None
        assert csv_rows[key]['target_rank'] == ('NA' if rank is None else str(rank))
        values = {'hit10': int(rank is not None and rank <= 10) if ok else None,
                  'hit20': int(rank is not None and rank <= 20) if ok and k == 20 else None,
                  'ndcg10': (1 / math.log2(rank + 1) if rank is not None and rank <= 10 else 0.0) if ok else None}
        for metric, expected in values.items():
            actual = csv_rows[key][metric]
            assert actual == 'NA' if expected is None else abs(float(actual) - expected) < 1e-12
            checks += 1
            numeric_checks += expected is not None
    assert max(ends['technical']) <= min(starts['format'])
    formal = {(r['user_id'], r['arm'], r['repeat']): r['call_id'] for r in requests if r['stage'] == 'format'}
    sums = Counter()
    for user in {key[0] for key in formal}:
        for arm in ['F', 'M']:
            a, b, c = [formal[(user, arm + suffix, rep)] for suffix, rep in [('10', 1), ('10', 2), ('20', 1)]]
            sums['top20_valid'] += valid[c]
            sums['same10_exact_order'] += valid[a] and valid[b] and rankings[a] == rankings[b]
            sums['top10a_top20_prefix_exact_order'] += valid[a] and valid[c] and rankings[a] == rankings[c][:10]
    for name, count in sums.items():
        assert count == analyses['gates']['format']['checks'][name]['successes_observed']
    return {'status': 'PASS', 'checked_utc': datetime.now(timezone.utc).isoformat(),
            'physical_completions': len(physical), 'server_counts': dict(server_counts),
            'record_response_started_done_counts': 376, 'independent_metric_cells_checked': checks,
            'numeric_metric_cells': numeric_checks, 'undefined_metric_cells': checks - numeric_checks,
            'metric_discrepancies': 0, 'independent_gate_counts': dict(sums),
            'frozen_files_unchanged': True, 'prepared_inputs_unchanged': True,
            'technical_completed_before_formal': True, 'model_calls_by_validator': 0,
            'validator_sha256': digest(Path(__file__)),
            'scope': 'This first stage only; no assertion about historical global server logs'}


if __name__ == '__main__':
    result = validate()
    (OUT / 'pilot_execution_validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
