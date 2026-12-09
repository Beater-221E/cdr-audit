#!/usr/bin/env python3
"""Read-only independent physical-record and metric audit of the completed study."""
import csv
import hashlib
import importlib.util
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIG = ROOT / 'runs/memory_independent_confirmation_v1'
CONT = ROOT / 'runs/memory_independent_continuation_v1'
OUT = ROOT / 'reports/memory_independent_continuation_v1'


def read(path):
    return json.loads(path.read_text())


def main():
    issues = []
    counts = Counter()
    labels = {x['user_id']: x for x in read(ORIG / 'prepared/confirmation.json')}
    targets = {u: next(c['alias'] for c in x['candidates'] if c['item_id'] == x['target_item_id']) for u, x in labels.items()}
    with (OUT / 'per_user.csv').open() as f:
        rows = list(csv.DictReader(f))
    saved = {(x['family'], x['model'], x['user_id'], x['arm']): x for x in rows}
    assert len(saved) == len(rows)
    core, positive = {}, {}
    physical_files = set()
    for run in [ORIG, CONT]:
        for path in sorted((run / 'records').glob('*.json')):
            record = read(path)
            cid = record['call_id']
            counts['records'] += 1
            body = json.loads(record['raw_response'])
            response = read(run / 'responses' / (cid + '.json'))
            if response['raw_response'] != record['raw_response'] or response['http_status'] != 200:
                issues.append([cid, 'saved HTTP response mismatch'])
            receipt = record['server_receipt']
            choice = body['choices'][0]
            checks = [receipt['requested'] == record['payload'], receipt['client_call_id'] == cid,
                      receipt['request_id'] == body['id'] == record['response_id'],
                      receipt['returned_content'] == record['raw_output'] == choice['message']['content'],
                      receipt['usage'] == body['usage'] == record['usage'],
                      receipt['finish_reason'] == choice['finish_reason'] == record['finish_reason'],
                      receipt['effective']['temperature'] == 0,
                      receipt['effective']['max_tokens'] == record['payload']['max_tokens'],
                      not record['execution_unknown'], record['physical_record_reconciled']]
            if not all(checks):
                issues.append([cid, 'saved receipt/response/payload mismatch'])
            physical = ROOT / record['server']['log']
            physical_files.add(str(physical.relative_to(ROOT)))
            if physical.stat().st_ino != record['log_inode']:
                issues.append([cid, 'physical log inode changed'])
                continue
            actual = None
            with physical.open('rb') as stream:
                stream.seek(record['log_offset'])
                for _ in range(1000):
                    line = stream.readline()
                    if not line:
                        break
                    try:
                        candidate = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if candidate.get('client_call_id') == cid:
                        actual = candidate
                        break
            if actual != receipt:
                issues.append([cid, 'physical log record differs or is absent'])
            else:
                counts['physical_records_matched'] += 1
            if record['stage'] in ['core', 'layout']:
                key = (record['stage'], record['model'], record['user_id'], record['arm'])
                row = saved[key]
                if record['valid']:
                    ranking = json.loads(choice['message']['content'])['ranking']
                    assert len(ranking) == len(set(ranking)) == 10
                    target = targets[record['user_id']]
                    rank = ranking.index(target) + 1 if target in ranking else None
                else:
                    rank = None
                hr = float(rank is not None)
                ndcg = 1 / math.log2(rank + 1) if rank is not None else 0.
                if abs(hr - float(row['hr'])) > 1e-12 or abs(ndcg - float(row['ndcg'])) > 1e-12:
                    issues.append([cid, 'independent metric mismatch'])
                if (str(rank) if rank is not None else '') != row['rank']:
                    issues.append([cid, 'independent target-rank mismatch'])
                counts['metric_values_recomputed'] += 2
                if record['stage'] == 'core':
                    core[(record['model'], record['user_id'], record['arm'])] = {'hr': hr, 'ndcg': ndcg, 'valid': record['valid']}
            elif record['stage'] == 'positive_v2':
                positive[(record['user_id'], record['arm'])] = record
    assert counts['records'] == 3956
    assert counts['metric_values_recomputed'] == 6272
    freeze_checked = 0
    for run in [ORIG, CONT, CONT / 'recovery_1']:
        for name, expected in read(run / 'FREEZE.json')['files'].items():
            freeze_checked += 1
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                issues.append([name, 'frozen file changed'])
    cases = read(CONT / 'positive_control_v2/cases.json')
    ds = []
    for case in cases:
        matching = set(case['matching_aliases'])
        values = []
        for arm in ['MATCH', 'MISMATCH']:
            rec = positive[(case['user_id'], arm)]
            rank = json.loads(rec['raw_output'])['ranking'] if rec['valid'] else []
            values.append(sum(x in matching for x in rank) / 10)
        ds.append(values[0] - values[1])
    a = read(OUT / 'analysis.json')
    if abs(sum(ds) / len(ds) - a['positive_control_v2']['policies']['strict_zero']['MATCH_minus_MISMATCH']['mean']) > 1e-12:
        issues.append(['positive_v2', 'independent group-fraction mismatch'])
    # This supplementary NDCG donor comparison is explicitly post-hoc, so the
    # primary HR result cannot silently stand in for every ranking metric.
    spec = importlib.util.spec_from_file_location('frozen_ci', ROOT / 'scripts/analyze_memory_independent_v1.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    donor_ndcg = {}
    for model in [mod.QWEN, mod.MISTRAL]:
        donor_ndcg[model] = mod.interval({u: core[model, u, 'M1']['ndcg'] - core[model, u, 'D1']['ndcg'] for u in labels}, labels, .95)
    result = {'status': 'PASS' if not issues else 'FAIL', 'utc': datetime.now(timezone.utc).isoformat(),
              **dict(counts), 'physical_log_files': sorted(physical_files), 'frozen_entries_checked': freeze_checked,
              'issues': issues, 'model_calls': 0,
              'audit_scope': 'All3956 calls in the new196-user study, including the stopped original synthetic control and the revised continuation. Physical logs reread at recorded byte offsets; saved HTTP responses, receipts and per-user metrics checked.',
              'historical840_user_global_log_gap_closed': False,
              'posthoc_explanatory_own_minus_donor_ndcg95': donor_ndcg,
              'posthoc_note': 'Additional NDCG donor intervals are explanatory95%, not registered primary comparisons or multiplicity-adjusted evidence.'}
    (OUT / 'final_independent_check.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    assert not issues, 'Independent audit failed'


if __name__ == '__main__':
    main()
