"""Reconcile unique physical completions and sample GPU use in their time windows.

Reads artifacts only. This does not generate recommendations or retry requests.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics


SERVERS = [
    ('user-1928703', 1, 18090, 'local_server'),
    ('user-1928703', 0, 18092, 'local_server_7b_gpu2_0_v2'),
    ('user-1929223', 0, 18093, 'local_server_7b_gpu4_0_v2'),
]
KEYS = ('prompt_tokens', 'completion_tokens', 'total_tokens')


def read_json(path):
    return json.loads(path.read_text())


def json_lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def valid_usage(value):
    return isinstance(value, dict) and all(type(value.get(key)) is int and value[key] >= 0
                                          for key in KEYS) and value['total_tokens'] == value['prompt_tokens'] + value['completion_tokens']


def reconcile(clients, started, physical, deliveries):
    errors = []
    by_client = defaultdict(list)
    by_physical = defaultdict(list)
    for row in clients:
        by_client[row['client_call_id']].append(row)
    for row in physical:
        by_physical[row['client_call_id']].append(row)
    start_ids = [row['client_call_id'] for row in started]
    if len(start_ids) != len(set(start_ids)):
        errors.append('duplicate_client_started_call_id')
    ids = sorted(set(start_ids) | set(by_client) | set(by_physical))
    checked = []
    for call_id in ids:
        client_rows, server_rows = by_client[call_id], by_physical[call_id]
        reasons = []
        if start_ids.count(call_id) != 1:
            reasons.append('expected_one_client_started')
        if len(client_rows) != 1:
            reasons.append('expected_one_client_result')
        if len(server_rows) != 1:
            reasons.append('expected_one_physical_completion')
        c = client_rows[0] if len(client_rows) == 1 else {}
        s = server_rows[0] if len(server_rows) == 1 else {}
        if c.get('status') != 'ok' or s.get('status') != 'ok':
            reasons.append('client_or_server_error')
        if not valid_usage(c.get('usage')) or not valid_usage(s.get('usage')):
            reasons.append('unknown_or_invalid_actual_usage')
        elif c['usage'] != s['usage']:
            reasons.append('client_server_usage_mismatch')
        if c.get('run_id') != s.get('client_run_id'):
            reasons.append('run_id_mismatch')
        if reasons:
            errors.append({'client_call_id': call_id, 'errors': reasons})
        checked.append({'client_call_id': call_id, 'phase': c.get('phase'),
                        'request_id': c.get('request_id'), 'passed': not reasons,
                        'usage': s.get('usage'), 'server': s.get('_server'),
                        'started_unix': s.get('started_unix'),
                        'elapsed_seconds': s.get('elapsed_seconds')})
    if deliveries:
        errors.append({'delivery_failures': len(deliveries)})
    if not ids:
        errors.append('no_formal_calls_found')
    known = [row for row in physical if valid_usage(row.get('usage'))]
    return {'passed': not errors, 'errors': errors, 'unique_client_call_ids': len(ids),
            'client_result_rows': len(clients), 'physical_completion_rows': len(physical),
            'delivery_failure_rows': len(deliveries), 'calls_with_known_physical_usage': len(known),
            'physical_usage_totals_known_calls_only': {key: sum(row['usage'][key] for row in known) for key in KEYS},
            'unknown_usage_call_ids': [row['client_call_id'] for row in physical if not valid_usage(row.get('usage'))],
            'phase_counts': dict(Counter(row.get('phase', 'unknown') for row in clients)),
            'calls': checked}


def gpu_summary(physical, samples):
    reports = []
    all_valid = [row for row in physical if row.get('status') == 'ok' and valid_usage(row.get('usage'))]
    for pod, gpu, port, directory in SERVERS:
        calls = [row for row in all_valid if row['_server']['directory'] == directory]
        intervals = [(row['started_unix'], row['started_unix'] + row['elapsed_seconds']) for row in calls]
        observations = []
        for sample in samples:
            if sample.get('pod') != pod or 'gpus' not in sample:
                continue
            timestamp = (sample['started_unix'] + sample['completed_unix']) / 2
            if not any(start <= timestamp <= end for start, end in intervals):
                continue
            observations.extend(row for row in sample['gpus'] if row['gpu'] == gpu)
        utilizations = sorted(row['utilization_percent'] for row in observations)
        elapsed = sum(row['elapsed_seconds'] for row in calls)
        completion = sum(row['usage']['completion_tokens'] for row in calls)
        reports.append({'pod': pod, 'gpu': gpu, 'port': port, 'formal_calls': len(calls),
                        'summed_request_duration_seconds': elapsed,
                        'output_tokens_per_request_second': completion / elapsed if elapsed else None,
                        'active_window_gpu_samples': len(observations),
                        'mean_sampled_gpu_utilization_percent': statistics.mean(utilizations) if utilizations else None,
                        'median_sampled_gpu_utilization_percent': statistics.median(utilizations) if utilizations else None,
                        'maximum_sampled_gpu_utilization_percent': max(utilizations) if utilizations else None,
                        'minimum_sampled_free_mib': min(row['memory_free_mib'] for row in observations) if observations else None})
    first = min((row['started_unix'] for row in all_valid), default=None)
    last = max((row['started_unix'] + row['elapsed_seconds'] for row in all_valid), default=None)
    duration = last - first if first is not None else None
    return {'scope': 'Whole-GPU samples at approximately two-second cadence, selected by each assigned server actual formal request window. These are not per-process utilization measurements.',
            'sample_window_rule': 'Sample midpoint lies within physical request start/end; probes and idle periods excluded.',
            'sampling_errors': sum('error' in row for row in samples),
            'formal_request_span_seconds': duration,
            'aggregate_output_tokens_per_wall_second': sum(row['usage']['completion_tokens'] for row in all_valid) / duration if duration else None,
            'replicas': reports}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--monitor-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    run_dir = Path(args.run_dir)
    manifests = sorted(run_dir.glob('shard*/manifest.json'))
    assert len(manifests) == 3, ('Expected three frozen shard manifests', manifests)
    run_ids = {read_json(path)['run_id'] for path in manifests}
    assert len(run_ids) == 3
    clients = [read_json(path) for path in sorted(run_dir.glob('shard*/calls/*.result.json'))]
    started = [read_json(path) for path in sorted(run_dir.glob('shard*/calls/*.started.json'))]
    physical, deliveries = [], []
    excluded = Counter()
    for pod, gpu, port, directory in SERVERS:
        path = root / 'runs/interecagent_reproduction' / directory / 'requests.jsonl'
        for row in json_lines(path):
            if row.get('client_run_id') not in run_ids:
                excluded[row.get('client_run_id') or 'unlabeled_prior_call'] += 1
                continue
            row['_server'] = {'pod': pod, 'gpu': gpu, 'port': port, 'directory': directory}
            if row.get('record_type') == 'physical_completion':
                physical.append(row)
            elif row.get('record_type') == 'delivery':
                deliveries.append(row)
            else:
                raise ValueError('Unknown formal server record type: ' + str(row.get('record_type')))
    report = reconcile(clients, started, physical, deliveries)
    report.update(run_ids=sorted(run_ids), llm_calls_issued_by_audit=0,
                  excluded_other_run_server_rows=dict(excluded),
                  gpu=gpu_summary(physical, json_lines(Path(args.monitor_dir) / 'samples.jsonl')))
    with Path(args.output).open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(json.dumps({key: value for key, value in report.items() if key not in ('calls', 'excluded_other_run_server_rows')}))
    raise SystemExit(0 if report['passed'] else 2)


if __name__ == '__main__':
    main()
