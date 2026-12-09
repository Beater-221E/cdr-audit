"""Audit actual request epochs; paused time is not inference throughput."""
import argparse
import json
from pathlib import Path
from reconcile_reader_runtime import gpu_summary, json_lines, KEYS


def interval_summary(intervals):
    events = sorted((timestamp, delta) for start, end in intervals
                    for timestamp, delta in ((start, 1), (end, -1)))
    count = maximum = 0
    active = area = 0.0
    last = events[0][0]
    for timestamp, delta in events:
        duration = timestamp - last
        if count:
            active += duration
        area += duration * count
        count += delta
        maximum = max(maximum, count)
        last = timestamp
    return {'span_seconds': events[-1][0] - events[0][0],
            'active_union_seconds': active, 'summed_request_seconds': area,
            'maximum_concurrent_requests': maximum,
            'mean_concurrent_requests_during_active_union': area / active if active else None}


def split_epochs(calls, gap_seconds=60):
    epochs = []
    current_end = None
    for call in sorted(calls, key=lambda row: row['started_unix']):
        start = call['started_unix']
        if current_end is None or start - current_end > gap_seconds:
            epochs.append([])
        epochs[-1].append(call)
        current_end = max(current_end or start, start + call['elapsed_seconds'])
    return epochs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runtime-report', required=True)
    parser.add_argument('--monitor-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source = Path(args.runtime_report)
    report = json.loads(source.read_text())
    if not report['passed']:
        raise ValueError('Cannot summarize failed reconciliation')
    samples = json_lines(Path(args.monitor_dir) / 'samples.jsonl')
    records = [dict(row, status='ok', _server=row['server']) for row in report['calls']]
    epochs = []
    for number, calls in enumerate(split_epochs(records), 1):
        intervals = [(r['started_unix'], r['started_unix'] + r['elapsed_seconds']) for r in calls]
        service = interval_summary(intervals)
        usage = {key: sum(r['usage'][key] for r in calls) for key in KEYS}
        service['output_tokens_per_active_union_second'] = usage['completion_tokens'] / service['active_union_seconds']
        service['output_tokens_per_epoch_span_second'] = usage['completion_tokens'] / service['span_seconds']
        gpu = gpu_summary(calls, samples)
        for replica in gpu['replicas']:
            server_calls = [r for r in calls if r['_server']['pod'] == replica['pod'] and r['_server']['gpu'] == replica['gpu']]
            server_intervals = [(r['started_unix'], r['started_unix'] + r['elapsed_seconds']) for r in server_calls]
            covered = sum(any(s.get('pod') == replica['pod'] and 'gpus' in s and start <= (s['started_unix'] + s['completed_unix']) / 2 <= end for s in samples) for start, end in server_intervals)
            replica['calls_with_overlapping_gpu_sample'] = covered
            replica['calls_without_overlapping_gpu_sample'] = len(server_calls) - covered
        epochs.append({'epoch': number, 'formal_calls': len(calls),
                       'phase_counts': {p: sum(r['phase'] == p for r in calls) for p in ('query', 'memory_construction')},
                       'first_request_unix': min(s for s, e in intervals),
                       'last_completion_unix': max(e for s, e in intervals),
                       'actual_usage': usage, 'service_concurrency_not_gpu_utilization': service, 'gpu': gpu})
    active = sum(e['service_concurrency_not_gpu_utilization']['active_union_seconds'] for e in epochs)
    result = {'source_physical_reconciliation': str(source), 'passed': report['passed'],
              'llm_calls_issued_by_audit': 0,
              'epoch_rule': 'Start a new epoch after over 60 seconds with no active formal request.',
              'scope': 'GPU samples are only for overlapping physical request windows; missing epoch samples are null. Service concurrency is not hardware utilization.',
              'unique_physical_calls': report['unique_client_call_ids'],
              'actual_usage': report['physical_usage_totals_known_calls_only'],
              'active_union_seconds_across_epochs': active,
              'output_tokens_per_active_union_second_across_epochs': report['physical_usage_totals_known_calls_only']['completion_tokens'] / active,
              'epochs': epochs}
    with Path(args.output).open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
