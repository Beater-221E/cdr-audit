"""Check an unchanged reader protocol across a summary-writer repair.

Uses saved complete outputs only. No model calls or post hoc output repair.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def load_rows(root):
    indexed = {}
    source_hashes = {}
    for path in sorted(Path(root).glob('shard*/results.jsonl')):
        source_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row['request_id'], row['arm'], row['order'])
            if key in indexed:
                raise ValueError('Duplicate result: %r' % (key,))
            indexed[key] = row
    if len(indexed) != 192:
        raise ValueError('Expected a complete 192-reader experiment; found %d' % len(indexed))
    return indexed, source_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-run-root', required=True)
    parser.add_argument('--current-run-root', required=True)
    parser.add_argument('--previous-analysis', required=True)
    parser.add_argument('--current-analysis', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    previous, previous_sources = load_rows(args.previous_run_root)
    current, current_sources = load_rows(args.current_run_root)
    if set(previous) != set(current):
        raise ValueError('The two versions do not contain the same paired cohort')
    a = json.loads(Path(args.previous_analysis).read_text())
    b = json.loads(Path(args.current_analysis).read_text())
    if a['users'] != 32 or b['users'] != 32 or a['models'] != b['models']:
        raise ValueError('User count or reader model mismatch')
    invariants = ('user_id', 'domain', 'candidate_pool_sha256', 'history_sha256',
                  'history_facts_sha256', 'tool_payload_sha256', 'cf_ranking_aliases',
                  'exposed_candidate_aliases', 'history_length', 'planner_llm_calls', 'format_retry_count')
    unchanged_reader_fields = ('prompt_sha256', 'raw_response', 'usage', 'finish_reason', 'parse',
                               'strict_ranking_aliases', 'deployed_ranking_aliases', 'fallback_reason',
                               'memory_actual_mode')
    mismatches = []
    compared = Counter()
    changed = Counter()
    for key in sorted(previous):
        old, new = previous[key], current[key]
        for field in invariants:
            if field not in old or field not in new or old[field] != new[field]:
                mismatches.append({'key': list(key), 'field': field, 'scope': 'all_arms_invariant'})
        if old['client_call_id'] == new['client_call_id']:
            mismatches.append({'key': list(key), 'field': 'client_call_id', 'scope': 'unexpected_reused_physical_call'})
        if key[1] in ('L0', 'LF'):
            compared[key[1]] += 1
            for field in unchanged_reader_fields:
                if field not in old or field not in new or old[field] != new[field]:
                    mismatches.append({'key': list(key), 'field': field, 'scope': 'unchanged_reader_arm'})
        else:
            for field in unchanged_reader_fields:
                if old.get(field) != new.get(field):
                    changed[field] += 1
    if compared != {'L0': 64, 'LF': 64}:
        raise ValueError('Unexpected unchanged-arm counts')
    result = {
        'schema': 'reader_memory_writer_repair_regression_v1',
        'passed': not mismatches,
        'expected_unchanged_reader_rows': 128,
        'unchanged_reader_rows_compared': dict(compared),
        'all_arm_invariant_rows_compared': len(previous),
        'all_arm_invariant_fields': list(invariants),
        'unchanged_reader_fields': list(unchanged_reader_fields),
        'mismatches': mismatches,
        'LS_changed_row_counts_by_field': dict(changed),
        'old_quality': a['statistics'], 'new_quality': b['statistics'],
        'old_costs': a['costs'], 'new_costs': b['costs'],
        'source_files': {**previous_sources, **current_sources,
                         args.previous_analysis: hashlib.sha256(Path(args.previous_analysis).read_bytes()).hexdigest(),
                         args.current_analysis: hashlib.sha256(Path(args.current_analysis).read_bytes()).hexdigest()},
        'scope': 'Writer-reliability repair on the same exploratory development cohort. Multiple writer changes are not a single-factor causal mechanism intervention.',
        'model_calls_issued': 0,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: result[key] for key in ('passed', 'expected_unchanged_reader_rows', 'unchanged_reader_rows_compared', 'mismatches', 'LS_changed_row_counts_by_field')}))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
