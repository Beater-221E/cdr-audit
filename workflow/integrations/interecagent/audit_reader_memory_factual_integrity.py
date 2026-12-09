"""Offline LE artifact-chain audit, including actual request payloads.

Does not import the runner, issue network requests, read evaluation labels, or
modify experiment artifacts. Invalid model rankings pass integrity when their
strict-zero/CF-fallback treatment exactly follows the frozen protocol.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from reader_memory_core import canonical, digest, strict_ranking, validate_row, candidate_records
from reader_memory_client_ledger import audit_client_ledger

ROOT = Path(__file__).resolve().parents[2]
ORDERS = ('cf', 'shuffle')
MODE = 'LE_deterministic_recent6_rating_histogram'


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def audit(run, fixture, baseline, stage, capacity):
    rows = read(fixture / 'requests.json')
    states = read(fixture / 'tool_states.json')
    selection = read(fixture / 'selection.json')
    ids = [row['request_id'] for row in rows]
    require(len(ids) == len(set(ids)) == 32, 'Expected 32 distinct fixture requests')
    require(set(ids) == set(selection['selected_request_ids']), 'Selected cohort differs from requests')
    selected = set() if stage == 'preflight' else set(selection['smoke_request_ids'] if stage == 'smoke' else ids)
    require(selected <= set(ids), 'Unknown selected request')
    if stage == 'smoke':
        require(len(selected) == 4, 'Expected the original four smoke users')
    expected_paths = {kind: set() for kind in ('memories', 'tool_payloads', 'preflight_prompts', 'results', 'calls')}
    result_rows, invalid, checked, manifests = [], [], [], {}
    capacities = {entry['file']: entry for entry in read(capacity)['rows']}
    require(len(capacities) == 64 and read(capacity)['passed'], 'Incomplete token-capacity report')
    for shard in range(3):
        directory = run / ('shard%d' % shard)
        manifest = read(directory / 'manifest.json')
        manifests[shard] = manifest
        cfg = manifest['configuration']
        old = read(baseline / directory.name / 'manifest.json')['configuration']
        require(cfg['arms'] == ['LE'] and cfg['summary_max_tokens'] == 0, 'Unexpected arm or writer')
        require(cfg['shard_index'] == shard and cfg['num_shards'] == 3, 'Changed sharding')
        require(cfg['cohort_request_ids'] == ids and cfg['orders'] == list(ORDERS), 'Changed cohort/order protocol')
        for key in ('model', 'temperature', 'seed', 'reader_max_tokens', 'http_retries', 'format_retries', 'base_url'):
            require(cfg[key] == old[key], 'Changed frozen configuration: ' + key)
        for name, sha in cfg['fixture_inputs'].items():
            require(file_hash(fixture / name) == sha, 'Changed fixture: ' + name)
        for name, sha in cfg['source_hashes'].items():
            require(file_hash(ROOT / name) == sha, 'Changed frozen source: ' + name)
    require(len({m['run_id'] for m in manifests.values()}) == 3, 'Duplicate shard run ID')
    for index, row in enumerate(rows):
        rid = row['request_id']
        state = states[rid]
        validate_row(row, state)
        shard = index % 3
        directory = run / ('shard%d' % shard)
        key = digest(rid)[:24]
        manifest = manifests[shard]
        cfg = manifest['configuration']
        memory_path = directory / 'memories' / (key + '.json')
        expected_paths['memories'].add(memory_path)
        memory = read(memory_path)
        facts = row['history_facts']
        recent = sorted(facts, key=lambda fact: (float(fact['timestamp']), fact['fact_id']))[-6:]
        content = {'history_interaction_count': len(facts),
                   'rating_counts_over_all_history': dict(Counter(str(float(fact['rating'])) for fact in facts)),
                   'most_recent_history_interactions_chronological': [
                       {'title': fact['title'], 'rating': float(fact['rating']), 'source': fact['source'],
                        'date_utc': datetime.fromtimestamp(float(fact['timestamp']), timezone.utc).date().isoformat()}
                       for fact in recent]}
        require(memory['request_id'] == rid and memory['actual_mode'] == MODE, 'Memory identity mismatch: ' + rid)
        require(memory['rendered_content'] == content and memory['memory_text'] == canonical(content), 'Memory fact binding mismatch: ' + rid)
        require(memory['memory_sha256'] == digest(content) and memory['history_facts_sha256'] == digest(facts), 'Memory hash mismatch: ' + rid)
        require(memory['source_fact_ids'] == [fact['fact_id'] for fact in facts], 'Full provenance mismatch: ' + rid)
        require(memory['excerpt_source_fact_ids'] == [fact['fact_id'] for fact in recent], 'Excerpt provenance mismatch: ' + rid)
        require(memory['construction_llm_calls'] == 0 and memory['construction_usage'] == dict(prompt_tokens=0, completion_tokens=0, total_tokens=0), 'Nonzero construction usage: ' + rid)
        for order in ORDERS:
            stem = key + '.' + order
            tool_path = directory / 'tool_payloads' / (stem + '.json')
            prompt_path = directory / 'preflight_prompts' / (stem + '.LE.json')
            expected_paths['tool_payloads'].add(tool_path)
            expected_paths['preflight_prompts'].add(prompt_path)
            tool, prompt = read(tool_path), read(prompt_path)
            require(tool == read(baseline / tool_path.relative_to(run)), 'Tool differs from v2: ' + stem)
            records = candidate_records(row, state, order)
            require(tool['records'] == records and tool['payload_sha256'] == digest(records), 'Tool differs from fixture: ' + stem)
            require(tool['history_sha256'] == row['history_sha256'] and tool['exposed_count'] == 50 and tool['candidate_order'] == order, 'Tool metadata mismatch: ' + stem)
            old_result = read(baseline / directory.name / 'results' / (stem + '.L0.json'))
            old_start = read(baseline / directory.name / 'calls' / (old_result['client_call_id'] + '.started.json'))
            expected_prompt = json.loads(json.dumps(old_start['payload']))
            content_old = expected_prompt['messages'][1]['content']
            prefix, tail = content_old.split('\n\nUser memory:\n', 1)
            _, suffix = tail.split('\n\nActual recommendation tool output (all 50 candidates):\n', 1)
            require(suffix == tool['output'] and prefix == 'User request:\n' + row['request'], 'Baseline request/tool context mismatch: ' + stem)
            expected_prompt['messages'][1]['content'] = prefix + '\n\nUser memory:\n' + memory['memory_text'] + '\n\nActual recommendation tool output (all 50 candidates):\n' + suffix
            require(prompt == expected_prompt, 'Preflight differs outside memory: ' + stem)
            capacity_key = str(prompt_path.relative_to(ROOT))
            require(capacity_key in capacities and file_hash(prompt_path) == capacities[capacity_key]['sha256'], 'Token count refers to different prompt: ' + stem)
            if rid not in selected:
                continue
            result_path = directory / 'results' / (stem + '.LE.json')
            expected_paths['results'].add(result_path)
            result = read(result_path)
            cid = manifest['run_id'] + '-' + digest([rid, order, 'LE'])[:24]
            start_path = directory / 'calls' / (cid + '.started.json')
            call_path = directory / 'calls' / (cid + '.result.json')
            expected_paths['calls'].update((start_path, call_path))
            start, call = read(start_path), read(call_path)
            for record in (start, call):
                require(record['client_call_id'] == cid and record['run_id'] == manifest['run_id'] and record['request_id'] == rid, 'Call identity mismatch: ' + cid)
                require(record['phase'] == 'query' and record['base_url'] == cfg['base_url'], 'Call phase/endpoint mismatch: ' + cid)
                require(record['payload_sha256'] == digest(prompt), 'Call payload hash mismatch: ' + cid)
            require(start['payload'] == prompt and start['key'] == [rid, order, 'LE'] and start['http_max_retries'] == 0, 'Actual sent request differs from preflight: ' + cid)
            require(call['status'] == 'ok', 'Failed call: ' + cid)
            raw = call['raw_response']
            require(len(raw['choices']) == 1, 'Unexpected completion count: ' + cid)
            choice = raw['choices'][0]
            require(choice['message']['content'] == call['content'] == result['raw_response'], 'Raw content chain mismatch: ' + cid)
            require(choice['finish_reason'] == call['finish_reason'] == result['finish_reason'], 'Finish reason chain mismatch: ' + cid)
            require(raw['usage'] == call['usage'] == result['usage'], 'Usage chain mismatch: ' + cid)
            require(call['usage']['prompt_tokens'] == capacities[capacity_key]['prompt_tokens'], 'Actual input tokens differ from preflight tokenizer: ' + cid)
            require(0 <= call['usage']['completion_tokens'] <= cfg['reader_max_tokens'], 'Output token cap violated: ' + cid)
            require(result['client_call_id'] == cid and result['run_id'] == manifest['run_id'], 'Result call identity mismatch: ' + cid)
            require((result['request_id'], result['order'], result['arm']) == (rid, order, 'LE'), 'Result pair mismatch: ' + cid)
            for field in ('user_id', 'domain', 'history_sha256', 'history_facts_sha256', 'candidate_pool_sha256'):
                require(result[field] == row[field], 'Result fixture mismatch: ' + field + ':' + cid)
            for field in ('memory_sha256', 'source_fact_ids', 'excerpt_source_fact_ids'):
                require(result[field] == memory[field], 'Result memory mismatch: ' + field + ':' + cid)
            require(result['memory_actual_mode'] == MODE and result['history_length'] == len(row['history']), 'Result memory mode/history mismatch: ' + cid)
            require(result['prompt_sha256'] == digest(prompt['messages']), 'Result prompt hash mismatch: ' + cid)
            require(result['tool_payload_sha256'] == tool['payload_sha256'] and result['actual_tool_trace'] == tool['trace'], 'Result tool chain mismatch: ' + cid)
            require(result['exposed_candidate_aliases'] == [record['id'] for record in records], 'Exposed candidate order mismatch: ' + cid)
            cf = [row['candidate_aliases'][item] for item in state['full']['ranking']]
            require(result['cf_ranking_aliases'] == cf, 'Result CF ranking differs from fixture: ' + cid)
            parsed = strict_ranking(call['content'], set(row['candidate_aliases'].values()))
            if call['finish_reason'] == 'length':
                parsed['errors'].append('truncated_reader_output')
                parsed['valid'] = False
            require(parsed == result['parse'], 'Result parse differs from raw output: ' + cid)
            require(result['strict_ranking_aliases'] == (parsed['ranking'] if parsed['valid'] else []), 'Incorrect strict score input: ' + cid)
            require(result['deployed_ranking_aliases'] == (parsed['ranking'] if parsed['valid'] else cf[:10]), 'Incorrect CF fallback: ' + cid)
            require(result['fallback_reason'] == (None if parsed['valid'] else 'invalid_reader_output:' + ','.join(parsed['errors'])), 'Incorrect fallback explanation: ' + cid)
            require(result['summary_call_id'] is None and result['summary_cache_key'] is None and result['planner_llm_calls'] == result['format_retry_count'] == 0, 'Unexpected writer/planner/retry: ' + cid)
            if not parsed['valid']:
                invalid.append({'request_id': rid, 'order': order, 'errors': parsed['errors']})
            result_rows.append(result)
            checked.append({'request_id': rid, 'order': order, 'client_call_id': cid, 'payload_sha256': digest(prompt), 'actual_prompt_tokens': call['usage']['prompt_tokens'], 'valid_ranking': parsed['valid']})
    for kind, expected in expected_paths.items():
        actual = set(run.glob('shard*/' + kind + '/*.json'))
        require(actual == expected, 'Artifact set mismatch in ' + kind + '; missing=' + str(sorted(map(str, expected - actual))) + '; extra=' + str(sorted(map(str, actual - expected))))
    require(not list(run.glob('shard*/summaries/*.json')), 'Unexpected generated summary artifacts')
    for shard in range(3):
        directory = run / ('shard%d' % shard)
        consumed = [row for row in result_rows if row['run_id'] == manifests[shard]['run_id']]
        require(Counter(canonical(row) for row in lines(directory / 'results.jsonl')) == Counter(canonical(row) for row in consumed), 'Result JSONL/file mismatch in ' + directory.name)
        events = lines(directory / 'events.jsonl')
        expected_events = []
        for row in consumed:
            for event, suffix in (('call_started', 'started'), ('call_completed', 'result')):
                record = read(directory / 'calls' / (row['client_call_id'] + '.' + suffix + '.json'))
                expected_events.append({'event': event, **record})
        require(Counter(canonical(row) for row in events) == Counter(canonical(row) for row in expected_events), 'Event JSONL/call mismatch in ' + directory.name)
    ledger = audit_client_ledger([run / ('shard%d' % i) for i in range(3)], result_rows, [])
    require(ledger['complete'] and not ledger['orphan_successful_calls'], 'Incomplete client ledger: ' + str(ledger['errors']))
    require(ledger['started_calls'] == ledger['successful_calls'] == ledger['consumed_query_calls'] == len(selected) * 2 and ledger['consumed_summary_calls'] == 0, 'Call count mismatch')
    return {'schema': 'reader_memory_factual_integrity_audit_v1', 'status': 'passed', 'stage': stage,
            'memories_checked': 32, 'tools_equal_to_v2_and_fixture': 64, 'preflight_prompts_differ_only_in_memory': 64,
            'actual_call_chains_checked': len(checked), 'invalid_rankings': invalid, 'actual_usage': ledger['all_successful_usage'],
            'client_ledger_complete': True, 'server_execution_reconciled': False,
            'scope': 'Offline artifact chain only. Reconcile server physical completions separately. Invalid model rankings are retained with frozen scoring/fallback.',
            'labels_read': False, 'llm_calls_issued': 0, 'run_ids': [manifests[i]['run_id'] for i in range(3)], 'checks': checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['preflight', 'smoke', 'full'])
    parser.add_argument('--run-root', type=Path, default=ROOT / 'runs/interecagent_reproduction/reader_memory_dev32_factual_v1')
    parser.add_argument('--fixture-dir', type=Path, default=ROOT / 'runs/interecagent_reproduction/reader_memory_dev32_v1/fixture')
    parser.add_argument('--base-run-root', type=Path, default=ROOT / 'runs/interecagent_reproduction/reader_memory_dev32_v2')
    parser.add_argument('--capacity', type=Path, default=ROOT / 'reports/interecagent_reproduction/reader_memory_dev32_factual_v1_token_capacity.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Refusing to overwrite an existing audit')
    try:
        report = audit(args.run_root.resolve(), args.fixture_dir.resolve(), args.base_run_root.resolve(), args.stage, args.capacity.resolve())
    except (ValueError, KeyError, IndexError, OSError, TypeError) as error:
        report = {'schema': 'reader_memory_factual_integrity_audit_v1', 'status': 'failed', 'stage': args.stage,
                  'error_type': type(error).__name__, 'error': str(error), 'llm_calls_issued': 0}
    report['auditor_sha256'] = file_hash(Path(__file__))
    report['audited_utc'] = datetime.now(timezone.utc).isoformat()
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'checks'}))
    return 0 if report['status'] == 'passed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
