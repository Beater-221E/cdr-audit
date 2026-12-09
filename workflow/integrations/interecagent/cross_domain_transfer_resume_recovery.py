"""Explicit one-call delivery recovery and bounded continuation of shard 2.

Frozen runner/client sources and the orphan's original HTTP cache are preserved.
Only --launch-detached starts inference; --check-only never opens the network.
"""
import argparse
from contextlib import contextmanager
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import traceback
from types import SimpleNamespace

import cross_domain_transfer_run as run
import reader_memory_run as original

EXPECTED_ROWS = 1056
EXPECTED_NEW_CALLS = 958
EXPECTED_EXISTING_ROWS = 97
RECOVERY_SCHEMA = 'server_completion_overlay_v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def jsonl(path):
    rows = []
    for line in path.read_text().splitlines():
        require(bool(line.strip()), 'Blank ledger row')
        rows.append(json.loads(line))
    return rows


def key_of(row):
    return row['request_id'], row['order'], row['arm']


def call_id(run_id, key):
    return run_id + '-' + run.digest(list(key))[:24]


def stem_for(key):
    return run.digest(key[0])[:24] + '.' + key[1] + '.' + key[2] + '.json'


def validate_initial_calls(started_ids, result_ids, existing_ids, recovery_id):
    require(started_ids == existing_ids | {recovery_id} and result_ids == existing_ids,
            'Extra orphan, failed completion, or unaccounted call')


@contextmanager
def reader_lock(output):
    # NFS requires a writable descriptor for LOCK_EX. r+ neither creates nor
    # truncates this existing lock file, and no bytes are written to it.
    with (output / '.runner.lock').open('r+') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def recovered_adapter(sidecar, started, expected_payload, expected_run_id):
    require(sidecar.get('schema') == 'cross_domain_transfer_delivery_recovery_v1'
            and sidecar.get('verification_passed') is True, 'Unverified recovery sidecar')
    adapter = sidecar['client_record_adapter']
    require(adapter.get('schema') == RECOVERY_SCHEMA and adapter.get('status') == 'ok', 'Wrong recovery adapter schema')
    require(sidecar.get('original_http_delivery_received') is False
            and adapter.get('original_http_delivery_received') is False
            and adapter.get('reconstructed_from_server') is True, 'Recovery must preserve missing HTTP delivery')
    require(adapter.get('raw_response') is None and adapter.get('elapsed_seconds') is None,
            'Recovery cannot fabricate an HTTP envelope or client latency')
    require(sidecar['run_id'] == adapter['run_id'] == started['run_id'] == expected_run_id, 'Recovery run ID mismatch')
    require(sidecar['key'] == started['key'], 'Recovery key mismatch')
    require(sidecar['client_call_id'] == adapter['client_call_id'] == started['client_call_id'] == call_id(expected_run_id, started['key']), 'Recovery call ID mismatch')
    require(sidecar['request_id'] == adapter['request_id'] == started['request_id'] == started['key'][0], 'Recovery request mismatch')
    require(started['payload'] == expected_payload and sidecar['payload_sha256'] == adapter['payload_sha256'] == started['payload_sha256'] == run.digest(expected_payload), 'Recovery payload mismatch')
    require(adapter['base_url'] == started['base_url'] and adapter['phase'] == started['phase'] == 'query', 'Recovery endpoint/phase mismatch')
    require(adapter['content'] == sidecar['server_returned_content'] == sidecar['physical_completion']['returned_content'], 'Recovery returned text differs from server evidence')
    require(adapter['usage'] == sidecar['usage'] == sidecar['physical_completion']['usage'] and original.valid_usage(adapter['usage']), 'Recovery usage differs from server evidence')
    require(adapter['finish_reason'] == sidecar['finish_reason'], 'Recovery finish reason differs from evidence')
    return copy.deepcopy(adapter)


def expected_payload(output, key):
    return original.read(output / 'preflight_prompts' / stem_for(key))


def verify_reader(row, key, ctx, recovered=False):
    output, rid = ctx['output'], ctx['run_id']
    require(key_of(row) == key and row['call_id'] == row['client_call_id'] == call_id(rid, key), 'Reader result identity mismatch')
    require(row['run_id'] == rid, 'Reader result run mismatch')
    request = ctx['by_id'][key[0]]
    require(row['user_id'] == request['user_id'] and row['domain'] == request['domain'], 'Reader user/domain mismatch')
    started = original.read(output / 'calls' / (row['call_id'] + '.started.json'))
    payload = expected_payload(output, key)
    require(started['key'] == list(key) and started['payload'] == payload and started['payload_sha256'] == run.digest(payload), 'Saved call differs from frozen preflight')
    if recovered:
        record = ctx['adapter']
        require(not (output / 'calls' / (row['call_id'] + '.result.json')).exists(), 'Recovered HTTP result cache must remain absent')
        require(row.get('reconstructed_from_server') is True and row.get('original_http_delivery_received') is False
                and row.get('elapsed_seconds') is None and row.get('recovery_provenance') == ctx['provenance'], 'Missing explicit recovery provenance')
    else:
        record = original.read(output / 'calls' / (row['call_id'] + '.result.json'))
        require(record['status'] == 'ok' and record['client_call_id'] == row['call_id'] and record['payload_sha256'] == run.digest(payload), 'Original HTTP completion mismatch')
        require(not row.get('reconstructed_from_server', False), 'Unexpected extra recovered result')
    require(row['raw_response'] == record['content'] and row['usage'] == record['usage'] and row['finish_reason'] == record['finish_reason'], 'Reader result differs from completion')
    reverse = {alias: item for item, alias in request['candidate_aliases'].items()}
    parsed = run.strict_ranking(record['content'], set(reverse))
    if record['finish_reason'] == 'length':
        parsed['errors'].append('truncated_reader_output')
        parsed['valid'] = False
    require(row['valid'] == parsed['valid'] and row['errors'] == parsed['errors'] and row['parse'] == parsed, 'Reader parse mismatch')
    require(row['ranking'] == ([reverse[item] for item in parsed['ranking']] if parsed['valid'] else []), 'Reader item ranking mismatch')
    require(row['input_tokens'] == record['usage']['prompt_tokens'] and row['output_tokens'] == record['usage']['completion_tokens'], 'Reader token aliases mismatch')
    require(original.read(output / 'results' / stem_for(key)) == row, 'Reader file/ledger disagreement')


def prepare(args):
    output, fixture = args.output_dir.resolve(), args.fixture_dir.resolve()
    manifest = original.read(output / 'manifest.json')
    frozen = manifest['configuration']
    require(frozen['shard_index'] == 2 and frozen['num_shards'] == 3 and frozen['base_url'] == 'http://127.0.0.1:18093/v1', 'This recovery is restricted to the original shard 2 endpoint')
    runner_args = SimpleNamespace(fixture_dir=fixture, output_dir=output, engine=frozen['model'], base_url=frozen['base_url'],
                                  shard_index=2, num_shards=3, request_ids_file=None, preflight_only=False, resume=True, timeout=180)
    rows = jsonl(fixture / 'requests.jsonl')
    require(len({row['request_id'] for row in rows}) == len({row['user_id'] for row in rows}) == len(rows), 'Duplicate fixture user/request')
    for row in rows:
        run.validate_request(row)
    require(run.configuration(runner_args, rows) == frozen, 'Original manifest/configuration/source hash changed')
    lock_path = output.parent / 'EXECUTION_LOCK.json'
    execution_lock = original.read(lock_path)
    require(execution_lock.get('status') == 'PASS' and execution_lock['fixture_inputs'] == frozen['fixture_inputs']
            and execution_lock['source_hashes'] == frozen['source_hashes'], 'Original execution gate mismatch')
    smoke_gate = original.read(output.parent / 'SMOKE_GATE.json')
    require(smoke_gate.get('status') == 'PASS' and smoke_gate['execution_lock_sha256'] == original.file_hash(lock_path), 'Original smoke gate mismatch')
    active = run.assigned_rows(rows, 2, 3)
    expected = {(row['request_id'], order, arm) for row in active for order in run.ORDERS for arm in run.ARMS}
    require(len(expected) == EXPECTED_ROWS, 'Unexpected original shard size')
    sidecar_path = args.recovery_sidecar.resolve()
    sidecar = original.read(sidecar_path)
    recovery_key = tuple(sidecar['key'])
    require(recovery_key in expected, 'Recovery key outside shard')
    recovery_id = call_id(manifest['run_id'], recovery_key)
    require(sidecar['client_call_id'] == recovery_id, 'Recovery call ID outside expected keys')
    started_path = output / 'calls' / (recovery_id + '.started.json')
    require(started_path.exists() and not (output / 'calls' / (recovery_id + '.result.json')).exists(), 'Recovery requires exactly the original orphan, without a result cache')
    adapter = recovered_adapter(sidecar, original.read(started_path), expected_payload(output, recovery_key), manifest['run_id'])
    require(adapter['base_url'] == frozen['base_url'], 'Recovery changed original endpoint')
    provenance = {'sidecar_path': str(sidecar_path), 'sidecar_sha256': original.file_hash(sidecar_path), 'adapter_schema': RECOVERY_SCHEMA}
    ctx = {'output': output, 'runner_args': runner_args, 'run_id': manifest['run_id'], 'configuration': frozen,
           'by_id': {row['request_id']: row for row in active}, 'expected': expected, 'recovery_key': recovery_key,
           'recovery_id': recovery_id, 'adapter': adapter, 'provenance': provenance}
    ledger = output / 'results.jsonl'
    existing = jsonl(ledger)
    existing_keys = {key_of(row) for row in existing}
    require(len(existing) == len(existing_keys) == EXPECTED_EXISTING_ROWS and existing_keys < expected
            and recovery_key not in existing_keys, 'Unexpected existing reader inventory')
    for row in existing:
        verify_reader(row, key_of(row), ctx)
    require({path.name for path in (output / 'results').glob('*.json')} == {stem_for(key) for key in existing_keys}, 'Extra/unledgered reader result')
    existing_ids = {call_id(ctx['run_id'], key) for key in existing_keys}
    started_ids = {path.name[:-len('.started.json')] for path in (output / 'calls').glob('*.started.json')}
    result_ids = {path.name[:-len('.result.json')] for path in (output / 'calls').glob('*.result.json')}
    validate_initial_calls(started_ids, result_ids, existing_ids, recovery_id)
    new_keys = expected - existing_keys - {recovery_key}
    require(len(new_keys) == EXPECTED_NEW_CALLS, 'Unexpected unattempted call budget')
    require(all((output / 'preflight_prompts' / stem_for(key)).is_file() for key in expected), 'Missing frozen preflight payload')
    immutable = [output / 'manifest.json', lock_path, output.parent / 'SMOKE_GATE.json', sidecar_path,
                 *(output / 'calls').glob('*.json'), *(output / 'results').glob('*.json')]
    immutable_hashes = {str(path): original.file_hash(path) for path in immutable}
    ledger_bytes = ledger.read_bytes()
    plan = {'schema': 'cross_domain_transfer_explicit_recovery_attempt_v1', 'run_id': ctx['run_id'],
            'fixture_dir': str(fixture), 'output_dir': str(output), 'recovery_sidecar': str(sidecar_path),
            'source_hashes': frozen['source_hashes'], 'wrapper_sha256': original.file_hash(Path(__file__)),
            'sidecar_sha256': provenance['sidecar_sha256'], 'execution_lock_sha256': original.file_hash(lock_path),
            'expected_reader_rows': EXPECTED_ROWS, 'existing_reader_rows': EXPECTED_EXISTING_ROWS,
            'allowed_new_model_calls': EXPECTED_NEW_CALLS, 'allowed_recovered_server_completions': 1,
            'recovery_key': list(recovery_key), 'recovery_call_id': recovery_id,
            'new_call_keys': [list(key) for key in sorted(new_keys)], 'immutable_original_files': immutable_hashes,
            'initial_reader_ledger_bytes': len(ledger_bytes), 'initial_reader_ledger_sha256': hashlib.sha256(ledger_bytes).hexdigest(),
            'original_http_delivery_received': False, 'original_http_result_cache_will_be_written': False}
    ctx.update(new_keys=new_keys, plan=plan)
    return ctx


class BudgetedRecoveryClient(original.Client):
    context = None

    def call(self, key, messages, cap, phase, request_id):
        ctx = self.context
        key = tuple(key)
        payload = original.api_payload(self.model, messages, cap)
        require(key in ctx['expected'] and request_id == key[0] and phase == 'query', 'Unknown call key or phase outside continuation budget')
        require(self.run_id == ctx['run_id'] and self.output.resolve() == ctx['output']
                and self.base_url == ctx['configuration']['base_url'], 'Continuation client identity changed')
        require(payload == expected_payload(ctx['output'], key), 'Continuation payload differs from frozen preflight')
        if key == ctx['recovery_key']:
            require(ctx['recovery_returns'] == 0 and run.digest(payload) == ctx['adapter']['payload_sha256'], 'Duplicate or mismatched recovered call')
            ctx['recovery_returns'] += 1
            original.append(ctx['attempt'] / 'recovery_events.jsonl', {'event': 'original_server_completion_reused_without_http', 'key': list(key),
                            'client_call_id': ctx['recovery_id'], 'time': original.now(), 'recovery_provenance': ctx['provenance']})
            return copy.deepcopy(ctx['adapter'])
        require(key in ctx['new_keys'] and key not in ctx['issued_keys'] and len(ctx['issued_keys']) < EXPECTED_NEW_CALLS, 'Call is outside the exact unattempted budget')
        cid = call_id(self.run_id, key)
        require(not any((self.output / 'calls' / (cid + suffix)).exists() for suffix in ('.started.json', '.result.json')), 'Refusing to resend an attempted call')
        ctx['issued_keys'].add(key)
        original.append(ctx['attempt'] / 'new_model_call_intents.jsonl', {'key': list(key), 'client_call_id': cid,
                        'payload_sha256': run.digest(payload), 'time': original.now(), 'max_http_retries': 0})
        return super().call(list(key), messages, cap, phase, request_id)


def annotate_recovered(value, ctx):
    if value.get('schema') == 'cross_domain_transfer_result_v1' and value.get('client_call_id') == ctx['recovery_id']:
        require(key_of(value) == ctx['recovery_key'] and value['raw_response'] == ctx['adapter']['content']
                and value['usage'] == ctx['adapter']['usage'], 'Recovered reader result does not match the sidecar')
        value.update(reconstructed_from_server=True, original_http_delivery_received=False,
                     recovery_provenance=ctx['provenance'], elapsed_seconds=None)


def complete(ctx):
    output, plan = ctx['output'], ctx['plan']
    require(ctx['issued_keys'] == ctx['new_keys'] and ctx['recovery_returns'] == 1, 'Attempt did not finish its exact call budget')
    for path, expected_hash in plan['immutable_original_files'].items():
        require(original.file_hash(Path(path)) == expected_hash, 'An original artifact changed: ' + path)
    data = (output / 'results.jsonl').read_bytes()
    require(hashlib.sha256(data[:plan['initial_reader_ledger_bytes']]).hexdigest() == plan['initial_reader_ledger_sha256'], 'Original reader ledger prefix changed')
    rows = jsonl(output / 'results.jsonl')
    require(len(rows) == EXPECTED_ROWS and {key_of(row) for row in rows} == ctx['expected'], 'Incomplete or duplicate final reader keys')
    require({path.name for path in (output / 'results').glob('*.json')} == {stem_for(key) for key in ctx['expected']}, 'Final reader file inventory differs')
    ids = {call_id(ctx['run_id'], key) for key in ctx['expected']}
    require({path.name[:-len('.started.json')] for path in (output / 'calls').glob('*.started.json')} == ids, 'Final call-start inventory differs')
    require({path.name[:-len('.result.json')] for path in (output / 'calls').glob('*.result.json')} == ids - {ctx['recovery_id']}, 'Final HTTP completion inventory differs')
    for row in rows:
        verify_reader(row, key_of(row), ctx, recovered=key_of(row) == ctx['recovery_key'])
    require(run.configuration(ctx['runner_args'], jsonl(ctx['runner_args'].fixture_dir / 'requests.jsonl')) == ctx['configuration'], 'Frozen source or fixture changed during continuation')
    return {'status': 'PASS', 'run_id': ctx['run_id'], 'source_hashes': plan['source_hashes'], 'wrapper_sha256': plan['wrapper_sha256'],
            'sidecar_sha256': plan['sidecar_sha256'], 'attempt_plan_path': str(ctx['attempt'] / 'PLAN.json'),
            'attempt_plan_sha256': original.file_hash(ctx['attempt'] / 'PLAN.json'),
            'expected_reader_rows': EXPECTED_ROWS, 'unique_reader_rows': len(rows), 'newly_issued_model_calls': len(ctx['issued_keys']),
            'recovered_server_completions': 1, 'original_http_received_calls': EXPECTED_ROWS - 1,
            'original_recovered_result_cache_present': False, 'result_ledger_sha256': original.file_hash(output / 'results.jsonl'),
            'runtime_physical_audit_still_required': True, 'finished_utc': original.now()}


def worker(args):
    attempt = args.attempt_dir.resolve()
    with (attempt / '.attempt.lock').open('x') as lock, reader_lock(args.output_dir):
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not any((attempt / name).exists() for name in ('STARTED.json', 'COMPLETE.json', 'FAILED.json')), 'Attempt was already started')
        ctx = prepare(args)
        require(ctx['plan'] == original.read(attempt / 'PLAN.json'), 'Continuation plan changed after launch preflight')
        ctx.update(attempt=attempt, issued_keys=set(), recovery_returns=0)
        original.save_new(attempt / 'STARTED.json', {'run_id': ctx['run_id'], 'time': original.now(), 'plan_sha256': original.file_hash(attempt / 'PLAN.json')})
        BudgetedRecoveryClient.context = ctx
        previous_client, previous_save, previous_append = run.Client, run.save_new, run.append
        def save_hook(path, value):
            annotate_recovered(value, ctx)
            previous_save(path, value)
        def append_hook(path, value):
            annotate_recovered(value, ctx)
            previous_append(path, value)
        run.Client, run.save_new, run.append = BudgetedRecoveryClient, save_hook, append_hook
        try:
            run.run_locked(ctx['runner_args'])
        finally:
            run.Client, run.save_new, run.append = previous_client, previous_save, previous_append
        marker = complete(ctx)
        original.save_new(attempt / 'COMPLETE.json', marker)
        print(json.dumps(marker), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--recovery-sidecar', required=True, type=Path)
    parser.add_argument('--attempt-dir', required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-only', action='store_true')
    mode.add_argument('--launch-detached', action='store_true')
    mode.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.attempt_dir = args.attempt_dir.resolve()
    require(args.output_dir not in args.attempt_dir.parents and args.attempt_dir != args.output_dir, 'Attempt directory must be separate from original shard')
    if args.worker:
        try:
            worker(args)
        except BaseException as exc:
            failure = {'status': 'FAILED', 'error_type': type(exc).__name__, 'error': str(exc), 'traceback': traceback.format_exc(), 'finished_utc': original.now()}
            if args.attempt_dir.is_dir() and not (args.attempt_dir / 'FAILED.json').exists():
                original.save_new(args.attempt_dir / 'FAILED.json', failure)
            print(json.dumps(failure), flush=True)
            raise SystemExit(2)
        return
    args.attempt_dir.mkdir(parents=True, exist_ok=False)
    with reader_lock(args.output_dir):
        ctx = prepare(args)
        original.save_new(args.attempt_dir / 'PLAN.json', ctx['plan'])
        if args.check_only:
            preview = run.strict_ranking(ctx['adapter']['content'], set(ctx['by_id'][ctx['recovery_key'][0]]['candidate_aliases'].values()))
            result = {'status': 'PASS', 'mode': 'check_only_no_http', 'run_id': ctx['run_id'], 'expected_reader_rows': EXPECTED_ROWS,
                      'existing_reader_rows': EXPECTED_EXISTING_ROWS, 'allowed_new_model_calls': EXPECTED_NEW_CALLS,
                      'allowed_recovered_server_completions': 1, 'recovered_output_valid': preview['valid'],
                      'recovered_output_errors': preview['errors'], 'sidecar_sha256': ctx['provenance']['sidecar_sha256'],
                      'wrapper_sha256': ctx['plan']['wrapper_sha256'], 'original_artifacts_modified': False, 'model_calls_issued': 0}
            original.save_new(args.attempt_dir / 'CHECK_ONLY_PASS.json', result)
            print(json.dumps(result), flush=True)
            return
    command = [sys.executable, '-B', '-u', str(Path(__file__).resolve()), '--worker', '--fixture-dir', str(args.fixture_dir.resolve()),
               '--output-dir', str(args.output_dir), '--recovery-sidecar', str(args.recovery_sidecar.resolve()), '--attempt-dir', str(args.attempt_dir)]
    with (args.attempt_dir / 'stdout.log').open('xb') as stdout:
        child = subprocess.Popen(command, cwd=str(run.ROOT), stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.STDOUT,
                                 start_new_session=True, close_fds=True)
    launched = {'status': 'LAUNCHED_NOT_COMPLETED', 'pid': child.pid, 'command': command, 'stdout': str(args.attempt_dir / 'stdout.log'),
                'completion_marker': str(args.attempt_dir / 'COMPLETE.json'), 'failure_marker': str(args.attempt_dir / 'FAILED.json'), 'started_utc': original.now()}
    original.save_new(args.attempt_dir / 'LAUNCHED.json', launched)
    print(json.dumps(launched), flush=True)


if __name__ == '__main__':
    main()
