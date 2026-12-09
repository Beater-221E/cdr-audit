#!/usr/bin/env python3
"""Outcome-blind API runtime audit. Never opens cases/results/reader DONE files."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def countkey(value):
    return '<not reported>' if value is None else str(value)


def parse_aliases(text, allowed):
    if not isinstance(text, str):
        return 'invalid', 'not_string'
    text = text.strip()
    try:
        values = json.loads(text)
        fmt = 'json'
    except (ValueError, TypeError):
        if not re.fullmatch(r'\[\s*C[0-9]+(?:\s*,\s*C[0-9]+){9}\s*\]', text):
            return 'invalid', 'not_json_or_exact_bare_alias_array'
        values = [part.strip() for part in text[1:-1].split(',')]
        fmt = 'bare_alias_array'
    if not isinstance(values, list) or len(values) != 10:
        return 'invalid', 'not_exactly_ten'
    if not all(isinstance(value, str) for value in values):
        return 'invalid', 'non_string_alias'
    if len(set(values)) != 10:
        return 'invalid', 'duplicate_alias'
    if not set(values) <= allowed:
        return 'invalid', 'unknown_alias'
    return fmt, None


def usage(response):
    u = response.get('usage') or {}
    prompt = u.get('prompt_tokens', u.get('input_tokens'))
    completion = u.get('completion_tokens', u.get('output_tokens'))
    c = u.get('completion_tokens_details') or u.get('output_tokens_details') or {}
    p = u.get('prompt_tokens_details') or u.get('input_tokens_details') or {}
    total = u.get('total_tokens')
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return dict(input_tokens=prompt, output_tokens=completion, total_tokens=total,
                reasoning_tokens=c.get('reasoning_tokens'), cached_input_tokens=p.get('cached_tokens'),
                api_usage=u, usage_complete=prompt is not None and completion is not None)


def audit_shard(shard):
    config = read(shard/'config.json')
    assert config['schema'] == 'memory-boundary-api-v1'
    stage = config['stage']
    assert stage in ('reader', 'writer')
    started = time.time()
    # A fixed list of atomically completed call records, not an evolving denominator.
    folders = sorted(p for p in (shard/'call_cache').glob('*') if p.is_dir())
    files = [folder/'call.json' for folder in folders if (folder/'call.json').exists()]
    errors, calls, attempts, resumed_records = [], [], [], 0
    counters = {name: Counter() for name in (
        'status', 'requested_model', 'returned_model', 'system_fingerprint', 'finish_reason',
        'attempt_count', 'ranking_format', 'format_error', 'http_status', 'attempt_status',
        'unknown_cost_cause', 'unknown_cost_era', 'rate_header_names', 'reasoning_tokens',
        'attempt_era', 'usage_missing_field', 'visible_alias_count')}
    totals = Counter()

    def check(ok, name, call_id):
        if not ok:
            errors.append(dict(check=name, call_id=call_id))

    for path in files:
        call, folder = read(path), path.parent
        cid = call['call_id']
        calls.append(call)
        req = read(folder/'request.json')
        check(cid == folder.name == req['call_id'], 'call_id_folder', cid)
        check(call['request'] == req['request'], 'payload_equality', cid)
        check(call['identity'] == req['identity'], 'identity_equality', cid)
        check(call['request_sha256'] == req['request_sha256'] == digest(req['request']), 'payload_digest', cid)
        check(cid == digest(['memory-boundary-api-v1', req['endpoint'], req['identity'], req['request']]), 'call_id_digest', cid)
        check(req['request']['temperature'] == 0 and req['request']['chat_template_kwargs'] == {'enable_thinking': False}, 'generation_settings', cid)
        check(req['request']['model'] == config['model'] == call['api_model_requested'], 'requested_model', cid)
        local_attempts = [read(p) for p in sorted(folder.glob('attempt_*.json'))]
        check(len(local_attempts) == call['attempts'] and 1 <= len(local_attempts) <= 1+config['http_retries'], 'attempt_budget', cid)
        check([a['attempt'] for a in local_attempts] == list(range(1, len(local_attempts)+1)), 'attempt_sequence', cid)
        check(call['retry_count'] == len(local_attempts)-1, 'retry_count', cid)
        check(call['unknown_cost_attempts'] == sum(a.get('cost_unknown', True) for a in local_attempts), 'unknown_cost_count', cid)
        check(call['retry_cost_unknown'] == any(a.get('cost_unknown', True) for a in local_attempts[:-1]), 'retry_unknown_flag', cid)
        resumed_records += len(list(folder.glob('call_before_retry_*.json')))
        for attempt in local_attempts:
            attempts.append(dict(call_id=cid, **attempt))
            era = 'rate_governed' if 'requests_per_minute' in attempt else 'legacy_before_rate_gate'
            counters['attempt_era'][era] += 1
            counters['http_status'][countkey(attempt.get('http_status'))] += 1
            counters['attempt_status'][countkey(attempt.get('status'))] += 1
            counters['rate_header_names'].update(attempt.get('rate_limit_headers', {}).keys())
            if attempt.get('cost_unknown', True):
                counters['unknown_cost_cause'][str(attempt.get('http_status', attempt.get('error_kind', attempt.get('status'))))] += 1
                counters['unknown_cost_era'][era] += 1
            if 'requests_per_minute' in attempt:
                check(attempt['requests_per_minute'] == config['requests_per_minute'], 'attempt_rate_policy', cid)
                if attempt.get('http_status') == 429:
                    check(attempt.get('global_cooldown_seconds', 0) >= 60, 'rate_limit_cooldown', cid)
            if attempt.get('response_file'):
                response = read(folder/attempt['response_file'])
                check(attempt['usage'] == response.get('usage', {}), 'attempt_raw_usage', cid)
                check(attempt.get('cost_unknown', True) == (not usage(response)['usage_complete']), 'attempt_usage_known', cid)
        for name, field in [('status','status'), ('requested_model','api_model_requested'), ('returned_model','api_model_returned'), ('system_fingerprint','system_fingerprint'), ('finish_reason','finish_reason'), ('attempt_count','attempts'), ('reasoning_tokens','reasoning_tokens')]:
            counters[name][countkey(call.get(field))] += 1
        for field in ('input_tokens', 'output_tokens', 'total_tokens', 'reasoning_tokens', 'cached_input_tokens'):
            if call.get(field) is None:
                counters['usage_missing_field'][field] += 1
            else:
                totals[field] += call[field]
        totals['unknown_cost_attempts'] += call['unknown_cost_attempts']
        totals['hit_output_cap'] += bool(call['hit_output_cap'])
        if call['response_path'] is not None:
            response = read(folder/'response.json')
            u = usage(response)
            for field, value in u.items():
                check(call[field] == value, 'response_'+field, cid)
            choice = (response.get('choices') or [{}])[0]
            content = (choice.get('message') or {}).get('content')
            check(call['text'] == (content if isinstance(content, str) else ''), 'response_content', cid)
            check(call['api_model_returned'] == response.get('model'), 'response_model', cid)
            check(call['system_fingerprint'] == response.get('system_fingerprint'), 'response_fingerprint', cid)
            check(call['finish_reason'] == choice.get('finish_reason'), 'response_finish_reason', cid)
            check(call['hit_output_cap'] == (choice.get('finish_reason') == 'length'), 'output_cap_flag', cid)
            if u['usage_complete']:
                check(u['total_tokens'] == u['input_tokens']+u['output_tokens'], 'token_sum', cid)
            if u['reasoning_tokens'] is not None:
                check(0 <= u['reasoning_tokens'] <= u['output_tokens'], 'reasoning_subset', cid)
        if stage == 'reader':
            user_messages = [m['content'] for m in req['request']['messages'] if m['role'] == 'user']
            check(len(user_messages) == 1 and '\nCandidates:\n' in user_messages[0], 'candidate_payload_marker', cid)
            payload = user_messages[0].rsplit('\nCandidates:\n', 1)[-1]
            allowed = set(re.findall(r'^\s*(C[0-9]+)\s*\|', payload, flags=re.MULTILINE))
            counters['visible_alias_count'][str(len(allowed))] += 1
            check(len(allowed) in (20,50), 'candidate_alias_count', cid)
            fmt, reason = parse_aliases(call['text'], allowed)
            if call['status'] != 'ok':
                fmt, reason = 'invalid', 'api_'+call['status']
            counters['ranking_format'][fmt] += 1
            if reason:
                counters['format_error'][reason] += 1
    # Only complete writer ledgers; reader DONE/results deliberately never opened.
    writer_ledger_checked = False
    if stage == 'writer':
        exported = [json.loads(line) for line in (shard/'calls.jsonl').read_text().splitlines() if line]
        exported_by_id = {row['call_id']: row for row in exported}
        check(len(exported) == len(exported_by_id) == len(calls), 'writer_ledger_size', 'writer')
        for call in calls:
            check(all(exported_by_id[call['call_id']].get(k) == v for k,v in call.items()), 'writer_cache_export', call['call_id'])
        exported_attempts = [json.loads(line) for line in (shard/'attempts.jsonl').read_text().splitlines() if line]
        check(sorted(map(digest, attempts)) == sorted(map(digest, exported_attempts)), 'writer_attempt_export', 'writer')
        done = read(shard/'DONE.json')
        check(done['jobs'] == config['selected_jobs'] == len(calls), 'writer_completion', 'writer')
        check(done['records_sha256'] == digest(exported), 'writer_records_digest', 'writer')
        check(done['config_sha256'] == digest(config), 'writer_config_digest', 'writer')
        for key in ('input_tokens','output_tokens','reasoning_tokens','cached_input_tokens','unknown_cost_attempts'):
            check(done[key] == totals[key], 'writer_done_'+key, 'writer')
        check(done['hit_caps'] == totals['hit_output_cap'], 'writer_done_hit_caps', 'writer')
        writer_ledger_checked = True
    governed = sorted(a['started_unix'] for a in attempts if 'requests_per_minute' in a)
    spacing = [b-a for a,b in zip(governed, governed[1:])]
    interval = 60/config['requests_per_minute']
    left, max_minute = 0, 0
    for right, current in enumerate(governed):
        while governed[left] <= current-60:
            left += 1
        max_minute = max(max_minute, right-left+1)
    return dict(path=str(shard),stage=stage, snapshot_started_utc=datetime.fromtimestamp(started,timezone.utc).isoformat(),
                snapshot_finished_utc=datetime.now(timezone.utc).isoformat(), config_sha256=digest(config),
                selected_jobs=config['selected_jobs'], completed_cache_records=len(calls),
                pending_cache_folders_at_snapshot=len(folders)-len(files), formal_config=dict(model=config['model'],concurrency=config['concurrency'],requests_per_minute=config['requests_per_minute'],http_retries=config['http_retries'],code_sha256=config['code_sha256']),
                provider_usage_totals=dict(totals), distributions={k:dict(v) for k,v in counters.items()},
                preserved_prior_terminal_records=resumed_records, attempt_records=len(attempts),writer_export_ledger_checked=writer_ledger_checked,
                rate_gate_observation=dict(governed_attempts=len(governed),minimum_start_gap_seconds=min(spacing) if spacing else None,
                    expected_gap_seconds=interval,start_gaps_below_expected_minus_10ms=sum(gap < interval-.01 for gap in spacing),max_observed_starts_in_60_seconds=max_minute,
                    note='Wall-clock diagnostics on completed-call attempts only; legacy starts excluded. In-flight attempts are not counted.'),
                errors=errors, status='passed' if not errors else 'failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--llm-root', type=Path, default=Path('runs/memory_boundary_v6/llm'))
    parser.add_argument('--readers', nargs='+', default=['glm53'])
    parser.add_argument('--output', type=Path, default=Path('reports/memory_boundary_v6/runtime_audit.json'))
    args = parser.parse_args()
    shards = sorted((args.llm_root/'writer').glob('shard_*'))
    for reader in args.readers:
        shards += sorted((args.llm_root/reader).glob('shard_*'))
    assert shards, 'No formal shard directories'
    result = dict(audit='outcome-blind runtime and provider-usage audit',network_calls=0,model_inference_calls=0,
                  recommendation_outcomes_read=False,reader_done_files_read=False,prepared_cases_read=False,
                  exclusions=['smoke','api_initial_attempt','all results.jsonl','reader DONE.json'],
                  accounting_note='Totals sum known reported provider usage; unknown-cost attempts cannot establish a complete bill. Reasoning is included in completion, and cached input is not subtracted.',
                  live_reader_note='Each shard uses a fixed completed-call snapshot. Later calls and in-flight attempts are excluded. Format validity is checked against supplied aliases without relevance labels.',
                  shards=[audit_shard(shard) for shard in shards])
    result['status'] = 'passed' if all(s['status'] == 'passed' for s in result['shards']) else 'failed'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if result['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
