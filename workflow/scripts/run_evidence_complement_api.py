#!/usr/bin/env python3
"""V8 fixed-input inference. Never loads held-out labels or computes quality.

Exact same-user/stage/phase payloads share a physical call, including preflight.
Cached transport attempts are durable; semantic failures are never retried.
"""
from __future__ import annotations
import argparse
from collections import Counter
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_evidence_coverage_api_v3 as v7
from prepare_evidence_complement_v8 import verify_frozen
from prepare_evidence_coverage_text import writer_messages

read, write, digest, sha = v7.read, v7.write, v7.digest, v7.sha_file
SCHEMA = 'evidence-complement-v8-api-1'
CORE = ('TA_none', 'TA_MA', 'TA_MB', 'TB_none', 'TB_MA', 'TB_MB')
COMPETITIVE = ('TA_recent', 'TA_relevance', 'TA_mmr', 'TA_coverage_relevance', 'TA_coverage_summary')
NATURAL = ('full_none', 'full_oov', 'full_warm', 'full_relevance')


def freeze(path, value):
    v7.freeze(Path(path), value)


def raw_rank(case, state):
    pairs = zip(case['candidate_ids'], case['scores'][state]['raw'])
    return [item for item, score in sorted(pairs, key=lambda pair: (-pair[1], pair[0]))]


def memory_for(case, assets, method, summary=None):
    state, name = method.split('_', 1)
    if name == 'none':
        return '', 0
    if name in ('MA', 'MB'):
        mem = case['memories'][name]
    elif name == 'coverage_summary':
        if summary is None:
            raise ValueError('Summary unavailable')
        return summary['text'], summary['reference_tokens']
    else:
        mem = assets[case['request_id']]['memories'][name]
    return mem['text'], mem['reference_tokens']


def make_case(case, assets, method, summary=None):
    """Whitelist reader fields. Target labels cannot enter messages or identity."""
    state = method.split('_', 1)[0]
    if state not in ('TA', 'TB', 'full'):
        raise ValueError('Unknown state')
    memory, reference_tokens = memory_for(case, assets, method, summary)
    ids = case['candidate_ids']
    scores = case['scores'][state]['display']
    payload = '\n'.join(f"{case['aliases'][item]} | score={score:.6f} | {case['candidate_text'][item]}"
                        for item, score in zip(ids, scores))
    messages = [dict(role='system', content=v7.SYSTEM), dict(role='user', content=case['request'] +
        '\nPersonal memory:\n' + (memory or 'None supplied.') + '\nCandidates:\n' + payload + v7.FORMAT_USER_APPEND)]
    return dict(request_id=case['request_id'], user_id=case['user_id'], domain=case['domain'],
        method=method, tool_state=state, history_length=len(case['history']),
        natural_oov_eligible=case['natural_oov_eligible'], memory_reference_tokens=reference_tokens,
        empty_memory=not bool(memory), memory_sha256=hashlib.sha256(memory.encode()).hexdigest(),
        candidate_pool_sha256=case['candidate_pool_sha256'], candidate_payload_sha256=digest(payload),
        direct_ranking=raw_rank(case, state)[:10], messages=messages,
        alias_to_item={alias: item for item, alias in case['aliases'].items()})


def methods_for(case, suite):
    methods = list(CORE) if suite in ('core', 'all') else []
    if suite in ('competitive', 'all'):
        methods.extend(COMPETITIVE)
    if suite in ('natural', 'all') and case['natural_oov_eligible']:
        methods.extend(NATURAL)
    return methods


def load_assets(path, cases):
    if path is None:
        return {}, None
    verify_frozen(Path(path).parent)
    value = read(path)
    rows = value.get('rows', value) if isinstance(value, dict) else value
    if isinstance(rows, list):
        rows = {row['request_id']: row for row in rows}
    for case in cases:
        asset = rows[case['request_id']]
        if asset['candidate_ids'] != case['candidate_ids']:
            raise ValueError('Baseline candidates differ')
        for name, memory in asset['memories'].items():
            if memory['reference_tokens'] > 192 or memory['reference_tokens'] < 0:
                raise ValueError('Selector reference budget violated')
            if memory['text_sha256'] != hashlib.sha256(memory['text'].encode()).hexdigest():
                raise ValueError('Memory text hash mismatch')
            history_ids = {event['item_id'] for event in case['history']}
            if not set(memory['item_ids']) <= history_ids:
                raise ValueError('Selector introduced nonhistory evidence')
        for name, ranking in asset['direct_rankings'].items():
            if len(ranking) != 50 or set(ranking) != set(case['candidate_ids']):
                raise ValueError('Direct baseline ranking is not candidate permutation')
    return rows, sha(path)


def config(args):
    overlay = read(args.overlay)
    if overlay['core_cells'] != list(CORE) or overlay['competitive_cells'] != list(COMPETITIVE) or overlay['natural_oov_cells'] != list(NATURAL):
        raise ValueError('Cell matrix differs from overlay')
    files = [Path(__file__), ROOT/'scripts/run_evidence_coverage_api_v3.py',
             ROOT/'scripts/run_memory_boundary_api.py', ROOT/'scripts/prepare_evidence_coverage_text.py',
             ROOT/'scripts/evidence_coverage_recovery_runtime.py', ROOT/'scripts/report_evidence_complement.py',
             ROOT/'scripts/report_evidence_coverage.py', ROOT/'scripts/plan_evidence_coverage_power.py',
             ROOT/'scripts/prepare_evidence_complement_v8.py']
    if not all(path.exists() for path in files):
        raise ValueError('Inference, analysis and runtime code must exist before freeze')
    canonical_tokenizer=ROOT/'data/models/Qwen2.5-7B-Instruct'
    if Path(args.tokenizer).resolve()!=canonical_tokenizer.resolve():
        raise ValueError('Summary reference tokenizer is frozen; alternate path requires a new protocol')
    tokenizer_files={str(path.relative_to(ROOT)):sha(path) for path in canonical_tokenizer.iterdir()
        if path.name in ('tokenizer.json','tokenizer_config.json','vocab.json','merges.txt','special_tokens_map.json') and path.is_file()}
    original=read(Path(args.prepared)/'manifest.json')['signature']['input_sha256']
    if not tokenizer_files or any(original.get(path)!=value for path,value in tokenizer_files.items()):
        raise ValueError('Frozen reference tokenizer files changed')
    return dict(schema=SCHEMA, overlay_sha256=sha(args.overlay),
        parent_protocol_sha256=sha(ROOT/'configs/evidence_complement_v8_protocol.json'),
        prepared_manifest_sha256=sha(Path(args.prepared)/'manifest.json'),
        prepared_done_sha256=sha(Path(args.prepared)/'DONE.json'),
        provider_reference_sha256=sha(args.provider_reference),provider_identity=read(args.provider_reference),
        reference_tokenizer_sha256=tokenizer_files,
        code_sha256={str(path.relative_to(ROOT)): sha(path) for path in files},
        model=args.model, base_url=args.base_url, temperature=0, reader_cap=256, writer_cap=128,
        concurrency=6, requests_per_minute=90, http_retries=3, timeout=180,
        label_access='none', physical_identity='same-user same-phase same-stage same messages, no logical method',
        checkpoint_sha256=read(Path(args.prepared)/'manifest.json')['signature']['input_sha256']['runs/evidence_coverage_v7/backend/cf.npz'])


def task(ctx, phase, case, messages, stage):
    ident = dict(schema=SCHEMA, config_sha256=digest(ctx), phase=phase,
        request_id=case['request_id'], user_id=case['user_id'], domain=case['domain'],
        checkpoint_sha256=ctx['checkpoint_sha256'], stage=stage,
        method='payload_' + stage, replicate_id=0, messages_sha256=digest(messages))
    key = digest(ident)
    return dict(key=key, identity=ident, messages=messages, cap=128 if stage == 'writer' else 256)


def clip_summary(text, tokenizer, cap=192):
    ids = tokenizer.encode(text, add_special_tokens=False)
    clipped = tokenizer.decode(ids[:cap], skip_special_tokens=True) if len(ids) > cap else text
    while len(tokenizer.encode(clipped, add_special_tokens=False)) > cap:
        clipped = clipped[:-1]
    return clipped, len(tokenizer.encode(clipped, add_special_tokens=False)), clipped != text


def summary_row(case, source, call, tokenizer):
    valid = call['status'] == 'ok' and call['finish_reason'] in ('stop', 'length') and bool(call['text'].strip())
    text, reference_tokens, clipped = clip_summary(call['text'], tokenizer) if valid else ('', 0, False)
    return dict(request_id=case['request_id'], user_id=case['user_id'], domain=case['domain'],
        valid=valid, text=text, raw_text=call['text'], reference_tokens=reference_tokens,
        reference_budget_clipped=clipped, source_memory_sha256=source['text_sha256'],
        text_sha256=hashlib.sha256(text.encode()).hexdigest(), call_id=call['call_id'],
        **{key: call[key] for key in ('input_tokens','output_tokens','reasoning_tokens','usage_complete',
           'unknown_cost_attempts','finish_reason','status','hit_output_cap')})


def prediction(material, call, ctx, phase, writer=None):
    aliases, error, fmt = v7.shared.strict_ranking(call['text'], list(material['alias_to_item']))
    valid = call['status'] == 'ok' and aliases is not None and call['finish_reason'] in ('stop', 'length')
    ranking = [material['alias_to_item'][alias] for alias in aliases] if valid else material['direct_ranking']
    row = {key: val for key, val in material.items() if key not in ('messages','alias_to_item')}
    row.update(phase=phase, config_sha256=digest(ctx), ranking=ranking, valid=valid,
        fallback_used=not valid, fallback_policy='own_state_raw_score_top10', ranking_format=fmt,
        parse_error=error, response=call['text'], call_id=call['call_id'],
        canonical_payload_sha256=call['request_sha256'], messages_sha256=digest(material['messages']),
        reader_call_executed=True, writer_valid=writer['valid'] if writer else None,
        writer_call_id=writer['call_id'] if writer else None,
        writer_reference_budget_clipped=writer['reference_budget_clipped'] if writer else False)
    for key in ('input_tokens','output_tokens','reasoning_tokens','usage_complete','unknown_cost_attempts',
                'api_model_returned','system_fingerprint','finish_reason','status','hit_output_cap'):
        row[key] = call[key]
    for key in ('input_tokens','output_tokens','reasoning_tokens','unknown_cost_attempts'):
        row['writer_' + key] = writer[key] if writer else 0
    return row


def direct_rows(cases, assets):
    rows = []
    for case in cases:
        ranks = {'direct_' + state: raw_rank(case, state) for state in ('TA','TB','full')}
        for name, ranking in assets.get(case['request_id'], {}).get('direct_rankings', {}).items():
            ranks['direct_' + name] = ranking
        for method, ranking in ranks.items():
            rows.append(dict(request_id=case['request_id'], user_id=case['user_id'], domain=case['domain'],
                method=method, ranking=ranking[:10], valid=True, input_tokens=0, output_tokens=0,
                writer_input_tokens=0, writer_output_tokens=0, history_length=len(case['history'])))
    return rows


def execute(args, client, ctx, cases, assets, specs, pdir):
    summaries = {}
    need_summary = {case['request_id']: case for case, method in specs if method == 'TA_coverage_summary'}
    if need_summary:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        writer_tasks = {}
        writer_keys = {}
        for rid, case in need_summary.items():
            memory = assets[rid]['memories']['coverage_relevance']
            job = task(ctx, args.phase, case, writer_messages(memory['text']), 'writer')
            writer_tasks[job['key']] = job
            writer_keys[rid] = job['key']
        jobs = sorted(writer_tasks.values(), key=lambda job: digest(['v8-writer-order', job['key']]))
        answers = v7.bounded_calls(client, jobs, pdir, 1 if args.command == 'preflight' else 6)
        for rid, case in need_summary.items():
            summaries[rid] = summary_row(case, assets[rid]['memories']['coverage_relevance'], answers[writer_keys[rid]], tokenizer)
        v7.merge_rows(pdir/'memories.jsonl', list(summaries.values()), ('request_id',))
    jobs, logical, unavailable = {}, [], []
    for case, method in specs:
        summary = summaries.get(case['request_id']) if method == 'TA_coverage_summary' else None
        if summary is not None and not summary['valid']:
            unavailable.append((case, method, summary))
            method = 'TA_none'
        material = make_case(case, assets, method, summary)
        job = task(ctx, args.phase, case, material['messages'], 'reader')
        jobs[job['key']] = job
        logical.append((material, job['key'], summary if method.endswith('_summary') else None))
    ordered = sorted(jobs.values(), key=lambda job: digest(['v8-reader-order', job['key']]))
    answers = v7.bounded_calls(client, ordered, pdir, 1 if args.command == 'preflight' else 6)
    rows = [prediction(material, answers[key], ctx, args.phase, writer) for material, key, writer in logical]
    rows = list({(row['request_id'], row['method']): row for row in rows}.values())
    lookup = {(row['request_id'], row['method']): row for row in rows}
    for case, method, summary in unavailable:
        row = copy.deepcopy(lookup[case['request_id'], 'TA_none'])
        row.update(method=method, valid=False, fallback_used=True, writer_valid=False,
            reader_call_executed=False, fallback_policy='unavailable_summary_uses_own_state_cached_none',
            fallback_source_method='TA_none', writer_call_id=summary['call_id'])
        for key in ('input_tokens','output_tokens','reasoning_tokens','unknown_cost_attempts'):
            row['writer_' + key] = summary[key]
        rows.append(row)
    allrows = v7.merge_rows(pdir/'predictions.jsonl', rows, ('request_id','method'))
    v7.merge_rows(pdir/'direct_results.jsonl', direct_rows(cases, assets), ('request_id','method'))
    actual = [lookup for lookup in rows if (lookup['request_id'], lookup['method']) in {(case['request_id'], method) for case, method in specs}]
    valid_fraction = sum(row['valid'] for row in actual) / len(actual) if actual else 0
    by_method={}
    for row in actual:
        item=by_method.setdefault(row['method'],dict(rows=0,valid=0))
        item['rows']+=1
        item['valid']+=int(row['valid'])
    ready = bool(actual) and all(item['valid']/item['rows'] >= .95 for item in by_method.values()) and all(row['usage_complete'] for row in actual)
    result = dict(command=args.command, suite=args.suite, phase=args.phase, logical_rows=len(actual),
        physical_reader_payloads=len(jobs), writer_payloads=len(need_summary), valid_fraction=valid_fraction,
        ready=ready, by_method=by_method, quality_metrics_computed=False, config_sha256=digest(ctx), updated_unix=time.time())
    if args.command == 'preflight':
        ready = ready and all(row['valid'] for row in actual) and all(mem['valid'] for mem in summaries.values())
        result['ready'] = ready
        write(Path(args.output)/f'PREFLIGHT_{args.suite}.json', result)
    write(pdir/f'{args.command}_{args.suite}_DONE.json', result)
    if not ready:
        write(pdir/f'{args.command}_{args.suite}_INVALID.json', result)
        raise ValueError('Inference validity gate failed; preserved rows are not formal evidence')
    print(json.dumps(result), flush=True)


def run(args):
    from evidence_coverage_recovery_runtime import RecoveryClient, configure_ca
    prepared, output = Path(args.prepared), Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output/'HALTED.json').exists():
        raise ValueError('Existing circuit-breaker halt; inspect before any recovery')
    verify_frozen(prepared)
    cases = read(prepared/('development.json' if args.phase == 'development' else 'confirmation_reserve.json'))
    if len({case['user_id'] for case in cases}) != len(cases):
        raise ValueError('One request per native user required')
    requires_confirmation_freeze=args.phase=='confirmation' and args.command!='dry-run'
    if requires_confirmation_freeze:
        if not args.confirmation_freeze:
            raise ValueError('Development variance/precision and reserve freeze required')
        frozen = read(args.confirmation_freeze)
        if frozen['request_ids'] != [case['request_id'] for case in cases]:
            raise ValueError('Reserve population differs from pre-outcome freeze')
        if frozen['overlay_sha256'] != sha(args.overlay):
            raise ValueError('Inference overlay changed after power freeze')
    assets, assets_hash = load_assets(args.assets, cases)
    if args.suite != 'core' and not assets:
        raise ValueError('Competitive/natural suite requires frozen matched-field baseline assets')
    ctx = config(args)
    if requires_confirmation_freeze and frozen['api_config_sha256'] != digest(ctx):
        raise ValueError('Code/config changed after development and reserve freeze')
    if requires_confirmation_freeze and args.assets and frozen['baseline_done_sha256'] != sha(Path(args.assets).parent/'DONE.json'):
        raise ValueError('Baseline preparation changed after development and reserve freeze')
    freeze(output/'config.json', ctx)
    pdir = output/args.phase
    pdir.mkdir(parents=True, exist_ok=True)
    freeze(pdir/f'inputs_{args.suite}.json', dict(prepared_sha256=sha(prepared/('development.json' if args.phase == 'development' else 'confirmation_reserve.json')),
        assets_sha256=assets_hash, config_sha256=digest(ctx), cases=len(cases)))
    if args.command == 'preflight':
        if args.phase != 'development':
            raise ValueError('Preflight must use development users')
        ordered = sorted((case for case in cases if case['natural_oov_eligible']), key=lambda case: digest(['v8-preflight', case['user_id']]))
        first = ordered[0]
        second = next(case for case in ordered if case['domain'] != first['domain'])
        cases = [first, second]
    specs = [(case, method) for case in cases for method in methods_for(case, args.suite)]
    if not specs:
        raise ValueError('No scheduled conditions')
    freeze(pdir/f'{args.command}_{args.suite}_schedule.json', [dict(request_id=case['request_id'], method=method) for case, method in specs])
    if args.command == 'dry-run':
        for case, method in specs:
            if method != 'TA_coverage_summary':
                make_case(case, assets, method)
        write(pdir/f'dry_run_{args.suite}.json', dict(users=len(cases), reader_conditions=len(specs),
            summary_writers=sum(method=='TA_coverage_summary' for case, method in specs), new_api_calls=0))
        print('DRY RUN', len(cases), 'users', len(specs), 'reader conditions; no API calls', flush=True)
        return
    if args.command != 'preflight':
        markers = [output/f'PREFLIGHT_{args.suite}.json', output/'PREFLIGHT_all.json']
        if not any(path.exists() and read(path).get('ready') and read(path).get('config_sha256') == digest(ctx) for path in markers):
            raise ValueError('Matching successful technical preflight required')
    configure_ca()
    freeze(output/'provider_identity.json',ctx['provider_identity'])
    secret = os.environ.get('TRITONAI_API_KEY')
    if not secret:
        keyfile = Path('/tmp/agent4rec_triton_api_key')
        secret = keyfile.read_text().strip() if keyfile.exists() else None
    if not secret:
        raise ValueError('Authorized private credential unavailable')
    client = RecoveryClient(args, output, secret)
    try:
        execute(args, client, ctx, cases, assets, specs, pdir)
    finally:
        v7.export_physical(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['dry-run','preflight','run'])
    parser.add_argument('--phase', choices=['development','confirmation'], default='development')
    parser.add_argument('--suite', choices=['core','competitive','natural','all'], default='all')
    parser.add_argument('--prepared', default=str(ROOT/'runs/evidence_complement_v8/prepared'))
    parser.add_argument('--output', default=str(ROOT/'runs/evidence_complement_v8/api_v1'))
    parser.add_argument('--overlay', default=str(ROOT/'configs/evidence_complement_v8_inference_v1.json'))
    parser.add_argument('--assets')
    parser.add_argument('--confirmation-freeze')
    parser.add_argument('--tokenizer', default=str(ROOT/'data/models/Qwen2.5-7B-Instruct'))
    parser.add_argument('--provider-reference',default=str(ROOT/'runs/evidence_coverage_v7/recovery_v1/api/provider_identity.json'))
    args = parser.parse_args()
    overlay = read(args.overlay)
    args.model = overlay['model']
    args.base_url = overlay['endpoint']
    args.timeout = 180
    args.concurrency = 6
    args.requests_per_minute = 90
    args.http_retries = 3
    args.retry_transport_failures = True
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.run.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args)


if __name__ == '__main__':
    main()
