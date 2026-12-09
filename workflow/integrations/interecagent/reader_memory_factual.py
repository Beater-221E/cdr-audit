"""LE deterministic factual excerpt control; no LLM writer, no label access.

This changes selection AND presentation, and is not a single-factor intervention.
"""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import json
import time
import traceback
import urllib.request
import uuid
import reader_memory_run as r

ARM, MODE = "LE", "LE_deterministic_recent6_rating_histogram"


def build_memory(facts):
    if not facts or len({f['fact_id'] for f in facts}) != len(facts):
        raise ValueError('nonempty history and unique fact IDs required')
    selected = sorted(facts, key=lambda f: (float(f['timestamp']), f['fact_id']))[-6:]
    content = {'history_interaction_count': len(facts),
        'rating_counts_over_all_history': dict(sorted(Counter(str(float(f['rating'])) for f in facts).items())),
        'most_recent_history_interactions_chronological': [
            {'title': f['title'], 'rating': float(f['rating']), 'source': f['source'],
             'date_utc': datetime.fromtimestamp(float(f['timestamp']), timezone.utc).date().isoformat()} for f in selected]}
    return {'schema': 'deterministic_factual_memory_v1', 'actual_mode': MODE,
        'history_facts_sha256': r.digest(facts), 'memory_text': r.canonical(content),
        'memory_sha256': r.digest(content), 'rendered_content': content,
        'source_fact_ids': [f['fact_id'] for f in facts],
        'excerpt_source_fact_ids': [f['fact_id'] for f in selected],
        'construction_llm_calls': 0,
        'construction_usage': {'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0},
        'update_llm_cost': 'not_measured_static_history_snapshot',
        'selection_rule': 'last 6 by (timestamp, fact_id), chronological; full-history rating counts',
        'rendering_rule': 'exact title/rating/source; UTC date by code; no item IDs in reader memory; IDs retained as provenance',
        'interpretation_limit': 'selection and presentation control, not single-factor faithfulness intervention'}


def make_manifest(args, rows):
    config = r.make_manifest(args, rows)
    config.update({'schema': 'controlled_reader_factual_memory_v1', 'arms': [ARM], 'summary_max_tokens': 0,
        'invalid_summary_policy': 'not_applicable_no_generated_summary',
        'memory_scope': 'full target history available; full rating counts and deterministic latest 6 facts',
        'memory_control': MODE, 'memory_selection_uses_candidates_or_labels': False,
        'memory_selection_rule': 'last 6 by (timestamp,fact_id); no outcome tuning',
        'baseline_run': 'runs/interecagent_reproduction/reader_memory_dev32_v2',
        'llm_cost_phases': {'planner': 0, 'LE_construction': 0, 'updates': 'not measured', 'query': 'actual reader usage including tool output'}})
    config['source_hashes'][str(Path(__file__).resolve().relative_to(r.ROOT))] = r.file_hash(Path(__file__))
    return config


def run(args):
    rows, states = r.read(args.fixture_dir/'requests.json'), r.read(args.fixture_dir/'tool_states.json')
    if not 0 <= args.shard_index < args.num_shards or len({x['request_id'] for x in rows}) != len(rows):
        raise ValueError('invalid shard or duplicate request')
    for row in rows:
        r.validate_row(row, states[row['request_id']])
    config, output = make_manifest(args, rows), args.output_dir
    path = output/'manifest.json'
    if path.exists():
        manifest = r.read(path)
        if not args.resume or manifest['configuration'] != config:
            raise ValueError('explicit resume with unchanged sources and protocol required')
    else:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            raise ValueError('nonempty output without manifest')
        manifest = {'run_id': 'reader-factual-'+uuid.uuid4().hex[:16], 'created_utc': r.now(), 'configuration': config}
        r.save_new(path, manifest)
    selected = set(r.read(args.request_ids_file)) if args.request_ids_file else None
    if selected is not None and not selected.issubset({x['request_id'] for x in rows}):
        raise ValueError('unknown selected request')
    active = r.assigned_rows(rows, args.shard_index, args.num_shards, selected)
    r.append(output/'invocations.jsonl', {'time': r.now(), 'preflight_only': args.preflight_only,
        'selected_request_ids': [x['request_id'] for x in active], 'filter_applied_after_full_cohort_sharding': True})
    classes = r.load_classes()
    client = r.Client(args.base_url, args.engine, output, manifest['run_id'], args.timeout)
    if not args.preflight_only and active:
        with urllib.request.urlopen(args.base_url.rstrip('/')+'/models', timeout=30) as response:
            models = json.loads(response.read())
        if args.engine not in {m['id'] for m in models['data']}:
            raise r.ExperimentStop('frozen model unavailable')
    completed = 0
    for row in active:
        rid, state = row['request_id'], states[row['request_id']]
        key = r.digest(rid)[:24]
        before = time.monotonic()
        memory = build_memory(row['history_facts'])
        elapsed = time.monotonic()-before
        if memory['history_facts_sha256'] != row['history_facts_sha256']:
            raise r.ExperimentStop('memory history mismatch')
        mpath = output/'memories'/(key+'.json')
        if mpath.exists():
            cached = r.read(mpath)
            if any(cached.get(k) != v for k,v in memory.items()):
                raise r.ExperimentStop('deterministic memory changed')
        else:
            r.save_new(mpath, {**memory, 'request_id': rid, 'construction_cpu_seconds': elapsed})
        for order in r.ORDERS:
            tpath = output/'tool_payloads'/(key+'.'+order+'.json')
            if tpath.exists():
                tool = r.read(tpath)
            else:
                tool = r.build_tool_payload(row, state, order, classes)
                r.save_new(tpath, tool)
            if tool['history_sha256'] != row['history_sha256'] or tool['exposed_count'] != 50:
                raise r.ExperimentStop('cached tool mismatch')
            cf = [row['candidate_aliases'][item] for item in state['full']['ranking']]
            result_path = output/'results'/(key+'.'+order+'.'+ARM+'.json')
            if result_path.exists():
                completed += 1
                continue
            messages = r.reader_messages(row['request'], memory['memory_text'], tool['output'])
            if args.preflight_only:
                ppath = output/'preflight_prompts'/(key+'.'+order+'.'+ARM+'.json')
                if not ppath.exists():
                    r.save_new(ppath, r.api_payload(args.engine, messages, r.READER_CAP))
                continue
            call = client.call([rid,order,ARM], messages, r.READER_CAP, 'query', rid)
            parsed = r.strict_ranking(call['content'], set(row['candidate_aliases'].values()))
            if call['finish_reason'] == 'length':
                parsed['errors'].append('truncated_reader_output')
                parsed['valid'] = False
            value = {'schema': 'controlled_reader_result_v1', 'request_id': rid, 'user_id': row['user_id'], 'domain': row['domain'],
                'arm': ARM, 'order': order, 'run_id': manifest['run_id'], 'memory_actual_mode': MODE,
                'summary_cache_key': None, 'summary_call_id': None, 'memory_sha256': memory['memory_sha256'],
                'source_fact_ids': memory['source_fact_ids'], 'excerpt_source_fact_ids': memory['excerpt_source_fact_ids'],
                'history_sha256': row['history_sha256'], 'history_facts_sha256': row['history_facts_sha256'],
                'candidate_pool_sha256': row['candidate_pool_sha256'], 'tool_payload_sha256': tool['payload_sha256'],
                'prompt_sha256': r.digest(messages), 'actual_tool_trace': tool['trace'],
                'exposed_candidate_aliases': [x['id'] for x in tool['records']], 'cf_ranking_aliases': cf,
                'raw_response': call['content'], 'finish_reason': call['finish_reason'], 'parse': parsed,
                'strict_ranking_aliases': parsed['ranking'] if parsed['valid'] else [],
                'deployed_ranking_aliases': parsed['ranking'] if parsed['valid'] else cf[:10],
                'fallback_reason': None if parsed['valid'] else 'invalid_reader_output:'+','.join(parsed['errors']),
                'client_call_id': call['client_call_id'], 'usage': call['usage'], 'elapsed_seconds': call['elapsed_seconds'],
                'planner_llm_calls': 0, 'format_retry_count': 0, 'history_length': len(row['history']), 'completed_utc': r.now()}
            r.save_new(result_path, value)
            r.append(output/'results.jsonl', value)
            completed += 1
            print(r.canonical({'event':'reader_row_completed','request_id':rid,'arm':ARM,'order':order,'valid':parsed['valid'],'call_id':call['client_call_id']}),flush=True)
    status = {'status':'preflight_complete_no_llm' if args.preflight_only else 'selected_requests_complete',
        'selected_users':len(active),'completed_reader_rows':completed,'expected_reader_rows':len(active)*2,
        'finished_utc':r.now(),'run_id':manifest['run_id']}
    r.append(output/'statuses.jsonl',status)
    print(r.canonical(status),flush=True)


if __name__ == '__main__':
    args = r.parser().parse_args()
    try:
        run(args)
    except Exception as exc:
        if args.output_dir.exists():
            r.append(args.output_dir/'statuses.jsonl',{'status':'shard_stopped','error_type':type(exc).__name__,'error':str(exc),'finished_utc':r.now(),'traceback':traceback.format_exc()})
        print(r.canonical({'status':'shard_stopped','error_type':type(exc).__name__,'error':str(exc)}),flush=True)
        raise SystemExit(2)
