#!/usr/bin/env python3
"""Prepare the frozen hard-5 and donor-facts controls without model inference.

Only the new root's prepared/ directory is written.  Original data, protocols,
CF checkpoints, responses, and embeddings are read-only.  The coordinator owns
the new protocol/FREEZE and all generation calls.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import heapq
import json
import math
from numbers import Integral
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from personal_rec.cf import RankingTool
from audit_cross_domain_transfer_users_v1 import DOMAINS, eligible_request, sha
from prepare_cross_domain_memory_use import item_text
import run_cross_domain_memory_use as base

SEED = 'memory-revision-v1-20261114'
CONDITIONS = ('LF_hard5', 'LM_hard5', 'LDF')
EXPECTED_USERS = 840
ATOL, RTOL = 1e-7, 1e-6


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def key(row):
    return base.digest({k: row[k] for k in ('user_id', 'request_id')})


def save(path, value):
    # Never replace completed preparation with a different value.
    base.frozen_json(Path(path), value)


def tracked(path, inputs, expected=None):
    path = Path(path).resolve()
    actual = sha(path)
    require(expected is None or actual == expected, f'Input hash mismatch: {path}')
    inputs[str(path)] = actual
    return path


def metrics(row, ranking):
    target = next(c['alias'] for c in row['candidates']
                  if c['item_id'] == row['target_item_id'])
    rank = ranking.index(target) + 1 if target in ranking else None
    return {'ndcg10': 0.0 if rank is None else 1.0 / math.log2(rank + 1),
            'hr10': float(rank is not None)}


def distribution(values):
    values = np.asarray(values, dtype=float)
    return {'n': len(values), 'min': float(values.min()),
            'mean': float(values.mean()), 'median': float(np.median(values)),
            'p95': float(np.quantile(values, .95)), 'max': float(values.max())}


def prompt_row(row):
    """Use the original reader's exact candidate whitelist and rank ordering."""
    candidates = [{k: c[k] for k in ('alias', 'cf_score', 'cf_rank', 'text')}
                  for c in row['candidates']]
    candidates.sort(key=lambda c: c['cf_rank'])
    require(len(candidates) == 50 and len({c['alias'] for c in candidates}) == 50,
            'Candidate aliases must be fifty distinct values')
    require([c['cf_rank'] for c in candidates] == list(range(1, 51)),
            'Candidate ranks are not exactly 1..50')
    require(row['cf_ranking'] == [c['alias'] for c in candidates[:10]],
            'CF fallback differs from displayed candidate ranks')
    return {'target_domain': row['target_domain'], 'candidates': candidates}


def hard5_candidates(row, model, state, all_observed, metadata, seed):
    """Replace five hash-selected negatives; preserve all surviving aliases/scores."""
    old = {c['item_id']: c for c in row['candidates']}
    target, user = row['target_item_id'], row['user_id']
    negatives = set(old) - {target}
    require(len(old) == 50 and len(negatives) == 49, 'Malformed original pool')
    # Preserve the original per-item np.dot computation, rather than introducing
    # a different batched accumulation into high-score candidate selection.
    scores = {item: float(np.dot(state, model.embeddings[model.index[item]]))
              for item in model.item_ids}
    original_order = sorted(old, key=lambda item: (-scores[item], item))
    expected_order = [c['item_id'] for c in sorted(row['candidates'], key=lambda c: c['cf_rank'])]
    require(original_order == expected_order, 'Reconstructed original CF ranks changed')
    errors = [abs(scores[item] - old[item]['cf_score']) for item in old]
    require(all(np.isclose(scores[item], old[item]['cf_score'], atol=ATOL, rtol=RTOL)
                for item in old), 'Reconstructed original CF scores changed')
    require(not negatives.intersection(all_observed),
            'Original negative pool violates all-observed exclusion')
    removed = sorted(negatives, key=lambda item: (
        base.digest([seed, 'hard5_remove', user, item]), item))[:5]
    eligible = set(model.item_ids) - all_observed - set(old)
    require(len(eligible) >= 5, 'Fewer than five eligible pool-external items; no user replacement')
    added = heapq.nsmallest(5, eligible, key=lambda item: (-scores[item], item))
    free_aliases = sorted(old[item]['alias'] for item in removed)
    alias_items = sorted(added, key=lambda item: (
        base.digest([seed, 'hard5_alias', user, item]), item))
    aliases = dict(zip(alias_items, free_aliases))
    pool = [copy.deepcopy(c) for c in row['candidates'] if c['item_id'] not in removed]
    pool.extend({'item_id': item, 'alias': aliases[item], 'cf_score': scores[item],
                 'text': item_text(metadata.get(item, {}))} for item in added)
    pool.sort(key=lambda c: (-c['cf_score'], c['item_id']))
    for index, candidate in enumerate(pool, 1):
        candidate['cf_rank'] = index
    require(len(set(old) & {c['item_id'] for c in pool}) == 45, 'Incorrect pool overlap')
    require({c['alias'] for c in pool} == {c['alias'] for c in row['candidates']},
            'Alias inventory changed')
    for c in pool:
        if c['item_id'] in old:
            require(all(c[k] == old[c['item_id']][k] for k in ('alias', 'cf_score', 'text')),
                    'Surviving item alias, score or description changed')
    result = copy.deepcopy(row)
    result['candidates'] = pool
    result['cf_ranking'] = [c['alias'] for c in pool[:10]]
    details = {'removed_item_ids': removed, 'added_item_ids': added,
               'vacated_aliases': free_aliases, 'new_alias_mapping': aliases,
               'candidate_overlap': 45, 'original_score_max_abs_error': max(errors),
               'removed_scores': [old[item]['cf_score'] for item in removed],
               'added_scores': [scores[item] for item in added],
               'eligible_pool_external_items': len(eligible),
               'future_observed_exclusion_preserved': True}
    return result, details


def load_histories(selection, users, data_root, inputs):
    histories = defaultdict(dict)
    metadata = {}
    expected = selection['input_sha256']
    for domain in DOMAINS:
        paths = {Path(p).name: (Path(p), h) for p, h in expected.items()
                 if Path(p).parent.name == domain}
        require(set(paths) == {'interactions.jsonl', 'item_meta.json'},
                f'Original selection lacks exact data hashes for {domain}')
        raw_path, expected_hash = paths['interactions.jsonl']
        if data_root is not None:
            raw_path = data_root / domain / raw_path.name
        digest = hashlib.sha256()
        raw_count, retained = 0, 0
        with raw_path.open('rb') as stream:
            for line in stream:
                digest.update(line)
                if not line.strip():
                    continue
                raw_count += 1
                e = json.loads(line)
                if e['user_id'] not in users:
                    continue
                retained += 1
                event = {k: e[k] for k in ('user_id', 'item_id', 'timestamp', 'rating')}
                event['domain'] = domain
                k = (e['item_id'], e['timestamp'])
                bucket = histories[e['user_id'], domain]
                if k not in bucket or float(e['rating']) > float(bucket[k]['rating']):
                    bucket[k] = event
        require(digest.hexdigest() == expected_hash, f'Raw input hash differs: {raw_path}')
        inputs[str(raw_path.resolve())] = digest.hexdigest()
        meta_path, meta_hash = paths['item_meta.json']
        if data_root is not None:
            meta_path = data_root / domain / meta_path.name
        metadata[domain] = read(tracked(meta_path, inputs, meta_hash))
        print(f'LOADED {domain}: {raw_count} rows, {retained} selected-user rows', flush=True)
    return {k: sorted(v.values(), key=lambda e: (e['timestamp'], e['item_id']))
            for k, v in histories.items()}, metadata


def source_material(q, metadata):
    facts = []
    for index, event in enumerate(q['source_history'][-6:]):
        facts.append({'fact_id': 'F' + str(index + 1), 'timestamp': event['timestamp'],
                      'date': datetime.fromtimestamp(event['timestamp'], timezone.utc).strftime('%Y-%m-%d'),
                      'rating': float(event['rating']), 'item_id': event['item_id'],
                      'text': item_text(metadata[q['source_domain']].get(event['item_id'], {}))})
    text = 'Source domain: ' + q['source_domain'] + '\n' + '\n'.join(
        f"{e['fact_id']}: date={e['date']}; rating={e['rating']:g}/5; {e['text']}" for e in facts)
    return facts, text


def source_brands(row):
    return {e['text'].rsplit('; Brand: ', 1)[-1] for e in row['source_evidence']
            if '; Brand: ' in e['text'] and e['text'].rsplit('; Brand: ', 1)[-1]}


def count_prompt_tokens(tok, payload):
    # Transformers 5 may otherwise return BatchEncoding, whose length is its
    # number of mapping keys rather than the number of tokens.  Match the frozen
    # reader server's explicit return_dict=False call and reject other shapes.
    value = tok.apply_chat_template(payload['messages'], tokenize=True,
                                    add_generation_prompt=True, return_dict=False)
    require(isinstance(value, list) and value and
            all(isinstance(token, Integral) and not isinstance(token, bool) and token >= 0
                for token in value),
            'Chat template must return a nonempty flat list of integer token IDs')
    return len(value)


def tokenizer_tools(directory, inputs):
    from transformers import AutoTokenizer
    directory = Path(directory).resolve()
    for name in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                 'vocab.json', 'merges.txt', 'config.json', 'DOWNLOAD_DONE.json'):
        p = directory / name
        if p.exists():
            tracked(p, inputs)
    tok = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)

    def count(payload):
        return count_prompt_tokens(tok, payload)

    return tok, count


def verify_existing(prepared, inputs):
    done = read(prepared / 'DONE.json')
    for name, digest in done['output_sha256'].items():
        require(sha(prepared / name) == digest, f'Completed preparation changed: {name}')
    manifest = read(prepared / 'input_manifest.json')
    for path, expected in manifest['input_sha256'].items():
        require(sha(path) == expected, f'Frozen preparation input changed: {path}')
    require(done['passed'], 'Previous preparation did not pass')
    print('PREPARATION_ALREADY_COMPLETE', json.dumps(done['request_counts']), flush=True)


def prepare(args):
    out, old = args.root / 'prepared', args.original_root
    out.mkdir(parents=True, exist_ok=True)
    require(args.root.resolve() != old.resolve(), 'Never prepare inside the original root')
    if (out / 'DONE.json').exists():
        verify_existing(out, {})
        return
    inputs = {}
    tracked(Path(__file__), inputs)
    for rel in ('scripts/run_cross_domain_memory_use.py', 'scripts/prepare_cross_domain_memory_use.py',
                'scripts/audit_cross_domain_transfer_users_v1.py', 'personal_rec/cf.py'):
        tracked(ROOT / rel, inputs)
    original_protocol = read(tracked(old / 'protocol.json', inputs))
    selection = read(tracked(old / 'prepared/selection.json', inputs))
    raw_path = tracked(old / 'prepared/confirmation.json', inputs)
    raw = read(raw_path)
    require(len(raw) == EXPECTED_USERS and len({r['user_id'] for r in raw}) == EXPECTED_USERS,
            'Expected exactly the original 840 distinct users')
    normalized = {r['episode_key']: r for r in base.prepare_rows(raw_path)}
    raw_by_key = {key(r): r for r in raw}
    donors = read(tracked(old / 'reader/confirmation/donors.json', inputs))
    require(set(donors) == set(raw_by_key), 'Original donor population differs')
    components = Counter(d['donor_component_id'] for d in donors.values())
    require(len(components) == 420 and set(components.values()) == {2},
            'Original paired donor components differ')
    writer_dir = old / 'reader/confirmation/writers'
    reader_dir = old / 'reader/confirmation/readers'
    writers = {k: read(tracked(writer_dir / (k + '.json'), inputs)) for k in raw_by_key}
    for k, row in raw_by_key.items():
        require(writers[k]['source_hash'] == base.digest(row['source_text']), 'Writer source differs')
        require(writers[k]['summary_hash'] == base.digest(writers[k]['summary']), 'Summary hash differs')
        require(writers[k]['summary_hash'] == donors[k]['own_summary_hash'], 'Donor own-summary hash differs')
        dk = donors[k]['donor_episode_key']
        require(dk in raw_by_key and donors[dk]['donor_episode_key'] == k, 'Donor mapping is not reciprocal')
        require(row['source_domain'] == raw_by_key[dk]['source_domain'], 'Donor source domain differs')
        require(writers[dk]['summary_hash'] == donors[k]['donor_summary_hash'], 'Donor summary hash differs')
    models = {}
    for domain in DOMAINS:
        manifest = read(tracked(old / 'backend' / domain / 'manifest.json', inputs))
        p = tracked(old / 'backend' / domain / 'cf.npz', inputs, manifest['checkpoint_sha256'])
        models[domain] = RankingTool.load(p)
    warm = {domain: set(model.item_ids) for domain, model in models.items()}
    histories, metadata = load_histories(selection, {r['user_id'] for r in raw}, args.data_root, inputs)
    tok, count_prompt = tokenizer_tools(args.tokenizer, inputs)
    hard_rows, donor_rows, requests, diagnostics, context = [], [], [], [], []
    for index, row in enumerate(raw):
        k, user, domain = key(row), row['user_id'], row['target_domain']
        q = eligible_request(user, domain, histories, warm)
        require(q is not None, 'Original user no longer eligible')
        require(q['target_id'] == row['target_item_id'] and q['target_timestamp'] == row['target_timestamp'],
                'Reconstructed target event differs')
        require(q['source_domain'] == row['source_domain'], 'Source direction differs')
        require(base.digest(q['history']) == row['metadata']['target_history_sha256'],
                'Reconstructed target history differs')
        facts, source = source_material(q, metadata)
        require(facts == row['source_evidence'] and source == row['source_text'],
                'Reconstructed source facts differ')
        require(base.digest(source) == row['metadata']['source_text_sha256'], 'Source hash differs')
        require(all(e['timestamp'] < row['target_timestamp'] for e in q['history'] + q['source_history']),
                'Own source/target history is not strict-before')
        model = models[domain]
        state = model.user_state(q['history'])
        observed = {e['item_id'] for e in histories[user, domain]}
        hard, details = hard5_candidates(row, model, state, observed, metadata[domain], args.seed)
        donor_key = donors[k]['donor_episode_key']
        donor_raw = raw_by_key[donor_key]
        df = copy.deepcopy(row)
        df['source_text'] = donor_raw['source_text']
        df['source_evidence'] = copy.deepcopy(donor_raw['source_evidence'])
        df['metadata']['source_text_sha256'] = base.digest(df['source_text'])
        df['metadata']['selected_source_count'] = len(df['source_evidence'])
        df['metadata']['source_history_count'] = donor_raw['metadata']['source_history_count']
        common = {'episode_key': k, 'original_request_id': row['request_id'],
                  'donor_episode_key': donor_key, 'donor_component_id': donors[k]['donor_component_id'],
                  'own_summary_fallback': writers[k]['summary_fallback'],
                  'donor_summary_fallback': writers[donor_key]['summary_fallback'],
                  'original_row_hash': base.digest(row)}
        hard['revision'] = {**common, 'intervention': 'hard5', **details}
        df['revision'] = {**common, 'intervention': 'donor_facts',
                          'donor_user_id': donor_raw['user_id'],
                          'original_own_source_hash': base.digest(row['source_text'])}
        hard_rows.append(hard)
        donor_rows.append(df)
        original_payloads = {}
        for condition, evidence in (('L0', None), ('LF', row['source_text']),
                                    ('LM', writers[k]['summary']), ('LD', writers[donor_key]['summary'])):
            record = read(tracked(reader_dir / (k + '__' + condition + '.json'), inputs))
            rebuilt = base.reader_payload(normalized[k], evidence)
            require(record['request_payload'] == rebuilt and record['prompt_hash'] == base.digest(rebuilt),
                    f'Original actual reader payload differs: {k}/{condition}')
            require(record['row_hash'] == normalized[k]['row_hash'], 'Original reader row hash differs')
            original_payloads[condition] = rebuilt
            if condition in ('LF', 'LM'):
                local_count = count_prompt(rebuilt)
                recorded_count = record['usage']['prompt_tokens']
                require(local_count == recorded_count,
                        'Local tokenizer/template disagrees with recorded prompt token count: ' +
                        json.dumps({'episode_key': k, 'condition': condition,
                                    'local': local_count, 'recorded': recorded_count}))
        new_counts = {}
        for condition, eval_row, evidence in (
                ('LF_hard5', hard, row['source_text']),
                ('LM_hard5', hard, writers[k]['summary']),
                ('LDF', df, donor_raw['source_text'])):
            payload = base.reader_payload(prompt_row(eval_row), evidence)
            if condition == 'LDF':
                original_content = json.loads(original_payloads['LF']['messages'][1]['content'])
                expected_content = {**original_content, 'source_evidence': evidence}
                require(json.loads(payload['messages'][1]['content']) == expected_content,
                        'LDF changed fields other than source evidence')
            prompt_tokens = count_prompt(payload)
            request_id = 'mr1-' + base.digest([args.seed, k, condition])[:24]
            target_alias = next(c['alias'] for c in eval_row['candidates']
                                if c['item_id'] == row['target_item_id'])
            requests.append({**common, 'request_id': request_id, 'condition': condition,
                'user_id': user, 'source_domain': row['source_domain'], 'target_domain': domain,
                'target_item_id': row['target_item_id'], 'target_timestamp': row['target_timestamp'],
                'target_alias': target_alias, 'payload': payload, 'prompt_hash': base.digest(payload),
                'fallback_ranking': eval_row['cf_ranking'],
                'candidate_aliases': [c['alias'] for c in eval_row['candidates']],
                'evaluation_row_hash': base.digest(eval_row), 'source_hash': base.digest(evidence),
                'prompt_tokens': prompt_tokens,
                'prepared_source': 'hard5.json' if condition != 'LDF' else 'donor_facts.json'})
            new_counts[condition] = prompt_tokens
        own_brands, donor_brands = source_brands(row), source_brands(donor_raw)
        diagnostics.append({'episode_key': k, 'target_domain': domain, **details,
            'original_target_cf_rank': next(c['cf_rank'] for c in row['candidates'] if c['item_id'] == row['target_item_id']),
            'hard5_target_cf_rank': next(c['cf_rank'] for c in hard['candidates'] if c['item_id'] == row['target_item_id']),
            'original_cf': metrics(row, row['cf_ranking']), 'hard5_cf': metrics(hard, hard['cf_ranking']),
            'original_prompt_tokens': {c: count_prompt(original_payloads[c]) for c in ('LF', 'LM')},
            'new_prompt_tokens': new_counts, 'own_source_count': len(row['source_evidence']),
            'donor_source_count': len(donor_raw['source_evidence']),
            'own_source_tokens': len(tok.encode(row['source_text'], add_special_tokens=False)),
            'donor_source_tokens': len(tok.encode(donor_raw['source_text'], add_special_tokens=False)),
            'source_item_overlap': len({f['item_id'] for f in row['source_evidence']} &
                                       {f['item_id'] for f in donor_raw['source_evidence']}),
            'source_brand_overlap': len(own_brands & donor_brands),
            'donor_facts_not_before_recipient_target': sum(f['timestamp'] >= row['target_timestamp']
                                                         for f in donor_raw['source_evidence'])})
        context.append({'episode_key': k, 'user_id': user, 'target_domain': domain,
                        'target_item_id': row['target_item_id'], 'target_timestamp': row['target_timestamp'],
                        'state_float32': state.tolist(), 'target_history_sha256': base.digest(q['history']),
                        'past_observed_items': sorted({e['item_id'] for e in q['history']}),
                        'all_observed_items': sorted(observed)})
        if (index + 1) % 50 == 0:
            print('PREPARED_USERS', index + 1, EXPECTED_USERS, flush=True)
    requests.sort(key=lambda r: (base.digest([args.seed, 'request_order', r['request_id']]), r['request_id']))
    counts = dict(Counter(r['condition'] for r in requests))
    require(counts == {c: EXPECTED_USERS for c in CONDITIONS}, 'Request schedule is incomplete')
    require(len({r['request_id'] for r in requests}) == 2520, 'Duplicate new request IDs')
    summary = {'passed': True, 'status': 'passed', 'model_calls': 0, 'users': EXPECTED_USERS, 'request_counts': counts,
        'target_domain_counts': dict(Counter(r['target_domain'] for r in raw)),
        'donor_components': 420, 'seed': args.seed, 'original_cf_rank_matches': 840,
        'original_cf_score_max_abs_error': max(d['original_score_max_abs_error'] for d in diagnostics),
        'cf_score_tolerance': {'atol': ATOL, 'rtol': RTOL},
        'source_facts_and_target_histories_reconstructed': True,
        'all_original_actual_reader_payloads_matched': True,
        'all_original_prompt_token_counts_matched': True,
        'all_observed_including_future_exclusion_preserved': True,
        'hard5_surviving_aliases_and_scores_unchanged': True,
        'new_source_text_for_LDF_only': True,
        'cf_means': {setting: {m: float(np.mean([d[setting][m] for d in diagnostics]))
                               for m in ('ndcg10', 'hr10')} for setting in ('original_cf', 'hard5_cf')},
        'original_positive_cf_rank': distribution([d['original_target_cf_rank'] for d in diagnostics]),
        'hard5_positive_cf_rank': distribution([d['hard5_target_cf_rank'] for d in diagnostics]),
        'new_prompt_tokens': {c: distribution([r['prompt_tokens'] for r in requests if r['condition'] == c])
                              for c in CONDITIONS},
        'max_prompt_plus_output_tokens': max(r['prompt_tokens'] + r['payload']['max_tokens'] for r in requests),
        'donor_users_with_nonpast_facts': sum(d['donor_facts_not_before_recipient_target'] > 0 for d in diagnostics),
        'donor_facts_nonpast_total': sum(d['donor_facts_not_before_recipient_target'] for d in diagnostics),
        'preflight_cf_metrics_are_descriptive_not_execution_gates': True,
        'temporal_candidate_audit': 'separate zero-model temporal-audit command',
        'metadata_snapshot_limit': 'Full-period metadata preserved; no claim of historical snapshots'}
    outputs = {'hard5.json': hard_rows, 'donor_facts.json': donor_rows,
               'requests.json': requests, 'preflight.json': summary,
               'preflight_users.json': diagnostics, 'cf_context.json': context,
               'input_manifest.json': {'schema': 'memory-revision-inputs-v1', 'model_calls': 0,
                   'original_root': str(old.resolve()), 'seed': args.seed,
                   'tokenizer_directory': str(args.tokenizer.resolve()),
                   'original_negative_seed': original_protocol['seed'], 'input_sha256': inputs}}
    for name, value in outputs.items():
        save(out / name, value)
    save(out / 'DONE.json', {'schema': 'memory-revision-preparation-v1', 'passed': True, 'status': 'passed',
        'model_calls': 0, 'users': EXPECTED_USERS, 'request_counts': counts,
        'output_sha256': {name: sha(out / name) for name in outputs}})
    print('PREPARATION_COMPLETE', json.dumps(summary, sort_keys=True), flush=True)


def temporal_audit(args):
    """Separate CPU-only sampling sensitivity, using previously validated states."""
    out, old = args.root / 'prepared', args.original_root
    done = read(out / 'DONE.json')
    for name in ('cf_context.json', 'input_manifest.json'):
        require(sha(out / name) == done['output_sha256'][name], 'Preparation file changed: ' + name)
    manifest, contexts = read(out / 'input_manifest.json'), read(out / 'cf_context.json')
    original_path = (old / 'prepared/confirmation.json').resolve()
    require(sha(original_path) == manifest['input_sha256'][str(original_path)],
            'Original prepared confirmation changed')
    original = {key(r): r for r in read(original_path)}
    models = {}
    for domain in DOMAINS:
        path = (old / 'backend' / domain / 'cf.npz').resolve()
        require(sha(path) == manifest['input_sha256'][str(path)], 'Original CF checkpoint changed')
        models[domain] = RankingTool.load(path)
    rows = []
    seed = manifest['original_negative_seed']
    for index, context in enumerate(contexts):
        row, user = original[context['episode_key']], context['user_id']
        model = models[context['target_domain']]
        warm = set(model.item_ids)
        all_eligible = warm - set(context['all_observed_items'])
        past_eligible = warm - set(context['past_observed_items']) - {context['target_item_id']}
        priority = lambda item: (base.digest([seed, 'negative', user, item]), item)
        old_negatives = heapq.nsmallest(49, all_eligible, key=priority)
        past_negatives = heapq.nsmallest(49, past_eligible, key=priority)
        actual = {c['item_id'] for c in row['candidates']} - {row['target_item_id']}
        require(set(old_negatives) == actual, 'Original hash-sampled negatives do not reconstruct')
        require(len(past_negatives) == 49, 'Past-only pool lacks 49 negatives')
        state = np.asarray(context['state_float32'], dtype=np.float32)
        new_pool = past_negatives + [row['target_item_id']]
        scores = {item: float(np.dot(state, model.embeddings[model.index[item]])) for item in new_pool}
        order = sorted(new_pool, key=lambda item: (-scores[item], item))
        rank = order.index(row['target_item_id']) + 1
        original_cf = metrics(row, row['cf_ranking'])
        rows.append({'episode_key': context['episode_key'], 'target_domain': context['target_domain'],
            'all_eligible_count': len(all_eligible), 'past_eligible_count': len(past_eligible),
            'future_excluded_warm_count': len(past_eligible - all_eligible),
            'future_excluded_fraction': len(past_eligible - all_eligible) / len(past_eligible),
            'negative_overlap': len(set(past_negatives) & actual),
            'changed_negative_count': len(set(past_negatives) - actual),
            'past_only_negative_item_ids': past_negatives, 'past_only_positive_cf_rank': rank,
            'original_cf': original_cf,
            'past_only_cf': {'ndcg10': 1 / math.log2(rank + 1) if rank <= 10 else 0.0,
                             'hr10': float(rank <= 10)}})
        if (index + 1) % 100 == 0:
            print('TEMPORAL_AUDIT_USERS', index + 1, flush=True)
    report = {'schema': 'memory-revision-temporal-candidate-audit-v1', 'model_calls': 0,
        'users': len(rows), 'candidate_changed_users': sum(r['changed_negative_count'] > 0 for r in rows),
        'original_hash_candidate_reconstruction_passed': True,
        'future_excluded_warm_counts': distribution([r['future_excluded_warm_count'] for r in rows]),
        'changed_negative_counts': distribution([r['changed_negative_count'] for r in rows]),
        'cf_means': {s: {m: float(np.mean([r[s][m] for r in rows])) for m in ('ndcg10', 'hr10')}
                     for s in ('original_cf', 'past_only_cf')},
        'not_a_model_future_label_access_test': True,
        'no_past_only_reader_calls_authorized_by_this_preparation': True,
        'rows': rows}
    save(out / 'temporal_candidate_audit.json', report)
    print('TEMPORAL_AUDIT_COMPLETE', json.dumps({k: v for k, v in report.items() if k != 'rows'}), flush=True)


def self_test():
    # Verifies the intervention, including non-removal of the target, frozen
    # aliases/scores, future-exclusion, deterministic tied CF ordering, and the
    # correct *new* CF fallback.  No model/tokenizer is loaded.
    items = [f'i{i:03d}' for i in range(70)]
    model = RankingTool(items, np.ones((70, 2), dtype=np.float32), 'fixture')
    row = {'user_id': 'u', 'request_id': 'original', 'target_item_id': 'i025',
           'target_domain': 'fixture', 'candidates': [
               {'item_id': item, 'alias': f'X{i+1:03d}', 'cf_score': 2.0,
                'cf_rank': i + 1, 'text': item_text({})} for i, item in enumerate(items[:50])],
           'cf_ranking': [f'X{i+1:03d}' for i in range(10)]}
    a, detail = hard5_candidates(row, model, np.ones(2, dtype=np.float32), {'i025', 'i050'}, {}, SEED)
    b, second = hard5_candidates(row, model, np.ones(2, dtype=np.float32), {'i025', 'i050'}, {}, SEED)
    require(a == b and detail == second, 'Hard5 is not deterministic')
    require(detail['added_item_ids'] == items[51:56], 'Future-observed or tie-break exclusion failed')
    require('i025' not in detail['removed_item_ids'], 'Target was removed')
    require(a['cf_ranking'] == [c['alias'] for c in a['candidates'][:10]], 'New fallback is wrong')
    payload = base.reader_payload(prompt_row(a), 'same facts')
    require(all('item_id' not in c for c in json.loads(payload['messages'][1]['content'])['candidates']),
            'Held-out IDs leaked into prompt')
    from collections import UserDict

    class TemplateFixture:
        def apply_chat_template(self, messages, **kwargs):
            require(kwargs.get('tokenize') is True and kwargs.get('add_generation_prompt') is True,
                    'Chat-template invocation differs from the frozen reader server')
            ids = [151644, 123, 456, 151645, 151644, 789, 1011]
            if kwargs.get('return_dict') is False:
                return ids
            # Model the two-key Mapping returned by Transformers 5; deliberately
            # not a dict subclass, as with BatchEncoding.
            return UserDict({'input_ids': ids, 'attention_mask': [1] * len(ids)})

    require(count_prompt_tokens(TemplateFixture(), payload) == 7,
            'Counted chat-template mapping keys instead of token IDs')

    class InvalidTemplateFixture:
        def apply_chat_template(self, messages, **kwargs):
            return UserDict({'input_ids': [1, 2, 3], 'attention_mask': [1, 1, 1]})

    try:
        count_prompt_tokens(InvalidTemplateFixture(), payload)
    except ValueError:
        pass
    else:
        raise AssertionError('Unexpected mapping-shaped token output was accepted')
    print('SELF_TEST_PASSED', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', default='prepare', choices=('prepare', 'temporal-audit', 'self-test'))
    parser.add_argument('--root', type=Path, default=ROOT / 'runs/memory_revision_v1')
    parser.add_argument('--original-root', type=Path, default=ROOT / 'runs/cross_domain_memory_use_v1')
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--tokenizer', type=Path, default=ROOT / 'data/models/Qwen2.5-7B-Instruct')
    parser.add_argument('--seed', default=SEED)
    args = parser.parse_args()
    if args.command == 'self-test':
        self_test()
        return
    prepared = args.root / 'prepared'
    prepared.mkdir(parents=True, exist_ok=True)
    with (prepared / '.preparation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == 'prepare':
            prepare(args)
        else:
            temporal_audit(args)


if __name__ == '__main__':
    main()
