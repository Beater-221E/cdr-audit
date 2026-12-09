#!/usr/bin/env python3
"""Frozen independent Amazon23 domain preparation; never calls a language model.

Download URLs, selection and exclusions are frozen before any new-domain score.
The original Amazon23 adapter is reused without edits. Recommendation metrics
and natural CF target coverage are deliberately not computed by this program.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT.parent / 'llm4rec-bias-Integrated'
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(EXTERNAL / 'src')]
from audit_cross_domain_transfer_users_v1 import digest, sha, historical_users, native_users
from prepare_cross_domain_memory_use import item_text
import run_cross_domain_memory_use as base

DOMAINS = ('CDs_and_Vinyl', 'Video_Games')
OLD_DOMAINS = ('Industrial_and_Scientific', 'Office_Products')
SEED = 'memory-horizontal-new-domain-v1-20261113'
CUTOFF = 1609459200
RUN = ROOT / 'runs/memory_horizontal_v1/new_domain'
DATA = ROOT / 'data/memory_horizontal_v1/amazon23'
PLAN = RUN / 'DATA_SELECTION_PLAN.json'
RAW = DATA / 'raw'
PROCESSED = DATA / 'processed'


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def status(stage, **extra):
    base.atomic_json(RUN / 'DATA_STATUS.json', {
        'updated_utc': now(), 'pid': os.getpid(), 'stage': stage,
        'model_calls': 0, 'recommendation_metrics_computed': False,
        'natural_cf_coverage_computed': False, **extra,
    })
    print(json.dumps({'stage': stage, **extra}, ensure_ascii=False), flush=True)


def source_paths():
    return [Path(__file__).resolve(), ROOT / 'personal_rec/cf.py',
            ROOT / 'scripts/prepare_cross_domain_memory_use.py',
            ROOT / 'scripts/audit_cross_domain_transfer_users_v1.py',
            ROOT / 'scripts/run_cross_domain_memory_use.py',
            EXTERNAL / 'src/llm4rec/data/amazon23.py',
            EXTERNAL / 'src/llm4rec/data/base.py']


def freeze():
    if PLAN.exists():
        raise FileExistsError('Selection plan already frozen; use all/prepare to continue')
    patterns = ('runs/**/prepared/*.json', 'runs/**/prepared/*/*.json',
                'runs/**/fixture/*.json', 'runs/**/fixture/*.jsonl',
                'runs/**/feasibility/selection.json')
    extras = set()
    for pattern in patterns:
        extras.update(p for p in ROOT.glob(pattern)
                      if 'memory_horizontal_v1' not in p.parts
                      and p.name not in ('items.json', 'item_meta.json', 'labels.json',
                                         'train_events.json', 'DONE.json', 'manifest.json'))
    used, history_files = historical_users(extras)
    # Some historical heldout-user files are lists of native strings rather
    # than request objects. Include these conservatively too.
    for path in sorted(extras):
        if 'user' not in path.stem or path.suffix != '.json':
            continue
        value = json.loads(path.read_text())
        if isinstance(value, list) and all(isinstance(x, str) for x in value):
            used.update(value)
    old_sets, old_inputs = [], []
    for domain in OLD_DOMAINS:
        path = EXTERNAL / 'data/processed/amazon23' / domain / 'interactions.jsonl'
        users = set()
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    users.add(json.loads(line)['user_id'])
        old_sets.append(users)
        old_inputs.append({'path': str(path), 'sha256': sha(path), 'users': len(users)})
    old_shared = set.intersection(*old_sets)
    if len(old_shared) != 10901:
        raise ValueError(f'Original shared-user universe changed: {len(old_shared)} != 10901')
    excluded = sorted(used | old_shared)
    save(RUN / 'excluded_users.json', excluded)
    save(RUN / 'EXCLUSION_MANIFEST.json', {
        'created_utc': now(), 'historical_identity_files': history_files,
        'old_domain_interactions': old_inputs, 'historical_users': len(used),
        'old_shared_users': len(old_shared), 'excluded_union_count': len(excluded),
        'excluded_users_sha256': sha(RUN / 'excluded_users.json'),
        'old_shared_user_digest': digest(sorted(old_shared)),
        'identity_only_audit': True,
    })
    url_root = 'https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw'
    urls = [{
        'domain': domain, 'kind': kind, 'filename': filename,
        'url': f'{url_root}/{directory}/{filename}',
    } for domain in DOMAINS for kind, directory, filename in (
        ('reviews', 'review_categories', f'{domain}.jsonl.gz'),
        ('metadata', 'meta_categories', f'meta_{domain}.jsonl.gz'))]
    plan = {
        'schema': SEED, 'frozen_utc': now(), 'domains': list(DOMAINS),
        'domain_choice': 'Fixed CDs_and_Vinyl <-> Video_Games before new data or scores; no alternative pair or outcome-based replacement.',
        'official_source': 'https://amazon-reviews-2023.github.io/', 'downloads': urls,
        'data_root': str(DATA), 'output_root': str(RUN),
        'preprocess': {'implementation': str(EXTERNAL / 'src/llm4rec/data/amazon23.py'),
                       'rating_threshold': 4.0, 'iterative_kcore': True,
                       'min_uc': 5, 'min_sc': 5, 'min_history': 2,
                       'timestamp': 'integer milliseconds // 1000',
                       'metadata': 'Original _normalize: title/categories/store-or-brand; missing metadata items removed AFTER iterative 5-core.',
                       'post_metadata_filter': 'Original leave_one_out_split drops users with fewer than min_history+2=4 events; split labels are not used for CF cutoff or event selection.',
                       'item_text_fields': ['title', 'description'], 'item_text_max_chars': 512},
        'cutoff': CUTOFF, 'selection_seed': SEED,
        'sample': {'confirmation_max_per_direction': 420, 'development': 0,
                   'assignment': 'SHA256([seed,domain,user_id]) parity before eligibility; never change assigned direction.',
                   'within_direction': 'Ascending SHA256([seed,cohort,user_id]); take min(420, eligible). No replacement, no adaptive expansion.',
                   'shortfall': 'Keep every eligible user up to cap, report actual N; never change domain pair or direction. Zero total is an explicit infeasibility stop.'},
        'exclusion_manifest_sha256': sha(RUN / 'EXCLUSION_MANIFEST.json'),
        'excluded_users_sha256': sha(RUN / 'excluded_users.json'),
        'eligibility': 'First post-2021 singleton-timestamp unseen warm target, >=1 warm strict-before target event and >=1 warm strict-before source event. Preserve original eligibility; candidate materialization must have 49 unobserved warm negatives or stop without replacement.',
        'cf': {'family': 'SVD', 'dimensions': 32, 'seed': 2026,
               'training': 'Target-domain-only events strictly before cutoff; exclude ALL users shared between the TWO NEW processed domains, including unsampled users.'},
        'source': {'max_events': 6, 'selection': 'Latest strict-before positive source events',
                   'fields': ['title', 'category', 'brand', 'rating', 'date'],
                   'title_chars': 160, 'category_chars': 100, 'brand_chars': 60},
        'candidates': {'count': 50, 'positive': 1, 'negatives': 49,
                       'negative_pool': 'Warm target items excluding every observed target-domain item, including later events; hash sorted.',
                       'display': 'CF descending score, item-id ties; hash-assigned aliases independent of relevance.'},
        'methods': ['C', 'L0', 'LF', 'LM'], 'no_donor_model_calls': True,
        'bootstrap_components': 'User-level bootstrap stratified by target domain. Optional original-style donor mapping is compatibility metadata only, not the statistical resampling unit; no donor summary is consumed.',
        'statistics': {'primary': 'LM-LF NDCG@10', 'primary_ci': 0.975,
                       'family': 'Two horizontal primary contrasts: new-domain LM-LF; alternative-writer LM*-LF.',
                       'bootstrap_replicates': 10000, 'seed': 20261111,
                       'unit': 'Native user, resampled within target domain with frozen domain proportions',
                       'meaningful_delta': 0.01, 'selection_or_stopping_by_results': False},
        'no_model_calls_by_this_script': True, 'no_quality_metrics_or_natural_coverage': True,
        'code_sha256': {str(p): sha(p) for p in source_paths()},
    }
    save(PLAN, plan)
    status('selection_plan_frozen', excluded_users=len(excluded),
           per_direction_cap=420, domains=list(DOMAINS))


def checked_plan():
    plan = json.loads(PLAN.read_text())
    if tuple(plan['domains']) != DOMAINS or plan['selection_seed'] != SEED:
        raise ValueError('Frozen domain selection changed')
    for name, expected in plan['code_sha256'].items():
        if sha(name) != expected:
            raise ValueError(f'Frozen preparation dependency changed: {name}')
    if sha(RUN / 'excluded_users.json') != plan['excluded_users_sha256']:
        raise ValueError('Frozen excluded-user identities changed')
    return plan


def download(plan):
    RAW.mkdir(parents=True, exist_ok=True)
    for entry in plan['downloads']:
        destination = RAW / entry['filename']
        receipt = destination.with_name(destination.name + '.receipt.json')
        if receipt.exists():
            previous = json.loads(receipt.read_text())
            if destination.is_file() and sha(destination) == previous['sha256'] and previous['url'] == entry['url']:
                continue
            raise ValueError(f'Completed raw artifact changed: {destination}')
        if destination.exists():
            raise FileExistsError(f'Raw file has no completion receipt: {destination}')
        partial = destination.with_name(destination.name + '.part')
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {'User-Agent': 'memory-horizontal-research/1.0'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        status('downloading', filename=destination.name, resumed_from_bytes=offset)
        request = urllib.request.Request(entry['url'], headers=headers)
        with urllib.request.urlopen(request, timeout=120) as response:
            if offset and (response.status != 206 or not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-')):
                raise ValueError('Server did not acknowledge exact Range; preserve partial and stop')
            length = response.headers.get('Content-Length')
            expected = offset + int(length) if length else None
            downloaded, last = offset, time.monotonic()
            with partial.open('ab' if offset else 'xb') as stream:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    stream.write(chunk)
                    downloaded += len(chunk)
                    if time.monotonic() - last > 30:
                        status('downloading', filename=destination.name,
                               bytes_downloaded=downloaded, bytes_expected=expected)
                        last = time.monotonic()
            if expected is not None and downloaded != expected:
                raise ValueError(f'Incomplete download: {downloaded} != {expected}')
            network_headers = {key: response.headers.get(key) for key in ('Content-Length', 'ETag', 'Last-Modified', 'Content-Range')}
        os.replace(partial, destination)
        save(receipt, {**entry, 'completed_utc': now(), 'bytes': destination.stat().st_size,
                       'sha256': sha(destination), 'response_headers': network_headers,
                       'resumed_from_bytes': offset, 'model_calls': 0})
        status('download_complete', filename=destination.name, bytes=destination.stat().st_size)


def preprocess(plan):
    from llm4rec.data.amazon23 import Amazon23Adapter
    adapter = Amazon23Adapter()
    for domain in DOMAINS:
        destination = PROCESSED / domain
        receipt = destination / 'PROCESSING_RECEIPT.json'
        if receipt.exists():
            for filename, expected in json.loads(receipt.read_text())['files'].items():
                if sha(destination / filename) != expected:
                    raise ValueError(f'Processed artifact changed: {domain}/{filename}')
            continue
        if destination.exists():
            raise FileExistsError(f'Unreconciled partial processing directory: {destination}')
        relevant = [x for x in plan['downloads'] if x['domain'] == domain]
        for entry in relevant:
            path = RAW / entry['filename']
            raw_receipt = json.loads(path.with_name(path.name + '.receipt.json').read_text())
            if sha(path) != raw_receipt['sha256']:
                raise ValueError('Raw data hash changed before processing')
        status('preprocessing', domain=domain)
        cfg = {'data': {'name': 'amazon23', 'category': domain,
                        'raw_dir': str(RAW), 'processed_dir': str(PROCESSED),
                        **{key: plan['preprocess'][key] for key in
                           ('rating_threshold', 'iterative_kcore', 'min_uc', 'min_sc',
                            'min_history', 'item_text_fields', 'item_text_max_chars')}}}
        adapter.preprocess(cfg)
        files = {p.name: sha(p) for p in destination.glob('*.json*')}
        save(receipt, {'completed_utc': now(), 'config': cfg, 'files': files,
                       'raw_files': {x['filename']: sha(RAW / x['filename']) for x in relevant},
                       'adapter_sha256': sha(EXTERNAL / 'src/llm4rec/data/amazon23.py')})
        gc.collect()
        status('preprocessed', domain=domain)


def eligible_request(user, domain, histories, warm):
    other = DOMAINS[1 - DOMAINS.index(domain)]
    by_time = defaultdict(list)
    for event in histories.get((user, domain), []):
        by_time[event['timestamp']].append(event)
    prefix, seen = [], set()
    for timestamp, group in sorted(by_time.items()):
        if timestamp >= CUTOFF and len(group) == 1:
            target = group[0]
            source = [e for e in histories.get((user, other), []) if e['timestamp'] < timestamp]
            if (target['item_id'] in warm[domain] and target['item_id'] not in seen
                    and any(e['item_id'] in warm[domain] for e in prefix)
                    and source and any(e['item_id'] in warm[other] for e in source)
                    and len(warm[domain] - seen) >= 50):
                return {'user_id': user, 'domain': domain, 'source_domain': other,
                        'target_id': target['item_id'], 'target_timestamp': timestamp,
                        'target_rating': target['rating'], 'history': list(prefix),
                        'source_history': source}
        prefix.extend(group)
        seen.update(e['item_id'] for e in group)
    return None


def prepare(plan):
    import numpy as np
    from personal_rec.cf import fit_cf
    if (RUN / 'prepared/DONE.json').exists():
        raise FileExistsError('Prepared inputs already frozen; never overwrite')
    excluded = set(json.loads((RUN / 'excluded_users.json').read_text()))
    user_sets, input_hashes, metas = {}, {}, {}
    for domain in DOMAINS:
        path = PROCESSED / domain / 'interactions.jsonl'
        user_sets[domain] = set()
        with path.open() as stream:
            for line in stream:
                user_sets[domain].add(json.loads(line)['user_id'])
        input_hashes[str(path)] = sha(path)
        mp = PROCESSED / domain / 'item_meta.json'
        metas[domain] = json.loads(mp.read_text())
        input_hashes[str(mp)] = sha(mp)
    shared = set.intersection(*user_sets.values())
    histories, train, warm, counts = defaultdict(dict), {}, {}, {}
    for domain in DOMAINS:
        train_d, raw_count = {}, 0
        with (PROCESSED / domain / 'interactions.jsonl').open() as stream:
            for line in stream:
                raw = json.loads(line)
                raw_count += 1
                event = {key: raw[key] for key in ('user_id', 'item_id', 'timestamp', 'rating')}
                event['domain'] = domain
                key = (event['item_id'], event['timestamp'])
                if event['user_id'] in shared:
                    target = histories[event['user_id'], domain]
                elif event['timestamp'] < CUTOFF:
                    target, key = train_d, (event['user_id'], *key)
                else:
                    continue
                if key not in target or float(event['rating']) > float(target[key]['rating']):
                    target[key] = event
        train[domain] = list(train_d.values())
        warm[domain] = {e['item_id'] for e in train[domain]}
        if {e['user_id'] for e in train[domain]} & shared:
            raise AssertionError('Shared user leaked into CF training')
        if any(e['timestamp'] >= CUTOFF for e in train[domain]):
            raise AssertionError('Post-cutoff event leaked into CF training')
        counts[domain] = {'processed_events': raw_count, 'processed_users': len(user_sets[domain]),
                          'cf_training_events': len(train[domain]), 'warm_items': len(warm[domain])}
    histories = {key: sorted(events.values(), key=lambda e: (e['timestamp'], e['item_id']))
                 for key, events in histories.items()}
    selected = []
    for domain in DOMAINS:
        assigned, eligible = 0, []
        for user in sorted(shared - excluded):
            if DOMAINS[int(digest([SEED, 'domain', user]), 16) % 2] != domain:
                continue
            assigned += 1
            q = eligible_request(user, domain, histories, warm)
            if q:
                eligible.append(q)
        eligible.sort(key=lambda q: digest([SEED, 'cohort', q['user_id']]))
        chosen = eligible[:420]
        selected.extend(chosen)
        counts[domain].update(assigned_fresh_users=assigned, eligible=len(eligible),
                              confirmation=len(chosen), cap=420)
    selection = {'frozen_utc': now(), 'counts': counts, 'shared_users': len(shared),
                 'excluded_shared_users': len(shared & excluded),
                 'selected_users': len(selected), 'input_sha256': input_hashes,
                 'phases': {'confirmation': [{'user_id': q['user_id'], 'target_domain': q['domain'],
                                               'target_timestamp': q['target_timestamp']} for q in selected]},
                 'scores_used_for_selection': False, 'recommendation_metrics_computed': False,
                 'plan_sha256': sha(PLAN)}
    save(RUN / 'prepared/selection.json', selection)
    if not selected:
        raise ValueError('Fixed domain pair has zero eligible fresh users; no replacement allowed')
    status('selection_frozen', selected_users=len(selected),
           by_target_domain={d: counts[d]['confirmation'] for d in DOMAINS})
    models = {}
    for domain in DOMAINS:
        status('fitting_cf', domain=domain)
        model = fit_cf(train[domain], dimensions=32, seed=2026)
        models[domain] = model
        bp = RUN / 'backend' / domain
        bp.mkdir(parents=True, exist_ok=True)
        if (bp / 'cf.npz').exists():
            raise FileExistsError('Never overwrite an existing CF checkpoint')
        model.save(bp / 'cf.npz')
        save(bp / 'manifest.json', {'training': model.training_info,
             'events_sha256': digest(train[domain]), 'all_shared_users_excluded': len(shared),
             'shared_users_sha256': digest(sorted(shared)), 'domain_only': True,
             'checkpoint_sha256': sha(bp / 'cf.npz')})
    del train
    rows = []
    for q in selected:
        user, domain, source_domain = q['user_id'], q['domain'], q['source_domain']
        source = [{'fact_id': 'F' + str(index + 1), 'timestamp': e['timestamp'],
                   'date': datetime.fromtimestamp(e['timestamp'], timezone.utc).strftime('%Y-%m-%d'),
                   'rating': float(e['rating']), 'item_id': e['item_id'],
                   'text': item_text(metas[source_domain].get(e['item_id'], {}))}
                  for index, e in enumerate(q['source_history'][-6:])]
        if any(e['timestamp'] >= q['target_timestamp'] for e in source + q['history']):
            raise AssertionError('Evidence is not strictly before target')
        source_text = 'Source domain: ' + source_domain + '\n' + '\n'.join(
            f"{e['fact_id']}: date={e['date']}; rating={e['rating']:g}/5; {e['text']}" for e in source)
        observed = {e['item_id'] for e in histories[user, domain]}
        negatives = sorted(warm[domain] - observed,
                           key=lambda item: digest([SEED, 'negative', user, item]))[:49]
        if len(negatives) != 49:
            raise ValueError('Frozen selected user lacks 49 negatives; stop without replacement')
        candidates = negatives + [q['target_id']]
        model, state = models[domain], models[domain].user_state(q['history'])
        scores = {item: float(np.dot(state, model.embeddings[model.index[item]])) for item in candidates}
        ordered = sorted(candidates, key=lambda item: (-scores[item], item))
        alias_order = sorted(candidates, key=lambda item: digest([SEED, 'alias', user, item]))
        aliases = {item: f'X{index + 1:03d}' for index, item in enumerate(alias_order)}
        pool = [{'alias': aliases[item], 'item_id': item, 'cf_score': scores[item],
                 'cf_rank': index + 1, 'text': item_text(metas[domain].get(item, {}))}
                for index, item in enumerate(ordered)]
        rows.append({'user_id': user, 'request_id': 'mh1-' + digest([SEED, user, domain])[:20],
                     'target_domain': domain, 'source_domain': source_domain,
                     'target_item_id': q['target_id'], 'target_timestamp': q['target_timestamp'],
                     'source_text': source_text, 'source_evidence': source, 'candidates': pool,
                     'cf_ranking': [aliases[item] for item in ordered[:10]],
                     'metadata': {'target_history_count': len(q['history']),
                                  'source_history_count': len(q['source_history']),
                                  'selected_source_count': len(source),
                                  'source_text_sha256': digest(source_text),
                                  'target_history_sha256': digest(q['history']),
                                  'natural_cf_coverage_computed': False}})
    if len({r['user_id'] for r in rows}) != len(rows) or {r['user_id'] for r in rows} & excluded:
        raise AssertionError('Duplicate or prior-study user in new cohort')
    save(RUN / 'prepared/confirmation.json', rows)
    normalized = base.prepare_rows(RUN / 'prepared/confirmation.json')
    assignments = {}
    for domain in DOMAINS:
        group = [r for r in normalized if r['source_domain'] == domain]
        if len(group) >= 2:
            assignments.update(base.donor_assignments(group, 'confirmation'))
        elif group:
            row = group[0]
            assignments[row['episode_key']] = {'donor_episode_key': None, 'donor_user_id': None,
                'donor_request_id': None, 'donor_component_id': digest({'singleton': row['episode_key']}),
                'source_domain': domain, 'component_size': 1, 'statistical_component_only': True}
    save(RUN / 'prepared/donors.json', assignments)
    save(RUN / 'prepared/INTEGRITY.json', {
        'checked_utc': now(), 'passed': True, 'users': len(rows),
        'all_users_disjoint_from_prior_and_old_shared': True,
        'all_new_shared_users_excluded_from_cf': True, 'strict_before_checked': True,
        'original_prepare_rows_passed': True, 'candidate_count': 50,
        'unique_target_in_every_candidate_pool': all(sum(c['item_id'] == r['target_item_id'] for c in r['candidates']) == 1 for r in rows),
        'no_donor_model_calls': True, 'no_quality_metrics_or_natural_coverage': True,
        'formal_model_calls_planned': 4 * len(rows), 'model_calls_executed': 0,
    })
    save(RUN / 'prepared/DONE.json', {'completed_utc': now(), 'plan_sha256': sha(PLAN),
        'files': {str(p.relative_to(RUN)): sha(p) for p in sorted((RUN / 'prepared').glob('*.json'))},
        'counts': counts, 'users': len(rows), 'model_calls': 0,
        'recommendation_metrics_computed': False, 'natural_cf_coverage_computed': False})
    save(RUN / 'DATA_FINISHED.json', {'completed_utc': now(), 'passed': True,
        'prepared_path': str(RUN / 'prepared/confirmation.json'),
        'prepared_sha256': sha(RUN / 'prepared/confirmation.json'),
        'n_users': len(rows), 'by_target_domain': {d: counts[d]['confirmation'] for d in DOMAINS},
        'plan_sha256': sha(PLAN), 'model_calls': 0,
        'recommendation_metrics_computed': False, 'natural_cf_coverage_computed': False})
    status('prepared', users=len(rows), by_target_domain={d: counts[d]['confirmation'] for d in DOMAINS})


def self_test():
    # Meaningful temporal eligibility checks, including same-timestamp ties.
    d, s = DOMAINS
    def event(item, ts):
        return {'user_id': 'u', 'item_id': item, 'timestamp': ts, 'rating': 5.0}
    warm = {d: {'old', 'target', 'late'} | {f'n{i}' for i in range(60)}, s: {'src', 'future'}}
    histories = {('u', d): [event('old', CUTOFF - 10), event('target', CUTOFF + 10)],
                 ('u', s): [event('src', CUTOFF - 1), event('future', CUTOFF + 10)]}
    q = eligible_request('u', d, histories, warm)
    assert q['target_id'] == 'target' and [e['item_id'] for e in q['source_history']] == ['src']
    histories['u', d].append(event('late', CUTOFF + 10))
    assert eligible_request('u', d, histories, warm) is None
    histories['u', d] = [event('old', CUTOFF - 10), event('target', CUTOFF + 10)]
    histories['u', s] = [event('future', CUTOFF + 10)]
    assert eligible_request('u', d, histories, warm) is None
    print('PASS: strict-before source, tied target timestamp exclusion, future-only source rejection')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'download', 'preprocess', 'prepare', 'all', 'self-test'))
    args = parser.parse_args()
    if args.command == 'self-test':
        self_test()
        return
    RUN.mkdir(parents=True, exist_ok=True)
    with (RUN / '.preparation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.command == 'freeze':
                freeze()
                return
            plan = checked_plan()
            if args.command in ('download', 'all'):
                download(plan)
            if args.command in ('preprocess', 'all'):
                preprocess(plan)
            if args.command in ('prepare', 'all'):
                prepare(plan)
        except Exception as exc:
            status('failed', error_type=type(exc).__name__, error=str(exc),
                   partial_artifacts_preserved=True, automatic_retry=False)
            if args.command != 'freeze':
                base.atomic_json(RUN / 'DATA_FINISHED.json', {'completed_utc': now(),
                    'passed': False, 'error_type': type(exc).__name__, 'error': str(exc),
                    'partial_artifacts_preserved': True, 'automatic_retry': False,
                    'model_calls': 0})
            raise


if __name__ == '__main__':
    main()
