#!/usr/bin/env python3
"""Freeze expanded v7 training exclusions and final-checkpoint request pools.

No recommendation scores or LLM outcomes are consulted during any selection.
Run once per output directory; completed assets are immutable.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal_rec.evidence_coverage import select_mask_groups, stable_hash
from prepare_verification_v5 import key as legacy_key

DOMAINS = ('Industrial_and_Scientific', 'Office_Products')
CUTOFF = 1609459200
PRIOR = [
    'runs/prepared/requests.json', 'runs/mechanism_v2/prepared/requests.json',
    'runs/mechanism_v2/prepared_e3/requests.json',
    'runs/mechanism_v2/backend_followup/prepared/requests.json',
    'runs/mechanism_v2/provenance_cross/prepared/requests.json',
    'runs/attribution_v1/prepared/requests.json',
    'runs/discovery_v3/llm/prepared/requests.json',
    'runs/verification_v5/prepared/requests.json',
    'runs/memory_boundary_v6/prepared/requests.json',
]


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                              indent=None if compact else 2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='../llm4rec-bias-Integrated/data/processed/amazon23')
    p.add_argument('--output', default='runs/evidence_coverage_v7/prepared')
    p.add_argument('--protocol', default='configs/evidence_coverage_v7_protocol.json')
    a = p.parse_args()
    start = time.perf_counter()
    out = Path(a.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Output must be empty; frozen data is never replaced.')
    out.mkdir(parents=True, exist_ok=True)
    protocol = read(a.protocol)
    assert protocol['version'] == 'evidence-coverage-v7-design-2'
    assert protocol['data_plan']['additional_bank_size'] == 5000
    assert protocol['sample_size']['development_n'] == 96
    write(out / 'protocol_snapshot.json', protocol)
    input_hashes = {a.protocol: sha(a.protocol)}
    previous_users = set()
    for filename in PRIOR:
        previous_users.update(q['user_id'] for q in read(filename))
        input_hashes[filename] = sha(filename)
    old_v6 = {q['user_id']: q for q in read(PRIOR[-1])}
    all_events, by_user_domain, users = [], defaultdict(list), {}
    duplicate_counts = {}
    for domain in DOMAINS:
        filename = Path(a.data) / domain / 'interactions.jsonl'
        input_hashes[str(filename)] = sha(filename)
        unique, raw_count = {}, 0
        with filename.open() as stream:
            for line in stream:
                v = json.loads(line)
                e = {k: v[k] for k in ('user_id', 'item_id', 'timestamp', 'rating')}
                assert 4 <= float(e['rating']) <= 5
                e.update(domain=domain, source='Amazon23/' + domain)
                identity = e['user_id'], e['item_id'], e['timestamp']
                if identity not in unique or e['rating'] > unique[identity]['rating']:
                    unique[identity] = e
                raw_count += 1
        events = sorted(unique.values(), key=lambda e: (e['user_id'], e['timestamp'], e['item_id']))
        duplicate_counts[domain] = raw_count - len(events)
        users[domain] = {e['user_id'] for e in events}
        for e in events:
            by_user_domain[e['user_id'], domain].append(e)
        all_events.extend(events)
        del unique
        print('Loaded', domain, len(events), flush=True)
    shared = set.intersection(*(users[d] for d in DOMAINS))
    old_bank = {u for u in shared if int(legacy_key(u, 'bank'), 16) % 100 < 40}
    old_bank_file = Path('runs/verification_v5/prepared/heldout_users.json')
    assert old_bank == set(read(old_bank_file))
    input_hashes[str(old_bank_file)] = sha(old_bank_file)
    assert len(shared) == 10901 and len(old_bank) == 4408
    assert len(previous_users & shared) == 1600
    new_candidates = shared - old_bank - previous_users
    assert len(new_candidates) == 6493
    additional = sorted(new_candidates, key=lambda u: (stable_hash('coverage-v7-bank-20261107', u), u))[:5000]
    bank = old_bank | set(additional)
    assert len(bank) == 9408
    train = [e for e in all_events if e['timestamp'] < CUTOFF and e['user_id'] not in bank]
    train_users = {e['user_id'] for e in train}
    assert not train_users & bank
    warm = {e['item_id'] for e in train}
    warm_domain = {d: sorted({e['item_id'] for e in train if e['domain'] == d}) for d in DOMAINS}
    first = {}
    for e in train:
        first[e['item_id']] = min(first.get(e['item_id'], e['timestamp']), e['timestamp'])
    print('Expanded bank / train / warm', len(bank), len(train), len(warm), flush=True)
    tool_stub = SimpleNamespace(index={item: j for j, item in enumerate(sorted(warm))})
    eligible, skipped = {}, Counter()
    fresh_ids = bank - previous_users
    query_identity_pool = fresh_ids | set(old_v6)
    assignments = {}
    for u in sorted(query_identity_pool):
        domain = DOMAINS[int(legacy_key(u, 'domain'), 16) % 2]
        assignments[u] = domain
        by_time = defaultdict(list)
        for e in by_user_domain[u, domain]:
            by_time[e['timestamp']].append(e)
        prefix, seen, warm_seen = [], set(), set()
        for timestamp, group in sorted(by_time.items()):
            if timestamp >= CUTOFF:
                reason = ('tied_timestamp' if len(group) != 1 else
                          'cold_target' if group[0]['item_id'] not in warm else
                          'repeat_target' if group[0]['item_id'] in seen else
                          'fewer_than_two_warm_prefix_items' if len(warm_seen) < 2 else None)
                if reason:
                    skipped[reason] += 1
                else:
                    target = group[0]
                    other = DOMAINS[1-DOMAINS.index(domain)]
                    source = [e for e in by_user_domain[u, other] if e['timestamp'] < timestamp]
                    available = [item for item in warm_domain[domain] if item not in seen and item != target['item_id']]
                    # Construct the common candidate pool BEFORE any B selection.
                    negatives = random.Random(int(stable_hash('coverage-v7-negative-pool-20261107', u), 16)).sample(available, 49)
                    candidates = sorted([target['item_id']] + negatives, key=lambda item:
                        (stable_hash('coverage-v7-candidate-order-20261107', u, item), item))
                    b_items = select_mask_groups(tool_stub, prefix, u, domain)
                    rid = 'v7-' + stable_hash('coverage-v7-request-20261107', u)[:20]
                    q = dict(id=rid, request_id=rid, pair_id=rid, user_id=u,
                        target_domain=domain, domain=domain, target_id=target['item_id'], target=target['item_id'],
                        target_timestamp=timestamp, target_rating=target['rating'], history=list(prefix),
                        source_history=source, candidates=candidates, setting='target_only',
                        target_history_length=len(prefix), source_history_length=len(source),
                        warm_history_length=sum(e['item_id'] in warm for e in prefix),
                        warm_unique_history_length=len(warm_seen), b_item_ids=b_items,
                        evidence_coverage_b_item_ids=b_items,
                        b_history=[e for e in prefix if e['item_id'] in b_items],
                        history_sha256=object_hash(prefix), candidate_pool_sha256=object_hash(candidates),
                        candidate_aliases={item: 'C%02d' % (j+1) for j,item in enumerate(candidates)},
                        request='Recommend 10 ' + domain.replace('_',' ').lower() + ' items for me, ranked from most to least relevant.')
                    q['b_history_sha256'] = object_hash(q['b_history'])
                    if u in old_v6:
                        q['original_v6_request_id'] = old_v6[u]['id']
                        q['original_v6_request_sha256'] = object_hash(old_v6[u])
                        q['development_selection_sha256'] = stable_hash('coverage-v7-dev-20261107', u)
                        q['cohort_split'] = 'development'
                    else:
                        q['confirmation_selection_sha256'] = stable_hash('coverage-v7-confirm-20261107', u)
                        q['cohort_split'] = 'confirmation_pool'
                    eligible[u] = q
                    break
            prefix.extend(group)
            seen.update(e['item_id'] for e in group)
            warm_seen.update(e['item_id'] for e in group if e['item_id'] in warm)
    development, confirmation, dev_counts, pool_counts = [], [], {}, {}
    for domain in DOMAINS:
        dev = sorted((q for u,q in eligible.items() if u in old_v6 and q['target_domain'] == domain),
            key=lambda q: (q['development_selection_sha256'], q['user_id']))
        assert len(dev) >= 48
        dev_counts[domain] = len(dev)
        development.extend(dev[:48])
        pool = sorted((q for u,q in eligible.items() if u in fresh_ids and q['target_domain'] == domain),
            key=lambda q: (q['confirmation_selection_sha256'], q['user_id']))
        pool_counts[domain] = len(pool)
        confirmation.extend(pool)
    selected = development + confirmation
    assert len({q['user_id'] for q in selected}) == len(selected)
    assert not {q['user_id'] for q in confirmation} & previous_users
    for phase, rows in [('development', development), ('confirmation_pool', confirmation)]:
        for j,q in enumerate(rows):
            q['request_index'] = j
            assert q['user_id'] in bank and q['user_id'] not in train_users
            assert len(q['candidates']) == len(set(q['candidates'])) == 50
            assert q['target_id'] in q['candidates']
            assert q['target_timestamp'] >= CUTOFF
            assert all(e['timestamp'] < q['target_timestamp'] and e['user_id'] == q['user_id'] for e in q['history'] + q['source_history'])
            assert all(e['domain'] == q['target_domain'] for e in q['history'])
            assert not set(q['candidates']) & {e['item_id'] for e in q['history']}
            assert all(first[i] < CUTOFF for i in q['candidates'])
            assert 0 < len(q['b_item_ids']) < q['warm_unique_history_length']
        write(out / phase / 'requests.json', rows)
    weights = {d: n / len(confirmation) for d,n in pool_counts.items()}
    write(out / 'confirmation_pool' / 'domain_weights.json', weights)
    needed = warm | {e['item_id'] for q in selected for e in q['history'] + q['source_history']}
    items = {}
    for domain in DOMAINS:
        path = Path(a.data) / domain / 'item_meta.json'
        input_hashes[str(path)] = sha(path)
        metadata = read(path)
        for item,m in metadata.items():
            if item in needed:
                items[item] = {k:m.get(k,'') for k in ('title','categories','brand')}
                items[item].update(item_id=item, domain=domain, description='')
        del metadata
    assert needed <= set(items)
    assert all(items[i]['domain'] == q['target_domain'] for q in selected for i in q['candidates'])
    write(out / 'train_events.json', train, compact=True)
    write(out / 'items.json', items, compact=True)
    write(out / 'catalog.json', sorted(warm))
    write(out / 'catalog_by_domain.json', warm_domain)
    write(out / 'catalog_first_seen.json', first)
    write(out / 'heldout_users.json', sorted(bank))
    write(out / 'additional_heldout_users.json', additional)
    write(out / 'prior_evaluated_users.json', sorted(previous_users))
    write(out / 'domain_assignments.json', assignments)
    manifest = dict(version='evidence-coverage-v7-final-preparation-1', protocol_version=protocol['version'],
        status='frozen_before_training_and_reader_outcomes', cutoff=CUTOFF, shared_users=len(shared),
        original_bank_users=len(old_bank), additional_bank_users=len(additional), heldout_bank_users=len(bank),
        prior_evaluated_users=len(previous_users), prior_evaluated_shared_users=len(previous_users & shared),
        training_events=len(train), training_users=len(train_users), warm_items=len(warm),
        warm_items_by_domain={d:len(v) for d,v in warm_domain.items()}, max_train_timestamp=max(e['timestamp'] for e in train),
        development_users=len(development), eligible_old_v6_by_domain=dev_counts,
        fresh_eligible_users=len(confirmation), fresh_eligible_by_domain=pool_counts,
        confirmation_domain_weights=weights, training_query_user_overlap=0, confirmation_prior_user_overlap=0,
        original_v6_target_changed_development_users=sum(q['target_timestamp'] != old_v6[q['user_id']]['target_timestamp'] for q in development),
        duplicate_interactions_removed=duplicate_counts, skipped_candidate_events=dict(skipped),
        candidate_seed='coverage-v7-negative-pool-20261107|user_id', candidate_count=50,
        target_rule=protocol['data_plan']['target_rule'], input_sha256=input_hashes,
        code_sha256={str(p):sha(p) for p in (Path(__file__), Path('scripts/prepare_verification_v5.py'), Path('personal_rec/evidence_coverage.py'))},
        training_performed=False, new_api_calls=0, elapsed_seconds=time.perf_counter()-start)
    write(out / 'manifest.json', manifest)
    write(out / 'DONE.json', dict(status='completed_final_preparation',
        output_sha256={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name != 'DONE.json'}))
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('input_sha256','code_sha256')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
