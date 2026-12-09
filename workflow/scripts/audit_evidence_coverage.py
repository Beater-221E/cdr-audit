#!/usr/bin/env python3
"""Independent, standard-library pre-inference audit of final v7 assets."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def hkey(*parts):
    return hashlib.sha256('|'.join(map(str, parts)).encode()).hexdigest()


def check(value, message):
    if not value:
        raise AssertionError(message)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared', default='runs/evidence_coverage_v7/prepared')
    p.add_argument('--data', default='../llm4rec-bias-Integrated/data/processed/amazon23')
    p.add_argument('--output', default='runs/evidence_coverage_v7/data_audit.json')
    a = p.parse_args()
    root = Path(a.prepared)
    check((root/'DONE.json').exists(), 'Preparation has not completed')
    development = read(root/'development/requests.json')
    fresh = read(root/'confirmation_pool/requests.json')
    qs = development + fresh
    users = {q['user_id'] for q in qs}
    bank = set(read(root/'heldout_users.json'))
    old = set(read(root/'prior_evaluated_users.json'))
    check(len(users) == len(qs), 'One request per user violated')
    check(len(development) == 96 and all(v == 48 for v in Counter(q['target_domain'] for q in development).values()), 'Development allocation changed')
    check(not {q['user_id'] for q in fresh} & old, 'Fresh user was previously evaluated')
    check({q['user_id'] for q in development} <= old, 'Development must use old users')
    check(users <= bank and len(bank) == 9408, 'Wrong training exclusion bank')
    train = read(root/'train_events.json')
    check(not {e['user_id'] for e in train} & bank, 'Heldout user entered training')
    check(all(e['timestamp'] < 1609459200 and e['rating'] >= 4 for e in train), 'Training time/feedback leakage')
    warm = {e['item_id'] for e in train}
    check(warm == set(read(root/'catalog.json')), 'Warm catalog does not match training')
    catalog_by_domain = defaultdict(set)
    for event in train:
        catalog_by_domain[event['domain']].add(event['item_id'])
    n_train = len(train)
    del train
    # Reconstruct native histories from the original source, independently of
    # serialized prepared histories and including all earlier ineligible events.
    source_events = {}
    input_hashes = {}
    for domain in sorted(catalog_by_domain):
        path = Path(a.data)/domain/'interactions.jsonl'
        input_hashes[str(path)] = sha(path)
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row['user_id'] not in users:
                    continue
                event = {k: row[k] for k in ('user_id','item_id','timestamp','rating')}
                event.update(domain=domain, source='Amazon23/'+domain)
                key = domain, event['user_id'], event['item_id'], event['timestamp']
                if key not in source_events or event['rating'] > source_events[key]['rating']:
                    source_events[key] = event
    by_user_domain = defaultdict(list)
    for event in source_events.values():
        by_user_domain[event['user_id'], event['domain']].append(event)
    for events in by_user_domain.values():
        events.sort(key=lambda e: (e['timestamp'], e['item_id']))
    for q in qs:
        events = by_user_domain[q['user_id'], q['target_domain']]
        prefix = [e for e in events if e['timestamp'] < q['target_timestamp']]
        check(prefix == q['history'], 'History is not the exact strict source prefix: '+q['id'])
        seen = {e['item_id'] for e in prefix}
        warm_seen = seen & warm
        check(len(warm_seen) >= 2, 'Insufficient warm groups')
        k = min(3, len(warm_seen)//2)
        expected_b = sorted(warm_seen, key=lambda i: (hkey('coverage-v7-mask-20261107', q['user_id'], q['target_domain'], i), i))[:k]
        check(expected_b == q['b_item_ids'], 'B selection differs from frozen hash rule')
        check(q['b_history'] == [e for e in prefix if e['item_id'] in set(expected_b)], 'B events dropped or changed')
        candidates = q['candidates']
        check(len(candidates) == len(set(candidates)) == 50, 'Candidate count changed')
        check(q['target_id'] in candidates and not set(candidates) & seen, 'Target/prefix exclusion failure')
        check(set(candidates) <= catalog_by_domain[q['target_domain']], 'Candidate is not warm in target domain')
        check(candidates == sorted(candidates, key=lambda i: (hkey('coverage-v7-candidate-order-20261107', q['user_id'], i), i)), 'Candidate display order changed')
        by_time = defaultdict(list)
        for event in events:
            by_time[event['timestamp']].append(event)
        prior, prior_warm = set(), set()
        first_target = None
        for timestamp, group in sorted(by_time.items()):
            if (timestamp >= 1609459200 and len(group) == 1 and group[0]['item_id'] in warm
                    and group[0]['item_id'] not in prior and len(prior_warm) >= 2):
                first_target = group[0]
                break
            prior.update(e['item_id'] for e in group)
            prior_warm.update(e['item_id'] for e in group if e['item_id'] in warm)
        check(first_target is not None and first_target['item_id'] == q['target_id'] and first_target['timestamp'] == q['target_timestamp'], 'Target is not the first eligible event')
    for path in (root/'development/requests.json', root/'confirmation_pool/requests.json',
                 root/'train_events.json', root/'catalog.json', root/'heldout_users.json', Path(__file__)):
        input_hashes[str(path)] = sha(path)
    report = dict(status='passed', schema='evidence-coverage-independent-data-audit-v1',
        development_users=len(development), fresh_pool_users=len(fresh), training_events=n_train,
        heldout_bank_users=len(bank), warm_items=len(warm), input_sha256=input_hashes,
        checks=['all heldout identities absent from training', 'strict training cutoff',
                'exact source history prefix including earlier ineligible events',
                'first eligible singleton unseen warm target', 'one user per request',
                'fresh identities absent from all historical evaluation lists',
                'B hash selection and complete repeated-event retention',
                'fixed50 warm unseen target-domain candidates and hash display order'],
        limitations=['Full-period five-core filtering and shared-user membership are inherited.',
                     'Metadata snapshot has no temporal provenance.',
                     'Target injection measures conditional ranking, not retrieval recall.'])
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k: report[k] for k in ('status','development_users','fresh_pool_users','training_events','heldout_bank_users','warm_items')}, indent=2))


if __name__ == '__main__':
    main()
