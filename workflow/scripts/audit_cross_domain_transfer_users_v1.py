#!/usr/bin/env python3
"""Audit unused native identities and temporal eligibility; never score targets.

The inherited v7 exclusion bank preserves shared users for CF training. All
previous prepared evaluation identities are conservatively treated as used.
Existing outputs are immutable. No model, API, or recommendation metric is used.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ('Industrial_and_Scientific', 'Office_Products')
CUTOFF = 1609459200
SEED = 'cross-domain-transfer-v1-20261111'
HISTORY_FILES = [
    'reports/cohort_patterns/frozen/requests.json',
    'runs/study/prepared/requests_all.json',
    'runs/prepared/requests.json',
    'runs/mechanism_v2/prepared/requests.json',
    'runs/mechanism_v2/prepared_e3/requests.json',
    'runs/mechanism_v2/backend_followup/prepared/requests.json',
    'runs/mechanism_v2/provenance_cross/prepared/requests.json',
    'runs/attribution_v1/prepared/requests.json',
    'runs/discovery_v3/llm/prepared/requests.json',
    'runs/verification_v5/prepared/requests.json',
    'runs/memory_boundary_v6/prepared/requests.json',
    'runs/evidence_coverage_v7/prepared/prior_evaluated_users.json',
    'runs/evidence_coverage_v7/prepared/development/requests.json',
    'runs/evidence_coverage_v7/prepared/confirmation_pool/requests.json',
    'runs/evidence_coverage_v7/prepared/confirmation_v3/requests.json',
    'runs/evidence_complement_v8/prepared/development.json',
    'runs/evidence_complement_v8/prepared/confirmation_reserve.json',
]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def native_users(value):
    if isinstance(value, dict):
        if isinstance(value.get('user_id'), str):
            yield value['user_id']
        for key, child in value.items():
            if key not in ('items', 'candidate_text', 'scores', 'states'):
                yield from native_users(child)
    elif isinstance(value, list):
        for child in value:
            yield from native_users(child)


def historical_users(extra_files=()):
    files = {ROOT / p for p in HISTORY_FILES} | {Path(p).resolve() for p in extra_files}
    # Bounded, named fixture/preparation patterns; never recursively scan outputs.
    patterns = [
        'runs/feature_salience_v10/prepared/*.json',
        'runs/attention_heads_v11/prepared/*.json',
        'runs/interecagent_reproduction/*/fixture/*.json',
        'runs/interecagent_reproduction/*/fixture/*.jsonl',
        'runs/interecagent_reproduction/*/prepared/*.json',
        'runs/interecagent_reproduction/*/prepared/*.jsonl',
    ]
    for pattern in patterns:
        files.update(p for p in ROOT.glob(pattern)
            if p.name not in ('items.json', 'train_events.json', 'labels.json'))
    used, records = set(), []
    for path in sorted(files):
        if not path.is_file():
            continue
        if path.suffix == '.jsonl':
            identities = set()
            with path.open() as stream:
                for line in stream:
                    if line.strip():
                        identities.update(native_users(json.loads(line)))
        else:
            value = read(path)
            identities = (set(value) if path.name == 'prior_evaluated_users.json'
                          else set(native_users(value)))
        used.update(identities)
        records.append({'path':str(path), 'sha256':sha(path),
                        'native_users':len(identities)})
    return used, records


def load_data(data_root, bank):
    histories = defaultdict(dict)
    user_sets, warm, raw_counts, input_hashes = {}, {}, {}, {}
    train_shared = set()
    pretrain_users = set()
    for domain in DOMAINS:
        path = Path(data_root) / domain / 'interactions.jsonl'
        input_hashes[str(path.resolve())] = sha(path)
        users, catalog, count = set(), set(), 0
        with path.open() as stream:
            for line in stream:
                v = json.loads(line)
                user, item, ts = v['user_id'], v['item_id'], v['timestamp']
                if not isinstance(user, str) or not isinstance(ts, (int, float)):
                    raise ValueError('Unexpected input identity/timestamp schema')
                if not 4 <= float(v['rating']) <= 5:
                    raise ValueError('Inherited positive-rating data changed')
                users.add(user); count += 1
                if user not in bank and ts < CUTOFF:
                    catalog.add(item); pretrain_users.add(user)
                if user in bank:
                    event = {k:v[k] for k in ('user_id','item_id','timestamp','rating')}
                    event.update(domain=domain, source='Amazon23/'+domain)
                    ek = (item, ts)
                    current = histories[user, domain].get(ek)
                    if current is None or event['rating'] > current['rating']:
                        histories[user, domain][ek] = event
        user_sets[domain], warm[domain], raw_counts[domain] = users, catalog, count
        print('Loaded', domain, count, 'events', len(users), 'users', flush=True)
    shared = set.intersection(*user_sets.values())
    train_shared = pretrain_users & shared
    histories = {key:sorted(events.values(), key=lambda e:(e['timestamp'],e['item_id']))
                 for key, events in histories.items()}
    return histories, user_sets, warm, raw_counts, input_hashes, train_shared


def eligible_request(user, domain, histories, warm):
    """First eligible target; source timing is checked at that same target event."""
    other = DOMAINS[1-DOMAINS.index(domain)]
    events = histories.get((user,domain), [])
    by_time = defaultdict(list)
    for event in events:
        by_time[event['timestamp']].append(event)
    prefix, seen = [], set()
    for ts, group in sorted(by_time.items()):
        if ts >= CUTOFF and len(group) == 1:
            target = group[0]
            source = [e for e in histories.get((user,other),[]) if e['timestamp'] < ts]
            if (target['item_id'] in warm[domain] and target['item_id'] not in seen
                and any(e['item_id'] in warm[domain] for e in prefix)
                and source and any(e['item_id'] in warm[other] for e in source)
                and len(warm[domain] - seen) >= 50):
                return {'user_id':user, 'domain':domain, 'source_domain':other,
                    'target_id':target['item_id'], 'target_timestamp':ts,
                    'target_rating':target['rating'], 'history':list(prefix),
                    'source_history':source,
                    'stratum':'1-4' if len(prefix)<=4 else '5+',
                    'request_id':'cdt1-'+digest([SEED,'request',user,domain])[:20]}
        prefix.extend(group); seen.update(e['item_id'] for e in group)
    return None


def audit(data_root, extra_files=()):
    bank_path = ROOT/'runs/evidence_coverage_v7/prepared/heldout_users.json'
    bank = set(read(bank_path))
    used, historical = historical_users(extra_files)
    histories, users, warm, raw_counts, hashes, train_shared = load_data(data_root,bank)
    shared = set.intersection(*users.values())
    if not bank <= shared:
        raise ValueError('Inherited exclusion bank does not match raw identities')
    fresh = bank-used
    candidates, assigned, available = [], [], Counter()
    both = 0
    for user in sorted(fresh):
        rows = [eligible_request(user,d,histories,warm) for d in DOMAINS]
        rows = [q for q in rows if q is not None]
        candidates.extend(rows); both += len(rows)==2
        for q in rows:
            available[q['domain']+'|'+q['stratum']] += 1
        # Assignment precedes eligibility: never switch domain after failure.
        domain = DOMAINS[int(digest([SEED,'domain',user]),16)%2]
        assigned.extend(q for q in rows if q['domain']==domain)
    counts = Counter(q['domain']+'|'+q['stratum'] for q in assigned)
    result = {'schema':'cross-domain-transfer-user-audit-v1',
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'dataset_root':str(Path(data_root).resolve()), 'cutoff':CUTOFF,
        'seed':SEED, 'historical_identity_files':historical,
        'input_sha256':hashes, 'heldout_bank_path':str(bank_path),
        'heldout_bank_sha256':sha(bank_path),
        'shared_raw_users':len(shared), 'inherited_heldout_bank':len(bank),
        'historical_users_all_datasets':len(used),
        'historical_shared_amazon23_users':len(used&shared),
        'historical_users_in_bank':len(used&bank),
        'fresh_native_users_in_bank':len(fresh),
        'shared_users_retained_in_training_before_cutoff':len(train_shared),
        'fresh_shared_users_outside_bank_not_used_for_this_experiment':len(shared-bank-used),
        'raw_event_counts':raw_counts,
        'training_catalog_by_domain':{d:len(warm[d]) for d in DOMAINS},
        'eligible_either_direction_users':len({q['user_id'] for q in candidates}),
        'eligible_both_direction_users':both,
        'eligible_direction_strata_before_assignment':dict(available),
        'eligible_after_fixed_domain_assignment':len(assigned),
        'eligible_assigned_direction_strata':dict(counts),
        'eligibility':'Native shared identity; inherited bank; no prior prepared evaluation identity; first post-cutoff singleton unseen warm target with >=1 warm target prefix event and >=1 warm source prefix event; all prefix events strict-before target; at least 50 available target catalog items.',
        'domain_assignment':'SHA256([seed,domain,native_user]) parity BEFORE eligibility; no alternate-direction rescue.',
        'quality_metrics_computed':False, 'llm_calls':0,
        'limitations':['Processed positive-rating full-period 5-core data; not population cold start.',
            'Prepared identities excluded conservatively even if no completed reader result.',
            'Shared membership uses full-period data; source evidence itself must precede prediction.',
            'No recommendation scores, target coverage, or target ranks used for selection.']}
    return result, assigned, used


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default=str(ROOT.parent/'llm4rec-bias-Integrated/data/processed/amazon23'))
    parser.add_argument('--output',default=str(ROOT/'reports/cross_domain_transfer_v1/user_availability_audit.json'))
    parser.add_argument('--history-file',action='append',default=[])
    args=parser.parse_args()
    out=Path(args.output)
    if out.exists(): raise FileExistsError('Audit output already exists; choose a new filename')
    result, assigned, used = audit(args.data,args.history_file)
    result['code_sha256']=sha(__file__)
    result['eligible_assigned_identity_sha256']=digest(sorted(q['user_id'] for q in assigned))
    result['historical_identity_union_sha256']=digest(sorted(used))
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x') as stream: json.dump(result,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('historical_identity_files','input_sha256')},indent=2))


if __name__=='__main__': main()
