#!/usr/bin/env python3
"""Independent identity/time/item-overlap gate; never reads quality results."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
from audit_cross_domain_transfer_users_v1 import ROOT, DOMAINS, CUTOFF, historical_users, native_users, read, sha


def main():
    fixture=ROOT/'runs/cross_domain_transfer_v1/fixture'
    output=ROOT/'reports/cross_domain_transfer_v1/data_integrity_gate.json'
    if output.exists():raise FileExistsError('Independent data gate is immutable')
    audit=read(fixture/'user_availability_audit.json')
    protocol=read(fixture/'protocol.json')
    selection=read(fixture/'selection.json')['requests']
    cohort={q['user_id'] for q in selection}
    rows=[json.loads(line) for line in (fixture/'requests.jsonl').read_text().splitlines() if line.strip()]
    labels=read(fixture/'labels.json')
    catalogs=read(ROOT/'runs/evidence_coverage_v7/prepared/catalog_by_domain.json')
    catalog_overlap=set(catalogs[DOMAINS[0]])&set(catalogs[DOMAINS[1]])
    raw_items={};raw_hashes={};raw_matches={}
    for domain in DOMAINS:
        path=Path(audit['dataset_root'])/domain/'interactions.jsonl'
        items=set();h=hashlib.sha256()
        with path.open('rb') as stream:
            for line in stream:
                h.update(line);items.add(json.loads(line)['item_id'])
        raw_items[domain]=items;raw_hashes[str(path)]=h.hexdigest()
        raw_matches[domain]=h.hexdigest()==audit['input_sha256'][str(path)]
        print('Checked raw item identities',domain,len(items),flush=True)
    raw_overlap=raw_items[DOMAINS[0]]&raw_items[DOMAINS[1]]
    train_path=ROOT/'runs/evidence_coverage_v7/prepared/train_events.json'
    raw=train_path.read_bytes();train_hash=hashlib.sha256(raw).hexdigest()
    train=json.loads(raw);del raw
    train_users={d:set() for d in DOMAINS};max_time=0
    for event in train:
        train_users[event['domain']].add(event['user_id'])
        max_time=max(max_time,event['timestamp'])
    train_count=len(train);del train
    train_union=set.union(*train_users.values())
    train_bridges=set.intersection(*train_users.values())
    violations=Counter()
    for q in rows:
        target=labels[q['request_id']]['target_item_id']
        source_items={e['item_id'] for e in q['source_history']}
        violations['target_in_source_prefix']+=target in source_items
        violations['candidate_in_source_prefix']+=bool(set(q['candidates'])&source_items)
        violations['target_in_target_prefix']+=target in {e['item_id'] for e in q['history']}
        violations['history_identity_or_time']+=any(e['user_id']!=q['user_id'] or e['timestamp']>=q['prediction_timestamp'] for e in q['history']+q['source_history'])
        violations['candidate_wrong_domain_or_not_warm']+=not set(q['candidates'])<=set(catalogs[q['domain']])
    used,records=historical_users()
    bank=set(read(ROOT/'runs/evidence_coverage_v7/prepared/heldout_users.json'))
    old_base=set(read(ROOT/'runs/evidence_coverage_v7/prepared/prior_evaluated_users.json'))
    old_base.update(native_users(read(ROOT/'runs/evidence_coverage_v7/prepared/confirmation_pool/requests.json')))
    extra=(used&bank)-old_base
    sources={}
    for record in records:
        path=Path(record['path'])
        if path.suffix=='.json':identities=set(native_users(read(path)))
        else:
            identities=set()
            with path.open() as stream:
                for line in stream:
                    if line.strip():identities.update(native_users(json.loads(line)))
        if identities&extra:sources[str(path.relative_to(ROOT))]=len(identities&extra)
    checks={
        'raw_inputs_match_frozen_audit':all(raw_matches.values()),
        'training_hash_matches_frozen_protocol':train_hash==protocol['inputs']['train_events_sha256'],
        'raw_item_domains_disjoint':not raw_overlap,
        'warm_catalog_domains_disjoint':not catalog_overlap,
        'all_cohort_users_absent_from_training':not cohort&train_union,
        'all_cohort_users_absent_from_prior_evaluation_or_donor_histories':not cohort&used,
        'training_strictly_before_cutoff':max_time<CUTOFF,
        'actual_training_bridges_exist':bool(train_bridges),
        'all_request_item_identity_and_prefix_checks_pass':not any(violations.values()),
        'one_request_per_confirmation_native_user':len(rows)==len({q['user_id'] for q in rows})==398,
        'all_confirm_ids_have_separate_labels':set(labels)=={q['request_id'] for q in rows}}
    report={'schema':'cross-domain-transfer-data-integrity-v1',
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'status':'passed' if all(checks.values()) else 'failed','checks':checks,
        'cohort_users':len(cohort),'confirmation_users':len(rows),
        'warm_catalog_counts':{d:len(catalogs[d]) for d in DOMAINS},
        'warm_catalog_intersection_count':len(catalog_overlap),
        'raw_item_counts':{d:len(raw_items[d]) for d in DOMAINS},
        'raw_item_domain_intersection_count':len(raw_overlap),
        'training_events':train_count,'training_users':len(train_union),
        'training_users_by_domain':{d:len(train_users[d]) for d in DOMAINS},
        'users_with_training_events_in_both_domains':len(train_bridges),
        'training_max_timestamp':max_time,'request_violations':dict(violations),
        'prior_bank_identities_beyond_v5_v6_and_v7_pool':len(extra),
        'extra_historical_identity_sources':sources,
        'input_sha256':{'requests.jsonl':sha(fixture/'requests.jsonl'),
            'selection.json':sha(fixture/'selection.json'),'labels.json':sha(fixture/'labels.json'),
            'training_events':train_hash,**raw_hashes},
        'code_sha256':sha(__file__),'quality_results_read':False,'new_llm_calls':0}
    with output.open('x') as stream:json.dump(report,stream,ensure_ascii=False,indent=2);stream.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k not in ('input_sha256','code_sha256')},indent=2))
    if not all(checks.values()):raise SystemExit(1)


if __name__=='__main__':main()
