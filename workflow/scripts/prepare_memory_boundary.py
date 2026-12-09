#!/usr/bin/env python3
"""Freeze the next untouched Amazon23 heldout users for memory-boundary tests."""
import argparse, hashlib, json, random, sys, time
from collections import defaultdict, Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DOMAINS = ('Industrial_and_Scientific', 'Office_Products')
CUTOFF = 1609459200
SEED = 'verification-v5-20261106'

def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

def key(user, purpose):
    return digest([SEED, purpose, user])

def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data', default='../llm4rec-bias-Integrated/data/processed/amazon23')
    p.add_argument('--output', default='runs/memory_boundary_v6/prepared')
    p.add_argument('--previous', default='runs/verification_v5/prepared')
    p.add_argument('--per-domain', type=int, default=400)
    a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True, exist_ok=True)
    previous=Path(a.previous)
    previous_users={q['user_id'] for q in json.loads((previous/'requests.json').read_text())}
    if (out/'manifest.json').exists(): raise FileExistsError('Frozen prepared data already exists')
    protocol={'version':'memory-boundary-v6', 'created_unix':time.time(), 'dataset':'Amazon Reviews 2023',
      'cutoff_utc':'2021-01-01T00:00:00Z','cutoff':CUTOFF,'seed':SEED,
      'scope':'Independent same-platform two-domain cohort for personal-memory and backend attribution; pretrained backends; no v5 users reused.',
      'heldout_rule':'shared native users with SHA256(seed,bank,user) mod 100 < 40; entire bank excluded from training',
      'domain_assignment':'SHA256(seed,domain,user) mod 2; domain assignment precedes eligibility and outcomes',
      'selection':'Exclude v5 selected native users; next400 per assigned domain in original v5 SHA256(seed,selection,user) order; one request per user',
      'target':'first eligible post-cutoff singleton positive warm unseen item event with >=1 target-domain prefix event and >=1 warm target prefix event; earlier ineligible events remain in strict prefix',
      'candidates':'target plus49 seeded uniform warm target-domain unseen items; original v5 seed; backend attribution on original50 with full-catalog sensitivity',
      'backends':'Reuse frozen v5 SVD32, SASRec checkpoint, and content TF-IDF/LSA64; no fitting or model selection.',
      'offline_conditions':'CF/content last1,last3,all target histories x source weight0,.1,1; domain-average states combined as target_state+weight*source_state; empty and length-matched donor history; SAS/popularity target-only.',
      'donor_rule':'Same target domain, different heldout user, recipient-hash rotation of donor hash order. Prefer first donor with enough strict pre-query events, then most recent matching count. If none long enough, longest available with unmatched flag. No target-based filtering.',
      'limitations':['Processed data is rating>=4 and full-period 5-core filtered; selection bias is retained and disclosed.', 'Metadata is untimed; text uses title/category/brand, never average rating or future popularity.', 'Shared-user membership uses full period; pre-query source history is separately measured.', 'Injected target/sample50 measures conditional ranking, not retrieval effectiveness.'],
      'per_domain':a.per_domain,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    write(out/'protocol.json',protocol)
    all_events=[]; by_user_domain=defaultdict(list); users={}; dup_counts={}; input_hashes={}
    for domain in DOMAINS:
        path=Path(a.data)/domain/'interactions.jsonl'; input_hashes[domain]=hashlib.sha256(path.read_bytes()).hexdigest()
        unique={}
        with path.open() as f:
            for line in f:
                v=json.loads(line); event={k:v[k] for k in ('user_id','item_id','timestamp','rating')}
                event.update(domain=domain,source='Amazon23/'+domain)
                ek=(event['user_id'],event['item_id'],event['timestamp'])
                if ek not in unique or event['rating']>unique[ek]['rating']: unique[ek]=event
        events=sorted(unique.values(),key=lambda e:(e['user_id'],e['timestamp'],e['item_id']))
        users[domain]={e['user_id'] for e in events}; dup_counts[domain]=len(events)
        for e in events: by_user_domain[e['user_id'],domain].append(e)
        all_events.extend(events)
        print('Loaded',domain,len(events),flush=True)
    shared=set.intersection(*(users[d] for d in DOMAINS))
    bank={u for u in shared if int(key(u,'bank'),16)%100<40}
    train=[e for e in all_events if e['timestamp']<CUTOFF and e['user_id'] not in bank]
    warm={e['item_id'] for e in train}; first={}
    for e in train: first[e['item_id']]=min(first.get(e['item_id'],e['timestamp']),e['timestamp'])
    warm_domain={d:sorted({e['item_id'] for e in train if e['domain']==d}) for d in DOMAINS}
    eligible=defaultdict(list); skipped=Counter()
    for u in sorted(bank):
        domain=DOMAINS[int(key(u,'domain'),16)%2]; events=by_user_domain[u,domain]
        by_time=defaultdict(list)
        for e in events: by_time[e['timestamp']].append(e)
        prefix=[]; seen=set()
        for timestamp, group in sorted(by_time.items()):
            if timestamp>=CUTOFF:
                if len(group)!=1: skipped['tied_timestamp']+=1
                elif group[0]['item_id'] not in warm: skipped['cold_target']+=1
                elif group[0]['item_id'] in seen: skipped['repeat_target']+=1
                elif not prefix or not any(e['item_id'] in warm for e in prefix): skipped['no_warm_prefix']+=1
                else:
                    target=group[0]; other=DOMAINS[1-DOMAINS.index(domain)]
                    source=[e for e in by_user_domain[u,other] if e['timestamp']<timestamp]
                    available=[i for i in warm_domain[domain] if i not in seen and i!=target['item_id']]
                    candidates=[target['item_id']]+random.Random(int(key(u,'negative-pool'),16)).sample(available,49)
                    random.Random(int(key(u,'pool-order'),16)).shuffle(candidates)
                    rid='v6-'+key(u,'request')[:20]
                    q=dict(id=rid,pair_id=rid,user_id=u,target_domain=domain,target_timestamp=timestamp,target_id=target['item_id'],target_rating=target['rating'],history=list(prefix),source_history=source,candidates=candidates,setting='target_only',cohort_split='confirmation',target_history_length=len(prefix),source_history_length=len(source),warm_history_length=sum(e['item_id'] in warm for e in prefix),request='Recommend 10 '+domain.replace('_',' ').lower()+' items for me, ranked from most to least relevant.')
                    eligible[domain].append(q); break
            prefix.extend(group); seen.update(e['item_id'] for e in group)
    chosen=[]
    for domain in DOMAINS:
        pool=sorted((q for q in eligible[domain] if q['user_id'] not in previous_users),key=lambda q:key(q['user_id'],'selection'))
        if len(pool)<a.per_domain: raise ValueError(('Insufficient eligible frozen bank/domain',domain,len(pool)))
        chosen.extend(pool[:a.per_domain])
    assert not previous_users.intersection(q['user_id'] for q in chosen)
    donor_order={d:sorted(bank,key=lambda u:key(u,'v6-donor-'+d)) for d in DOMAINS}
    for q in chosen:
        order=donor_order[q['target_domain']]
        offset=int(key(q['user_id'],'v6-donor-offset'),16)%len(order)
        longest=[]; longest_user=None
        for u in order[offset:]+order[:offset]:
            if u==q['user_id']: continue
            hist=[e for e in by_user_domain[u,q['target_domain']] if e['timestamp']<q['target_timestamp']]
            if len(hist)>len(longest): longest=hist; longest_user=u
            if len(hist)>=len(q['history']):
                q['donor_history']=hist[-len(q['history']):]
                q['donor_user_id']=u
                break
        else:
            assert longest
            q['donor_history']=longest; q['donor_user_id']=longest_user
        q['donor_length_matched']=len(q['donor_history'])==len(q['history'])
        assert all(e['user_id']==q['user_id'] for e in q['history']+q['source_history'])
        assert all(e['user_id']==q['donor_user_id'] and e['timestamp']<q['target_timestamp'] for e in q['donor_history'])
    chosen.sort(key=lambda q:q['id'])
    for j,q in enumerate(chosen): q['request_index']=j
    assert len({q['user_id'] for q in chosen})==2*a.per_domain
    assert not bank.intersection(e['user_id'] for e in train)
    for q in chosen:
        assert len(q['candidates'])==len(set(q['candidates']))==50
        assert all(e['timestamp']<q['target_timestamp'] for e in q['history']+q['source_history'])
        assert not set(q['candidates']).intersection(e['item_id'] for e in q['history'])
        assert all(first[i]<CUTOFF<=q['target_timestamp'] for i in q['candidates'])
    needed=warm | {e['item_id'] for q in chosen for e in q['history']+q['source_history']+q['donor_history']}
    items={}
    for domain in DOMAINS:
        path=Path(a.data)/domain/'item_meta.json'; input_hashes[domain+'/metadata']=hashlib.sha256(path.read_bytes()).hexdigest()
        metadata=json.loads(path.read_text())
        for i,m in metadata.items():
            if i in needed:
                items[i]={k:m.get(k,'') for k in ('title','categories','brand')}
                items[i].update(item_id=i,domain=domain,description='')
        del metadata
    assert needed<=set(items), sorted(needed-set(items))[:5]
    old_manifest=json.loads((previous/'manifest.json').read_text())
    assert digest(train)==old_manifest['train_sha256']
    assert sorted(bank)==json.loads((previous/'heldout_users.json').read_text())
    assert sorted(warm)==json.loads((previous/'catalog.json').read_text())
    import os
    (out/'train_events.json').symlink_to(os.path.relpath(previous/'train_events.json',out))
    write(out/'requests.json',chosen); write(out/'items.json',items)
    write(out/'catalog.json',sorted(warm)); write(out/'catalog_first_seen.json',first); write(out/'heldout_users.json',sorted(bank))
    manifest={'protocol':protocol,'input_sha256':input_hashes,'shared_users':len(shared),'heldout_users':sorted(bank),'heldout_bank_count':len(bank),'eligible_counts':{d:len(eligible[d]) for d in DOMAINS},'requests':len(chosen),'distinct_users':len({q['user_id'] for q in chosen}),'train_events':len(train),'train_users':len({e['user_id'] for e in train}),'warm_items':len(warm),'warm_items_by_domain':{d:len(v) for d,v in warm_domain.items()},'max_train_timestamp':max(e['timestamp'] for e in train),'source_prefix_available':sum(bool(q['source_history']) for q in chosen),'history_counts':dict(Counter('1-4' if len(q['history'])<=4 else '5+' for q in chosen)),'skipped_candidate_events':dict(skipped),'requests_sha256':digest(chosen),'train_sha256':digest(train),'items_sha256':digest(items),'catalog_sha256':digest(sorted(warm))}
    manifest.update(v5_user_overlap=0,training_unchanged=True,donor_length_matched=sum(q['donor_length_matched'] for q in chosen),distinct_donors=len({q['donor_user_id'] for q in chosen}),donor_target_overlap_requests=sum(q['target_id'] in {e['item_id'] for e in q['donor_history']} for q in chosen))
    write(out/'manifest.json',manifest)
    write(out/'DONE.json',{'requests':len(chosen),'protocol_sha256':digest(protocol),'manifest_sha256':digest(manifest)})
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('heldout_users','protocol')},indent=2),flush=True)

if __name__=='__main__': main()
