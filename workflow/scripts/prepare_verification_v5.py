#!/usr/bin/env python3
"""Freeze untouched Amazon23 users and chronological data before model outcomes."""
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
    p.add_argument('--output', default='runs/verification_v5/prepared')
    p.add_argument('--per-domain', type=int, default=400)
    a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True, exist_ok=True)
    if (out/'manifest.json').exists(): raise FileExistsError('Frozen prepared data already exists')
    protocol={'version':'verification-v5', 'created_unix':time.time(), 'dataset':'Amazon Reviews 2023',
      'cutoff_utc':'2021-01-01T00:00:00Z','cutoff':CUTOFF,'seed':SEED,
      'scope':'New same-platform two-domain shared-native-user cohort; target-only candidate-interface validation. No personal text summary and no cross-domain transfer claim.',
      'heldout_rule':'shared native users with SHA256(seed,bank,user) mod 100 < 40; entire bank excluded from training',
      'domain_assignment':'SHA256(seed,domain,user) mod 2; domain assignment precedes eligibility and outcomes',
      'selection':'400 users per assigned domain by SHA256(seed,selection,user); one request per user',
      'target':'first eligible post-cutoff singleton positive warm unseen item event with >=1 target-domain prefix event and >=1 warm target prefix event; earlier ineligible events remain in strict prefix',
      'candidates':'target plus 49 seeded uniform warm target-domain items unseen in all strict target prefix; fixed per query; CF top20 defines every reader shortlist',
      'primary_reader':'Qwen2.5-7B-Instruct','secondary_reader':'Vicuna-7b-v1.5-16k (existing separate Llama family)',
      'primary_cells':'AA/AB/BA/BB order/score sources (A=SVD32,B=SASRec) crossed with aligned and permutations seeds 1701,1702,1703',
      'primary_tests':['AB aligned minus mean(permuted seeds), NDCG@10', '[(AB+BA-AA-BB)/2] aligned minus mean(permuted seeds), NDCG@10'],
      'multiplicity':'two-sided user paired sign-flip tests, Holm(2), alpha .05; user paired bootstrap 95% CI; user mean across permutations first',
      'secondary':'Recall@10, per-domain/history strata, fullcatalog backends, visible20 cheap rankers/RRF(k60), Vicuna AB aligned vs 3-permutation mean; descriptive/exploratory, not primary claim substitution',
      'training':'SVD32 seed2026; SAS64,2layers,2heads,maxlen50,dropout.2,batch512,10epoch cap,patience2,train-user internal temporal validation and refit; all strict-time windows',
      'limitations':['Processed data is rating>=4 and full-period 5-core filtered; selection bias is retained and disclosed.', 'Metadata is untimed; text uses title/category/brand, never average rating or future popularity.', 'Shared-user membership uses full period; pre-query source history is separately measured.', 'Artificial metadata derangement is a controlled intervention; injected target/sample50 measures conditional ranking, not retrieval effectiveness.'],
      'power_planning':'Old64 paired SD .19172: roughly389 users for delta .03,80% power,two-sided alpha .025; n800 improves H1 precision. H2 power separately estimated from old64; no guarantee.',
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
                    rid='v5-'+key(u,'request')[:20]
                    q=dict(id=rid,pair_id=rid,user_id=u,target_domain=domain,target_timestamp=timestamp,target_id=target['item_id'],target_rating=target['rating'],history=list(prefix),source_history=source,candidates=candidates,setting='target_only',cohort_split='confirmation',target_history_length=len(prefix),source_history_length=len(source),warm_history_length=sum(e['item_id'] in warm for e in prefix),request='Recommend 10 '+domain.replace('_',' ').lower()+' items for me, ranked from most to least relevant.')
                    eligible[domain].append(q); break
            prefix.extend(group); seen.update(e['item_id'] for e in group)
    chosen=[]
    for domain in DOMAINS:
        pool=sorted(eligible[domain],key=lambda q:key(q['user_id'],'selection'))
        if len(pool)<a.per_domain: raise ValueError(('Insufficient eligible frozen bank/domain',domain,len(pool)))
        chosen.extend(pool[:a.per_domain])
    chosen.sort(key=lambda q:q['id'])
    for j,q in enumerate(chosen): q['request_index']=j
    assert len({q['user_id'] for q in chosen})==2*a.per_domain
    assert not bank.intersection(e['user_id'] for e in train)
    for q in chosen:
        assert len(q['candidates'])==len(set(q['candidates']))==50
        assert all(e['timestamp']<q['target_timestamp'] for e in q['history']+q['source_history'])
        assert not set(q['candidates']).intersection(e['item_id'] for e in q['history'])
        assert all(first[i]<CUTOFF<=q['target_timestamp'] for i in q['candidates'])
    needed=warm | {e['item_id'] for q in chosen for e in q['history']+q['source_history']}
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
    write(out/'train_events.json',train); write(out/'requests.json',chosen); write(out/'items.json',items)
    write(out/'catalog.json',sorted(warm)); write(out/'catalog_first_seen.json',first); write(out/'heldout_users.json',sorted(bank))
    manifest={'protocol':protocol,'input_sha256':input_hashes,'shared_users':len(shared),'heldout_users':sorted(bank),'heldout_bank_count':len(bank),'eligible_counts':{d:len(eligible[d]) for d in DOMAINS},'requests':len(chosen),'distinct_users':len({q['user_id'] for q in chosen}),'train_events':len(train),'train_users':len({e['user_id'] for e in train}),'warm_items':len(warm),'warm_items_by_domain':{d:len(v) for d,v in warm_domain.items()},'max_train_timestamp':max(e['timestamp'] for e in train),'source_prefix_available':sum(bool(q['source_history']) for q in chosen),'history_counts':dict(Counter('1-4' if len(q['history'])<=4 else '5+' for q in chosen)),'skipped_candidate_events':dict(skipped),'requests_sha256':digest(chosen),'train_sha256':digest(train),'items_sha256':digest(items),'catalog_sha256':digest(sorted(warm))}
    write(out/'manifest.json',manifest)
    write(out/'DONE.json',{'requests':len(chosen),'protocol_sha256':digest(protocol),'manifest_sha256':digest(manifest)})
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('heldout_users','protocol')},indent=2),flush=True)

if __name__=='__main__': main()
