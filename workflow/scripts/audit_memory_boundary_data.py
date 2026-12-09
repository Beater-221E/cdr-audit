#!/usr/bin/env python3
"""Independent data-only audit; never loads any recommendation outcomes."""
import argparse,hashlib,json,random
from pathlib import Path
from collections import Counter,defaultdict
def read(p):return json.loads(Path(p).read_text())
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def filehash(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',default='runs/memory_boundary_v6/prepared');p.add_argument('--previous',default='runs/verification_v5/prepared');p.add_argument('--data',default='../llm4rec-bias-Integrated/data/processed/amazon23');p.add_argument('--output',default='reports/memory_boundary_v6/independent_data_audit.json');a=p.parse_args()
    root,old=Path(a.prepared),Path(a.previous);qs=read(root/'requests.json');manifest=read(root/'manifest.json');oldm=read(old/'manifest.json');done=read(root/'DONE.json');protocol=read(root/'protocol.json')
    assert done['manifest_sha256']==digest(manifest) and done['protocol_sha256']==digest(protocol)
    assert digest(qs)==manifest['requests_sha256']
    assert len(qs)==len({q['id'] for q in qs})==len({q['user_id'] for q in qs})==800
    users={q['user_id'] for q in qs};oldusers={q['user_id'] for q in read(old/'requests.json')};assert not users&oldusers
    domains=('Industrial_and_Scientific','Office_Products');assert Counter(q['target_domain'] for q in qs)==dict.fromkeys(domains,400)
    bank=set(read(root/'heldout_users.json'));assert bank==set(read(old/'heldout_users.json')) and users<=bank
    cutoff=protocol['cutoff'];seed=protocol['seed'];key=lambda u,p:digest([seed,p,u])
    for u in bank:assert int(key(u,'bank'),16)%100<40
    assert filehash(root/'train_events.json')==filehash(old/'train_events.json')
    train=read(root/'train_events.json');assert digest(train)==manifest['train_sha256']==oldm['train_sha256']
    trainusers={e['user_id'] for e in train};assert not trainusers&bank and all(e['timestamp']<cutoff for e in train)
    warm=set(read(root/'catalog.json'));assert warm==set(e['item_id'] for e in train)==set(read(old/'catalog.json'))
    first={};warmdomain=defaultdict(set)
    for e in train:
        first[e['item_id']]=min(first.get(e['item_id'],e['timestamp']),e['timestamp']);warmdomain[e['domain']].add(e['item_id'])
    assert first==read(root/'catalog_first_seen.json')
    traincount=len(train);del train
    items=read(root/'items.json');assert digest(items)==manifest['items_sha256']
    assert all(set(v)=={'title','categories','brand','item_id','domain','description'} for v in items.values())
    raw=defaultdict(dict);counts={}
    for domain in domains:
        path=Path(a.data)/domain/'interactions.jsonl'
        assert filehash(path)==manifest['input_sha256'][domain]
        count=0
        with path.open() as f:
            for line in f:
                e=json.loads(line);count+=1
                if e['user_id'] not in bank:continue
                e={k:e[k] for k in ('user_id','item_id','timestamp','rating')};e.update(domain=domain,source='Amazon23/'+domain)
                ident=e['item_id'],e['timestamp'];bucket=raw[e['user_id'],domain]
                if ident not in bucket or e['rating']>bucket[ident]['rating']:bucket[ident]=e
        counts[domain]=count
    histories={k:sorted(v.values(),key=lambda e:(e['timestamp'],e['item_id'])) for k,v in raw.items()}
    eligible=defaultdict(list)
    for u in bank:
        d=domains[int(key(u,'domain'),16)%2];h=histories.get((u,d),[]);times=defaultdict(list)
        for e in h:times[e['timestamp']].append(e)
        seen=set();prefix=[]
        for t,events in sorted(times.items()):
            if t>=cutoff and len(events)==1 and events[0]['item_id'] in warm and events[0]['item_id'] not in seen and prefix and any(e['item_id'] in warm for e in prefix):
                eligible[d].append(u);break
            prefix.extend(events);seen.update(e['item_id'] for e in events)
    expected=set()
    for d in domains:expected.update(sorted((u for u in eligible[d] if u not in oldusers),key=lambda u:key(u,'selection'))[:400])
    assert expected==users,'Not the frozen next400/domain selection'
    checked_personal=checked_source=checked_donor=0
    for q in qs:
        u,d,t=q['user_id'],q['target_domain'],q['target_timestamp'];other=domains[1-domains.index(d)]
        assert d==domains[int(key(u,'domain'),16)%2]
        target_history=histories[u,d];source_history=histories[u,other]
        prefix=[e for e in target_history if e['timestamp']<t];source=[e for e in source_history if e['timestamp']<t]
        target=[e for e in target_history if e['timestamp']==t]
        assert q['history']==prefix and q['source_history']==source
        assert len(target)==1 and target[0]['item_id']==q['target_id'] and target[0]['rating']==q['target_rating']
        assert all(e['timestamp']<t and e['user_id']==u and e['rating']>=4 for e in prefix+source)
        assert len(prefix)==q['target_history_length'] and len(source)==q['source_history_length']
        pool=q['candidates'];seen={e['item_id'] for e in prefix}
        assert len(pool)==len(set(pool))==50 and pool.count(q['target_id'])==1
        assert not set(pool)&seen and set(pool)<=warmdomain[d] and all(items[i]['domain']==d for i in pool)
        assert all(first[i]<cutoff<=t for i in pool)
        available=sorted(warmdomain[d]-seen-{q['target_id']})
        reconstructed=[q['target_id']]+random.Random(int(key(u,'negative-pool'),16)).sample(available,49)
        random.Random(int(key(u,'pool-order'),16)).shuffle(reconstructed);assert reconstructed==pool
        donor=q['donor_user_id'];assert donor!=u and donor in bank
        dh=[e for e in histories[donor,d] if e['timestamp']<t]
        assert q['donor_history']==dh[-len(q['donor_history']):]
        assert all(e['timestamp']<t and e['user_id']==donor and e['domain']==d for e in q['donor_history'])
        assert q['donor_length_matched']==(len(q['donor_history'])==len(prefix))
        checked_personal+=len(prefix);checked_source+=len(source);checked_donor+=len(q['donor_history'])
    report=dict(status='passed',audit_scope='Independent data-only reconstruction; no recommendation outcomes read',requests=len(qs),distinct_users=len(users),v5_user_overlap=0,train_user_overlap=0,all_bank_excluded_from_training=True,train_events=traincount,train_sha256=manifest['train_sha256'],training_unchanged=True,raw_input_lines=counts,raw_reconstructed_eligible_by_domain={d:len(eligible[d]) for d in domains},next400_per_domain_selection_exact=True,all800_raw_target_and_prefix_reconstruction_exact=True,personal_events_checked=checked_personal,source_events_checked=checked_source,donor_events_checked=checked_donor,all800_candidates_seed_reconstruction_exact=True,source_prefix_available=sum(bool(q['source_history']) for q in qs),history_groups=dict(Counter('1-4' if len(q['history'])<=4 else '5+' for q in qs)),donor_length_matched=sum(q['donor_length_matched'] for q in qs),donor_target_overlap_requests=sum(q['target_id'] in {e['item_id'] for e in q['donor_history']} for q in qs),limitations=protocol['limitations'],code_sha256=filehash(__file__))
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()

