#!/usr/bin/env python3
"""Independent cohort checks without reading model outcomes."""
import json,hashlib,sys,random
from pathlib import Path
from collections import Counter,defaultdict
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from personal_rec.run import digest
def read(p):return json.loads(Path(p).read_text())
def main():
    p=ROOT/'runs/verification_v5/prepared'
    assert (p/'DONE.json').exists()
    m=read(p/'manifest.json');protocol=read(p/'protocol.json');done=read(p/'DONE.json')
    qs=read(p/'requests.json');train=read(p/'train_events.json');bank=set(read(p/'heldout_users.json'))
    first=read(p/'catalog_first_seen.json');items=read(p/'items.json');catalog=read(p/'catalog.json')
    assert done['manifest_sha256']==digest(m) and done['protocol_sha256']==digest(protocol)
    for k,v in [('requests',qs),('train',train),('items',items),('catalog',catalog)]:assert m[k+'_sha256']==digest(v)
    cutoff=protocol['cutoff'];seed=protocol['seed'];domains=('Industrial_and_Scientific','Office_Products')
    key=lambda u,purpose:digest([seed,purpose,u])
    assert len(qs)==len({q['user_id'] for q in qs})==800
    assert not bank&{e['user_id'] for e in train}
    assert all(e['timestamp']<cutoff for e in train)
    expected_first={};warm_domain=defaultdict(set)
    for e in train:
        expected_first[e['item_id']]=min(expected_first.get(e['item_id'],e['timestamp']),e['timestamp'])
        warm_domain[e['domain']].add(e['item_id'])
    assert first==expected_first and catalog==sorted(first)
    native={};histories=defaultdict(list);source_hashes={};raw_counts={};source_train=Counter()
    for domain in domains:
        path=ROOT.parent/'llm4rec-bias-Integrated/data/processed/amazon23'/domain/'interactions.jsonl'
        source_hashes[domain]=hashlib.sha256(path.read_bytes()).hexdigest()
        assert source_hashes[domain]==m['input_sha256'][domain]
        unique={};raw_counts[domain]=0
        for line in path.open():
            e=json.loads(line);k=(e['user_id'],e['item_id'],e['timestamp']);raw_counts[domain]+=1
            unique[k]=max(unique.get(k,-1),e['rating'])
        native[domain]={k[0] for k in unique}
        for (u,i,t),rating in unique.items():
            e=dict(user_id=u,item_id=i,timestamp=t,rating=rating,domain=domain,source='Amazon23/'+domain)
            if u in bank:histories[u,domain].append(e)
            elif t<cutoff:source_train[digest(e)]+=1
        del unique
    assert source_train==Counter(digest(e) for e in train)
    shared=native[domains[0]]&native[domains[1]]
    assert bank=={u for u in shared if int(key(u,'bank'),16)%100<40}
    eligible=defaultdict(list);skips=Counter();selected={q['user_id']:q for q in qs};checked=set()
    for q in qs:
        u=q['user_id'];d=q['target_domain'];t=q['target_timestamp']
        assert u in bank and d==domains[int(key(u,'domain'),16)%2]
        prefix=sorted([e for e in histories[u,d] if e['timestamp']<t],key=lambda e:(e['timestamp'],e['item_id']))
        target=[e for e in histories[u,d] if e['timestamp']==t]
        assert prefix==q['history'] and len(target)==1 and target[0]['item_id']==q['target_id']
        other=domains[1-domains.index(d)]
        source=sorted([e for e in histories[u,other] if e['timestamp']<t],key=lambda e:(e['timestamp'],e['item_id']))
        assert source==q['source_history']
        seen={e['item_id'] for e in prefix}
        available=sorted(warm_domain[d]-seen-{q['target_id']})
        pool=[q['target_id']]+random.Random(int(key(u,'negative-pool'),16)).sample(available,49)
        random.Random(int(key(u,'pool-order'),16)).shuffle(pool)
        assert pool==q['candidates'] and len(set(pool))==50 and not set(pool)&seen
        assert all(first[i]<cutoff<=t for i in pool)
        assert q['target_history_length']==len(prefix) and q['source_history_length']==len(source)
    for u in sorted(bank):
        d=domains[int(key(u,'domain'),16)%2];groups=defaultdict(list)
        for e in histories[u,d]:groups[e['timestamp']].append(e)
        prefix=[];seen=set()
        for t,g in sorted(groups.items()):
            g.sort(key=lambda e:e['item_id'])
            if t>=cutoff:
                if len(g)!=1:skips['tied_timestamp']+=1
                elif g[0]['item_id'] not in first:skips['cold_target']+=1
                elif g[0]['item_id'] in seen:skips['repeat_target']+=1
                elif not prefix or not any(e['item_id'] in first for e in prefix):skips['no_warm_prefix']+=1
                else:
                    eligible[d].append(u)
                    if u in selected:assert selected[u]['target_id']==g[0]['item_id'] and selected[u]['target_timestamp']==t
                    break
            prefix.extend(g);seen.update(e['item_id'] for e in g)
    expected=set()
    for d in domains:expected.update(sorted(eligible[d],key=lambda u:key(u,'selection'))[:protocol['per_domain']])
    assert expected==set(selected) and dict(skips)==m['skipped_candidate_events']
    old=read(ROOT/'runs/study/prepared/requests_all.json')
    overlap=set(selected)&{q['user_id'] for q in old};assert not overlap
    result={'status':'passed','scope':'Independent raw-data reconstruction without model outcomes','requests':len(qs),'native_user_overlap_old_amazon14':len(overlap),'shared_users':len(shared),'heldout_bank':len(bank),'training_events':len(train),'training_users':len({e['user_id'] for e in train}),'candidate_items_checked':len(qs)*50,'source_prefix_available':sum(bool(q['source_history']) for q in qs),'history_bins':dict(Counter('1-4' if len(q['history'])<=4 else '5+' for q in qs)),'source_rows':raw_counts,'source_sha256':source_hashes,'first_eligible_target_skips':dict(skips),'eligible_by_domain':{d:len(eligible[d]) for d in domains},'manifest_sha256':digest(m),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'limitations':protocol['limitations']+['Native IDs across anonymous dataset versions do not establish physical-person nonoverlap.']}
    output=ROOT/'reports/verification_v5/cohort_audit.json';output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
