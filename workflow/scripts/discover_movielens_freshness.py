#!/usr/bin/env python3
"""Frozen external ML100k freshness pilot; prepare before fitting any model."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,csv,hashlib,itertools,json,math,sys,time
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.cf import fit_cf,fit_content
from discover_backend_patterns import dump,read,sha,history_window,state,ranks,metric
from discover_freshness_controls import earliest

SEED=20261106
CUTOFF=883612800
STATES=['all','latest3','earliest3','stale1']

def stable(s):return int(hashlib.sha256(s.encode()).hexdigest()[:16],16)

def prepare(a,out):
    if (out/'protocol.json').exists():raise FileExistsError('Use fresh output.')
    raw=Path(a.raw);events=[];by=defaultdict(list)
    for line in (raw/'u.data').read_text().splitlines():
        u,i,r,t=line.split();e=dict(user_id=u,item_id='Movies|'+i,rating=float(r),timestamp=int(t),domain='Movies',source='movielens100k')
        events.append(e);by[u].append(e)
    held=sorted(u for u in by if stable(f'ml100k-freshness-external-v1|{SEED}|{u}')%5==0)
    train=[e for e in events if e['timestamp']<CUTOFF and e['user_id'] not in set(held)]
    ids=sorted({e['item_id'] for e in train});vocab=set(ids);queries=[];skips=defaultdict(int)
    for u in held:
        past=[];chosen=None
        for t,gg in itertools.groupby(sorted(by[u],key=lambda e:(e['timestamp'],e['item_id'])),key=lambda e:e['timestamp']):
            group=list(gg)
            if t>=CUTOFF:
                if len(group)!=1:skips['tied_timestamp_groups']+=1
                elif len(past)<5:skips['insufficient_prefix_groups']+=1
                elif group[0]['item_id'] not in vocab:skips['cold_target_groups']+=1
                elif group[0]['item_id'] in {e['item_id'] for e in past}:skips['repeated_target_groups']+=1
                else:chosen=(group[0],past.copy());break
            past.extend(group)
        if chosen is None:continue
        target,h=chosen;seen={e['item_id'] for e in h};neg=[i for i in ids if i not in seen and i!=target['item_id']]
        rng=np.random.default_rng(stable(f'ml100k-candidates|{SEED}|{u}|{target["timestamp"]}'))
        candidates=[target['item_id']]+rng.choice(neg,min(49,len(neg)),replace=False).tolist();rng.shuffle(candidates)
        queries.append(dict(pair_id='ml100k|'+u,user_id=u,target_id=target['item_id'],target_timestamp=target['timestamp'],target_rating=target['rating'],history=h,candidates=candidates))
    genres={int(line.split('|')[1]):line.split('|')[0] for line in (raw/'u.genre').read_text().splitlines() if '|' in line}
    metadata={}
    for line in (raw/'u.item').read_text(encoding='latin-1').splitlines():
        s=line.split('|');metadata['Movies|'+s[0]]=dict(title=s[1],categories=' '.join(genres.get(i,str(i)) for i,f in enumerate(s[5:]) if f=='1'),domain='Movies')
    cells=[dict(name=b+'_'+s+'_'+f,backend=b,state=s,feedback=f) for b in ['cf','content'] for s in STATES for f in ['rating','ignore','signed']]
    cells += [dict(name='sasrec_'+s,backend='sasrec',state=s,feedback='implicit') for s in STATES]
    comparisons=[dict(left=b+'_latest3'+suffix,right=b+'_'+s+suffix) for b,suffix in [('cf','_rating'),('content','_rating'),('sasrec','')] for s in ['earliest3','stale1']]
    pr=dict(registered_utc=datetime.now(timezone.utc).isoformat(),code_sha256=sha(__file__),seed=SEED,cutoff_utc='1998-01-01T00:00:00Z',cutoff_timestamp=CUTOFF,
        cutoff_reason='Calendar coverage only: Jan1 has more warm first-future targets than Dec1; no model outcomes inspected.',
        heldout_rule='sha256 ml100k-freshness-external-v1|20261106|user first16hex mod5 ==0; all heldout users entirely excluded from training.',
        query_rule='First eligible singleton timestamp >=cutoff with >=5 strictly earlier records, warm unseen target. May skip earlier tied/cold/short groups. Prefix may extend after global cutoff.',
        window_rule='Nominal latest/earliest3 retain all boundary timestamp ties; stale1 removes entire newest timestamp group. Pool excludes all actual prefix items.',
        cells=cells,comparisons=comparisons,primary_pool='full_catalog',diagnostic_pool='sampled50',primary_multiplicity='6 comparisons x2 metrics Holm12; sampled50 separate diagnostic Holm12.',
        bootstrap_draws=5000,training_users=len({e['user_id'] for e in train}),training_events=len(train),heldout_users=held,query_users=len(queries),catalog_size=len(ids),skipped_groups=dict(skips),
        sasrec=dict(hidden=64,blocks=2,heads=2,max_len=50,dropout=.2,max_epochs=20,patience=3,learning_rate=.001,batch_size=256,selection='Training-user internal final singleton validation. If fewer than20 validation targets, fixed9 epochs selected on previous Amazon development only.'),
        limitations=['External pilot selected from coverage, not a powered confirmation.','Target is next recorded rating, including low ratings; timestamp is rating logging time, not consumption.','Metadata release/genres untimed; no future ratings used.','SASRec uses deterministic item-ID order inside tied past batches; labels never invent ordering within a timestamp.'],
        source_sha256={f:sha(raw/f) for f in ['u.data','u.item','u.genre']})
    for name,obj in [('train_events.json',train),('requests.json',queries),('items.json',metadata),('catalog.json',ids)]:dump(out/name,obj)
    pr['prepared_sha256']={f:sha(out/f) for f in ['train_events.json','requests.json','items.json','catalog.json']}
    dump(out/'protocol.json',pr);print({k:pr[k] for k in ['training_users','training_events','query_users','catalog_size','skipped_groups']},flush=True)

def train_sas(a,out,pr,events,ids):
    import torch
    from train_mechanism_backend import seed_all,strict_windows,internal_partition,tensorize,train_epoch,validate
    sys.path.insert(0,str(Path(a.sibling_src).resolve()))
    from llm4rec.cf.sasrec import SASRec,encode_sequences
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    cfg={k:pr['sasrec'][k] for k in ['hidden','blocks','heads','max_len','dropout']}
    windows,ties=strict_windows(events,50);train,val=internal_partition(windows,SEED)
    index={item:i+1 for i,item in enumerate(ids)};domains={'Movies':np.arange(len(ids))}
    seed_all(SEED);model=SASRec(len(ids),**cfg).to(a.device)
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    tr=tensorize(train,index,encode_sequences,a.device,50)
    log=[];best=-1.;best_epoch=9;patience=0
    if len(val)>=20:
        va=tensorize(val,index,encode_sequences,a.device,50)
        for epoch in range(1,21):
            loss=train_epoch(model,tr,opt,256,SEED+epoch)
            metrics=validate(model,val,va,ids,index,domains,256)
            log.append(dict(epoch=epoch,loss=loss,validation=metrics));print(log[-1],flush=True)
            score=metrics['ndcg_at_10']
            if score>best+1e-12:best=score;best_epoch=epoch;patience=0
            else:patience+=1
            if patience>=3:break
        del va
    del model,opt,tr
    selection=dict(training_windows=len(windows),inner_train=len(train),inner_validation=len(val),tie_groups_excluded_as_targets=ties,
        selected_epochs=best_epoch,selection_log=log,fallback_fixed9=len(val)<20,training_events_sha256=sha(out/'train_events.json'))
    dump(out/'sasrec_selection.json',selection)
    seed_all(SEED);model=SASRec(len(ids),**cfg).to(a.device);opt=torch.optim.Adam(model.parameters(),lr=.001)
    all_data=tensorize(windows,index,encode_sequences,a.device,50)
    for epoch in range(1,best_epoch+1):print('refit',epoch,train_epoch(model,all_data,opt,256,SEED+epoch),flush=True)
    torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},config=cfg,item_ids=ids,selection=selection),out/'sasrec.pt')
    model.eval();return model,encode_sequences,index

def run(a,out):
    import torch
    start=time.perf_counter();pr=read(out/'protocol.json')
    assert sha(__file__)==pr['code_sha256']
    assert all(sha(out/f)==s for f,s in pr['prepared_sha256'].items())
    if (out/'manifest.json').exists():raise FileExistsError('Completed output exists.')
    events=read(out/'train_events.json');qs=read(out/'requests.json');ids=read(out/'catalog.json');metadata=read(out/'items.json')
    assert len(qs)>0 and not set(pr['heldout_users']) & {e['user_id'] for e in events}
    assert max(e['timestamp'] for e in events)<CUTOFF
    tools={'cf':fit_cf(events,32,SEED),'content':fit_content(ids,metadata,64,SEED)}
    for b,t in tools.items():assert t.item_ids==ids;t.save(out/(b+'.npz'))
    model,encode,index1=train_sas(a,out,pr,events,ids);index={x:i for i,x in enumerate(ids)}
    histories={s:[] for s in STATES};state_details=[]
    for q in qs:
        h=q['history'];assert all(e['timestamp']<q['target_timestamp'] for e in h)
        hs={'all':h,'latest3':history_window(h,'3'),'earliest3':earliest(h),'stale1':history_window(h,'all',1)}
        for s in STATES:histories[s].append(hs[s])
        known={s:[e['item_id'] for e in hs[s] if e['item_id'] in index] for s in STATES}
        state_details.append(dict(pair_id=q['pair_id'],history_length=len(h),known_counts={s:len(v) for s,v in known.items()},
            dropped_oov={s:len(hs[s])-len(known[s]) for s in STATES},
            equal_recent_early_length=len(known['latest3'])==len(known['earliest3']),disjoint_recent_early=not bool(set(known['latest3'])&set(known['earliest3']))))
    dump(out/'state_details.json',state_details)
    sas={}
    with torch.no_grad():
        for s in STATES:
            seq,length=encode([[e['item_id'] for e in h] for h in histories[s]],index1,max_len=50,device=a.device)
            v=model.forward_eval(seq,length)[:,1:].cpu().numpy();v[length.cpu().numpy()==0]=0.;sas[s]=v
    del model;torch.cuda.empty_cache()
    cells=pr['cells'];data=np.zeros((len(cells),len(qs),2,4));sample=np.zeros((len(cells),len(qs),50),dtype=np.float32);raw=[]
    for qi,q in enumerate(qs):
        seen={index[e['item_id']] for e in q['history'] if e['item_id'] in index}
        pools=[np.array([i for i in range(len(ids)) if i not in seen]),np.array([index[i] for i in q['candidates']])]
        assert len(pools[1])==50 and index[q['target_id']] not in seen
        for c,cell in enumerate(cells):
            b,s,f=cell['backend'],cell['state'],cell['feedback']
            values=sas[s][qi] if b=='sasrec' else tools[b].embeddings@state(tools[b],histories[s][qi],f)
            for pi,pool in enumerate(pools):
                order,rr=ranks(values,pool);rank=int(rr[index[q['target_id']]]);assert rank>0
                data[c,qi,pi]=metric(rank)
                if pi==1:sample[c,qi]=values[pool]
                raw.append(dict(condition=cell['name'],pair_id=q['pair_id'],user_id=q['user_id'],pool=['full_catalog','sampled50'][pi],target_rank=rank,pool_size=len(pool),top20=[ids[i] for i in order[:20]]))
    np.savez_compressed(out/'metric_tensor.npz',conditions=np.array([c['name'] for c in cells]),pair_ids=np.array([q['pair_id'] for q in qs]),metrics=data)
    np.savez_compressed(out/'sampled_scores.npz',conditions=np.array([c['name'] for c in cells]),pair_ids=np.array([q['pair_id'] for q in qs]),candidate_ids=np.array([q['candidates'] for q in qs]),scores=sample)
    dump(out/'ranks.json',raw);report(out,pr,qs,state_details,data)
    dump(out/'manifest.json',dict(status='completed_frozen_external_pilot',seconds=time.perf_counter()-start,targets=len(qs),cells=len(cells),llm_calls=0,protocol_sha256=sha(out/'protocol.json'),code_sha256=sha(__file__)))
    (out/'DONE').write_text('complete\n');print(read(out/'manifest.json'),flush=True)

def report(out,pr,qs,details,data):
    # One query/user: paired user bootstrap is the user-cluster bootstrap.
    ci={c['name']:i for i,c in enumerate(pr['cells'])};summary=[];contrasts=[];rng=np.random.default_rng(SEED)
    masks={'all':np.ones(len(qs),bool),'history5-19':np.array([len(q['history'])<20 for q in qs]),
        'history20+':np.array([len(q['history'])>=20 for q in qs]),
        'matched_disjoint':np.array([d['equal_recent_early_length'] and d['disjoint_recent_early'] for d in details]),
        'nonempty_stale':np.array([d['known_counts']['stale1']>0 for d in details])}
    fields=['ndcg_at_10','recall_at_10','coverage_at_20','coverage_at_50']
    for group,mask in masks.items():
        use=np.flatnonzero(mask)
        if len(use)==0:continue
        weights=rng.multinomial(len(use),np.full(len(use),1/len(use)),size=pr['bootstrap_draws'])/len(use)
        means=data[:,use].mean(1);boot=(weights@data[:,use].transpose(1,0,2,3).reshape(len(use),-1)).reshape(pr['bootstrap_draws'],len(ci),2,4)
        for name,i in ci.items():
            for p,pool in enumerate(['full_catalog','sampled50']):
                row=dict(condition=name,group=group,pool=pool,users=len(use))
                for j,f in enumerate(fields):row[f]=float(means[i,p,j]);row[f+'_ci95']=np.quantile(boot[:,i,p,j],[.025,.975]).tolist()
                summary.append(row)
        for comp in pr['comparisons']:
            l,r=ci[comp['left']],ci[comp['right']]
            for p,pool in enumerate(['full_catalog','sampled50']):
                row=dict(**comp,group=group,pool=pool,users=len(use))
                for j,f in enumerate(fields[:2]):
                    delta=data[l,use,p,j]-data[r,use,p,j];se=float(delta.std(ddof=1)/np.sqrt(len(use))) if len(use)>1 else 0.
                    row[f+'_delta']=float(means[l,p,j]-means[r,p,j]);row[f+'_ci95']=np.quantile(boot[:,l,p,j]-boot[:,r,p,j],[.025,.975]).tolist()
                    row[f+'_p_unadjusted']=math.erfc(abs(float(delta.mean()))/se/math.sqrt(2)) if se>0 else 1.
                contrasts.append(row)
    save_report(out,summary,contrasts,fields)

def save_report(out,summary,contrasts,fields):
    for pool in ['full_catalog','sampled50']:
        family=[(r,f,r[f+'_p_unadjusted']) for r in contrasts if r['group']=='all' and r['pool']==pool for f in fields[:2]]
        maximum=0.
        for rank,(r,f,p) in enumerate(sorted(family,key=lambda x:x[2])):
            maximum=max(maximum,min(1.,p*(len(family)-rank)));r[f+'_p_holm12']=maximum
    for name,rows in [('summary',summary),('contrasts',contrasts)]:
        dump(out/(name+'.json'),rows)
        keys=list(dict.fromkeys(k for r in rows for k in r))
        with (out/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['prepare','run'],required=True)
    p.add_argument('--output',default='reports/discovery_v3/movielens100k')
    p.add_argument('--raw',default='../llm4rec-bias-Integrated/data/raw/movielens')
    p.add_argument('--sibling-src',default='../llm4rec-bias-Integrated/src');p.add_argument('--device',default='cuda:0')
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if a.phase=='prepare':prepare(a,out)
    else:run(a,out)

if __name__=='__main__':main()
