#!/usr/bin/env python3
"""Separate raw-data/cohort and frozen-model rank audit of the ML100k pilot."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,hashlib,itertools,json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.cf import RankingTool

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='reports/discovery_v3/movielens100k');args=p.parse_args()
    out=Path(args.output);read=lambda p:json.loads(p.read_text())
    pr=read(out/'protocol.json');qs=read(out/'requests.json');events=read(out/'train_events.json');ids=read(out/'catalog.json');index={x:i for i,x in enumerate(ids)}
    checks=0
    def check(ok,message):
        nonlocal checks
        assert ok,message
        checks+=1
    sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    check(sha('scripts/discover_movielens_freshness.py')==pr['code_sha256'],'frozen code')
    for f,s in pr['prepared_sha256'].items():check(sha(out/f)==s,'prepared source')
    raw=Path('../llm4rec-bias-Integrated/data/raw/movielens')
    for f,s in pr['source_sha256'].items():check(sha(raw/f)==s,'raw source')
    by=defaultdict(list);rawrows=[]
    for line in (raw/'u.data').read_text().splitlines():
        u,i,r,t=line.split();e=(u,'Movies|'+i,float(r),int(t));by[u].append(e);rawrows.append(e)
    held={u for u in by if int(hashlib.sha256(f'ml100k-freshness-external-v1|20261106|{u}'.encode()).hexdigest()[:16],16)%5==0}
    check(held==set(pr['heldout_users']),'heldout hash')
    expected={(u,i,r,t) for u,i,r,t in rawrows if u not in held and t<pr['cutoff_timestamp']}
    actual={(e['user_id'],e['item_id'],e['rating'],e['timestamp']) for e in events}
    check(expected==actual and len(expected)==len(events),'exact training set')
    check(sorted({e[1] for e in expected})==ids,'train-only vocabulary')
    eligible={}
    for u in held:
        hist=[]
        for t,g in itertools.groupby(sorted(by[u],key=lambda e:(e[3],e[1])),key=lambda e:e[3]):
            current=list(g)
            if t>=pr['cutoff_timestamp'] and len(current)==1 and len(hist)>=5 and current[0][1] in index and current[0][1] not in {e[1] for e in hist}:
                eligible[u]=(current[0],hist.copy());break
            hist.extend(current)
    check(set(eligible)=={q['user_id'] for q in qs} and len(eligible)==len(qs),'all eligible users included exactly once')
    histories={s:[] for s in ['all','latest3','earliest3','stale1']}
    for q in qs:
        target,hist=eligible[q['user_id']];h=q['history'];actual=[(e['user_id'],e['item_id'],e['rating'],e['timestamp']) for e in h]
        check(hist==actual and q['target_id']==target[1] and q['target_timestamp']==target[3],'first eligible target and exact strict prefix')
        check(len(q['candidates'])==len(set(q['candidates']))==50 and q['target_id'] in q['candidates'],'candidate uniqueness')
        check(set(q['candidates'])<=set(ids) and not set(q['candidates'])&{e[1] for e in hist},'warm unseen candidates')
        last=sorted(e['timestamp'] for e in h)[-min(3,len(h))];first=sorted(e['timestamp'] for e in h)[min(2,len(h)-1)];newest=max(e['timestamp'] for e in h)
        for s,es in {'all':h,'latest3':[e for e in h if e['timestamp']>=last],'earliest3':[e for e in h if e['timestamp']<=first],'stale1':[e for e in h if e['timestamp']<newest]}.items():histories[s].append(es)
    check_scores(out,pr,qs,ids,index,histories,check)
    result=dict(status='passed',assertions=checks,users=len(qs),scope='Raw hashes; exact heldout/train/query reconstruction; candidate exclusions; independently reconstructed timestamp windows; CPU frozen-model scores and every full/sample rank; summary means and Holm.',limitations='Does not independently re-fit models; metadata has no historical snapshots; bootstrap coverage is not a powered replication guarantee.')
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

def check_scores(out,pr,qs,ids,index,histories,check):
    tools={b:RankingTool.load(out/(b+'.npz')) for b in ['cf','content']}
    sys.path.insert(0,str(Path('../llm4rec-bias-Integrated/src').resolve()))
    from llm4rec.cf.sasrec import SASRec,encode_sequences
    torch.set_num_threads(2)
    saved=torch.load(out/'sasrec.pt',map_location='cpu',weights_only=True)
    model=SASRec(len(ids),**saved['config']).eval();model.load_state_dict(saved['state_dict'])
    sas={};i1={x:i+1 for i,x in enumerate(ids)}
    with torch.no_grad():
        for s,hs in histories.items():
            seq,length=encode_sequences([[e['item_id'] for e in h] for h in hs],i1,max_len=50,device='cpu')
            values=model.forward_eval(seq,length)[:,1:].numpy();values[length.numpy()==0]=0.;sas[s]=values
    tensor=np.load(out/'metric_tensor.npz');metrics=tensor['metrics'];names=tensor['conditions'].tolist()
    scoresfile=np.load(out/'sampled_scores.npz');sample=scoresfile['scores'];candidates=scoresfile['candidate_ids'].tolist()
    raw=json.loads((out/'ranks.json').read_text());ri={(r['condition'],r['pair_id'],r['pool']):r for r in raw}
    check(len(raw)==len(names)*len(qs)*2,'complete raw grid');check(names==[c['name'] for c in pr['cells']],'all cells')
    maxerror=0.
    for qi,q in enumerate(qs):
        check(candidates[qi]==q['candidates'],'candidate order')
        seen={e['item_id'] for e in q['history']};pools={'full_catalog':[i for i,item in enumerate(ids) if item not in seen],'sampled50':[index[x] for x in q['candidates']]}
        for c,cell in enumerate(pr['cells']):
            b,s,f=cell['backend'],cell['state'],cell['feedback']
            if b=='sasrec':values=sas[s][qi]
            else:
                tool=tools[b];vec=np.zeros(tool.embeddings.shape[1],np.float32)
                for e in histories[s][qi]:
                    if e['item_id'] in index:
                        weight=e['rating']/5 if f=='rating' else (1 if f=='ignore' else (e['rating']-3)/2)
                        vec+=(tool.embeddings[index[e['item_id']]]*e['rating']/5 if f=='rating' else tool.embeddings[index[e['item_id']]]*weight)
                if f=='rating':vec=vec/max(1,len(histories[s][qi]))*len(histories[s][qi])
                values=tool.embeddings@vec
            error=float(np.max(np.abs(sample[c,qi]-values[pools['sampled50']])));maxerror=max(maxerror,error)
            check(np.allclose(sample[c,qi],values[pools['sampled50']],atol=2e-5,rtol=1e-5),'CPU model scores')
            for p,poolname in enumerate(['full_catalog','sampled50']):
                pool=pools[poolname];order=sorted(pool,key=lambda i:(-float(values[i]),ids[i]));rank=order.index(index[q['target_id']])+1
                r=ri[cell['name'],q['pair_id'],poolname];check(rank==r['target_rank'],'independent target rank')
                check([ids[i] for i in order[:20]]==r['top20'],f'independent top20 {qi} {cell["name"]} {poolname} error={error}; rebuilt={[ids[i] for i in order[:20]]}; saved={r["top20"]}')
                m=[1/np.log2(rank+1) if rank<=10 else 0.,float(rank<=10),float(rank<=20),float(rank<=50)]
                check(np.allclose(metrics[c,qi,p],m,rtol=0,atol=1e-14),'rank metric tensor')
    ci={n:i for i,n in enumerate(names)}
    for r in json.loads((out/'summary.json').read_text()):
        if r['group']=='all':
            p=int(r['pool']=='sampled50')
            for j,f in enumerate(['ndcg_at_10','recall_at_10']):check(abs(metrics[ci[r['condition']],:,p,j].mean()-r[f])<1e-12,'summary mean')
    cons=json.loads((out/'contrasts.json').read_text())
    for pool in ['full_catalog','sampled50']:
        family=[];p=int(pool=='sampled50')
        for r in cons:
            if r['group']=='all' and r['pool']==pool:
                for j,f in enumerate(['ndcg_at_10','recall_at_10']):
                    check(abs((metrics[ci[r['left']],:,p,j]-metrics[ci[r['right']],:,p,j]).mean()-r[f+'_delta'])<1e-12,'paired mean')
                    family.append((r,f,r[f+'_p_unadjusted']))
        maximum=0.
        for i,(r,f,pval) in enumerate(sorted(family,key=lambda x:x[2])):
            maximum=max(maximum,min(1.,pval*(len(family)-i)));check(r[f+'_p_holm12']==maximum,'Holm12')
    print('maximum_cpu_score_error',maxerror,flush=True)

if __name__=='__main__':main()
