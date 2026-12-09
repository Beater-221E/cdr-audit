#!/usr/bin/env python3
"""Audit old-state reuse and independently rebuild five additional states."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.cf import RankingTool

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='reports/discovery_v3/backend/freshness_controls');args=p.parse_args()
    out=Path(args.output);parent=out.parent;src=Path('runs/study/prepared');read=lambda p:json.loads(p.read_text())
    pr=read(out/'registered_controls.json');sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();checks=0
    def check(ok,msg):
        nonlocal checks
        assert ok,msg
        checks+=1
    check(sha('scripts/discover_freshness_controls.py')==pr['code_sha256'],'frozen code')
    check(sha(parent/'metric_tensor.npz')==pr['source_metric_sha256'],'source metrics')
    check(sha(parent/'manifest.json')==pr['source_manifest_sha256'],'source manifest')
    qs=sorted([q for q in read(src/'requests_all.json') if q['setting']=='target_only'],key=lambda q:q['pair_id'])
    saved=np.load(out/'metric_tensor.npz');data=saved['metrics'];names=saved['conditions'].tolist();ci={n:i for i,n in enumerate(names)}
    scoresfile=np.load(out/'sampled_candidate_scores.npz');sample=scoresfile['scores'];candidate_ids=scoresfile['candidate_ids'].tolist()
    check(saved['pair_ids'].tolist()==[q['pair_id'] for q in qs],'new pair order')
    old=np.load(parent/'metric_tensor.npz');oldm=old['metrics'];oi={n:i for i,n in enumerate(old['conditions'].tolist())}
    check(old['pair_ids'].tolist()==saved['pair_ids'].tolist(),'reuse pair order')
    reuse={'cf_all':'cf_recentall_rating','cf_latest3':'cf_recent3_rating','cf_stale1':'cf_stale1_timestamp_groups','content_all':'content_source_a0','sasrec_all':'sasrec_target_only_recentall','sasrec_latest3':'sasrec_target_only_recent3','sasrec_stale1':'sasrec_stale1_timestamp_groups'}
    for n,o in reuse.items():check(np.array_equal(data[ci[n]],oldm[oi[o]]),'reused metrics unchanged')
    tools={b:RankingTool.load(src/(b+'.npz')) for b in ['cf','content']};ids=tools['cf'].item_ids;index={x:i for i,x in enumerate(ids)};metadata=read(src/'items.json')
    hs={s:[] for s in ['earliest3','latest3','stale1']}
    for qi,q in enumerate(qs):
        h=sorted(q['history'],key=lambda e:(e['timestamp'],e['item_id']));check(all(e['timestamp']<q['target_timestamp'] for e in h),'strict prefix')
        check(candidate_ids[qi]==q['candidates'],'candidate order');check(bool(h),'nonempty source history')
        first=h[min(2,len(h)-1)]['timestamp'];last=h[-min(3,len(h))]['timestamp'];newest=h[-1]['timestamp']
        for s,events in {'earliest3':[e for e in h if e['timestamp']<=first],'latest3':[e for e in h if e['timestamp']>=last],'stale1':[e for e in h if e['timestamp']<newest]}.items():hs[s].append(events)
        for c in range(12):
            v=sample[c,qi];ti=q['candidates'].index(q['target_id']);rank=1+int(np.sum(v>v[ti]))+sum(v[j]==v[ti] and item<q['target_id'] for j,item in enumerate(q['candidates']))
            m=[1/np.log2(rank+1) if rank<=10 else 0.,float(rank<=10),float(rank<=20),float(rank<=50)]
            check(np.allclose(data[c,qi,0],m,atol=1e-14,rtol=0),'all sampled score ranks')
    sas=infer_sas(ids,hs['earliest3'],check)
    verify_new(out,pr,qs,data,ci,sample,tools,ids,index,metadata,hs,sas,check)
    result=dict(status='passed',assertions=checks,targets=len(qs),scope='Frozen hashes; seven reused states unchanged; all12 sampled score ranks; all five new states recomputed on CPU including fullcatalog ranks; primary paired means/Holm24.',limitations='Same development cohort, post-scan; does not refit frozen models or provide simultaneous confidence intervals.')
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

def infer_sas(ids,hs,check):
    sys.path.insert(0,str(Path('../llm4rec-bias-Integrated/src').resolve()))
    from llm4rec.cf.sasrec import SASRec,encode_sequences
    torch.set_num_threads(2);cp=torch.load('runs/mechanism_v2/backend/checkpoint.pt',map_location='cpu',weights_only=True)
    check(cp['item_ids']==ids,'checkpoint vocabulary')
    model=SASRec(len(ids),**cp['config']).eval();model.load_state_dict(cp['state_dict']);sas=[]
    with torch.no_grad():
        for start in range(0,len(hs),256):
            seq,length=encode_sequences([[e['item_id'] for e in h] for h in hs[start:start+256]],{x:i+1 for i,x in enumerate(ids)},max_len=50,device='cpu')
            values=model.forward_eval(seq,length)[:,1:].numpy();values[length.numpy()==0]=0.;sas.append(values)
    return np.concatenate(sas)

def verify_new(out,pr,qs,data,ci,sample,tools,ids,index,metadata,hs,sas,check):
    raw=json.loads((out/'new_ranks.json').read_text());ri={(r['condition'],r['pair_id'],r['pool']):r for r in raw}
    check(len(raw)==5*782*2,'all additional ranks saved')
    for qi,q in enumerate(qs):
        seen={e['item_id'] for e in q['history']}
        pools=[[index[x] for x in q['candidates']],[i for i,item in enumerate(ids) if item not in seen and metadata[item]['domain']==q['target_domain']]]
        for name in ['cf_earliest3','content_earliest3','content_latest3','content_stale1','sasrec_earliest3']:
            b,s=name.split('_',1)
            if b=='sasrec':values=sas[qi]
            else:
                tool=tools[b];vec=np.zeros(tool.embeddings.shape[1],np.float32)
                for e in hs[s][qi]:
                    if e['item_id'] in index:vec+=tool.embeddings[index[e['item_id']]]*e['rating']/5
                vec=vec/max(1,len(hs[s][qi]))*len(hs[s][qi]);values=tool.embeddings@vec
            check(np.allclose(sample[ci[name],qi],values[pools[0]],atol=2e-5,rtol=1e-5),'new CPU scores')
            for p,pool in enumerate(pools):
                ti=index[q['target_id']];v=values[pool];rank=1+int(np.sum(v>values[ti]))+sum(values[j]==values[ti] and j<ti for j in pool)
                row=ri[name,q['pair_id'],['sampled50','full_catalog'][p]];check(rank==row['target_rank'],f'new rank {qi} {name} {p}')
                m=[1/np.log2(rank+1) if rank<=10 else 0.,float(rank<=10),float(rank<=20),float(rank<=50)]
                check(np.allclose(data[ci[name],qi,p],m,atol=1e-14,rtol=0),'new metric')
    family=[]
    for r in json.loads((out/'contrasts.json').read_text()):
        if r['cohort']=='all782' and r['stratum']=='all':
            p=int(r['pool']=='full_catalog')
            for j,f in enumerate(['ndcg_at_10','recall_at_10']):
                check(abs((data[ci[r['left']],:,p,j]-data[ci[r['right']],:,p,j]).mean()-r[f+'_delta'])<1e-12,'paired mean')
                family.append((r,f,r[f+'_p_unadjusted']))
    check(len(family)==24,'family size');maximum=0.
    for i,(r,f,pval) in enumerate(sorted(family,key=lambda x:x[2])):
        maximum=max(maximum,min(1.,pval*(len(family)-i)));check(r[f+'_p_holm_all_primary']==maximum,'Holm24')

if __name__=='__main__':main()
