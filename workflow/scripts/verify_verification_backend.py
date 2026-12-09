#!/usr/bin/env python3
"""Reload checkpoint and independently reconstruct every saved rank."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',default='runs/verification_v5/prepared')
    p.add_argument('--backend',default='runs/verification_v5/backend');p.add_argument('--device',default='cuda:0')
    p.add_argument('--sibling-src',default='../llm4rec-bias-Integrated/src');p.add_argument('--batch-size',type=int,default=64)
    a=p.parse_args();src,out=Path(a.prepared),Path(a.backend);start=time.perf_counter();checks=0
    assert (out/'DONE').exists();protocol=read(out/'protocol.json');complete=read(out/'manifest.json')
    assert sha(out/'protocol.json')==complete['protocol_sha256'];checks+=1
    for n,h in protocol['input_sha256'].items():assert sha(src/n)==h;checks+=1
    for n,h in complete['output_sha256'].items():assert sha(out/n)==h;checks+=1
    assert sha(Path(__file__).with_name('train_verification_backend.py'))==protocol['adapter_sha256'];checks+=1
    qs=read(src/'requests.json');events=read(src/'train_events.json');metadata=read(src/'items.json')
    heldout=set(read(src/'heldout_users.json'));assert not heldout&{e['user_id'] for e in events};checks+=1
    assert max(e['timestamp'] for e in events)<1609459200;checks+=1
    ids=read(src/'catalog.json');assert ids==sorted({e['item_id'] for e in events});checks+=1;del events
    matrix=np.load(out/'cf.npz',allow_pickle=False);assert matrix['item_ids'].tolist()==ids;checks+=1
    emb=matrix['embeddings'];index={item:i for i,item in enumerate(ids)}
    sys.path.insert(0,str(Path(a.sibling_src).resolve()));from llm4rec.cf.sasrec import SASRec,encode_sequences
    assert sha(Path(a.sibling_src)/'llm4rec/cf/sasrec.py')==protocol['model_source_sha256'];checks+=1
    ck=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=False)
    assert ck['item_ids']==ids and ck['config']==protocol['config'];checks+=2
    model=SASRec(len(ids),**ck['config']).to(a.device);model.load_state_dict(ck['state_dict']);model.eval()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    si={item:i+1 for i,item in enumerate(ids)};saved={r['request_id']:r for r in read(out/'scores.json')}
    metrics={(r['request_id'],r['backend'],r['pool']):r for r in read(out/'metrics.json')}
    domains={d:np.array([i for i,item in enumerate(ids) if metadata[item]['domain']==d]) for d in {q['target_domain'] for q in qs}}
    max_error={'cf':0.,'sasrec':0.};ranks_checked=0
    with torch.no_grad():
        for start_q in range(0,len(qs),a.batch_size):
            batch=qs[start_q:start_q+a.batch_size]
            hs=[[e['item_id'] for e in sorted(q['history'],key=lambda e:(e['timestamp'],e['item_id']))] for q in batch]
            seq,length=encode_sequences(hs,si,max_len=50,device=a.device)
            values=model.forward_eval(seq,length)[:,1:].cpu().numpy()
            for q,h,n,sas in zip(batch,hs,length.cpu().tolist(),values):
                assert all(e['timestamp']<q['target_timestamp'] for e in q['history']);checks+=1
                assert q['target_id'] not in set(h);checks+=1
                if n==0:sas[:]=0.
                state=np.zeros(emb.shape[1],dtype=np.float32)
                for e in q['history']:
                    if e['item_id'] in index:state+=emb[index[e['item_id']]]*float(e['rating'])/5.
                state/=max(1,len(q['history']));cf=emb@state
                seen={index[i] for i in h if i in index};ti=index[q['target_id']]
                pools={'sampled50':np.array([index[i] for i in q['candidates']]),'full_catalog':np.array([i for i in domains[q['target_domain']] if i not in seen])}
                assert saved[q['id']]['candidates']==q['candidates'];checks+=1
                c,r,e=check_ranks(q,ids,pools,ti,cf,sas,saved,metrics)
                checks+=c;ranks_checked+=r
                for b in e:max_error[b]=max(max_error[b],e[b])
    report=dict(status='pass',checks=checks,requests=len(qs),rankings_recomputed=ranks_checked,checkpoint_reload=True,
        all_metrics_and_top20_exact=True,max_absolute_sampled_score_error=max_error,independent_batch_size=a.batch_size,
        seconds=time.perf_counter()-start,verifier_sha256=sha(__file__),backend_manifest_sha256=sha(out/'manifest.json'),device=a.device)
    (out/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2),flush=True)

def check_ranks(q,ids,pools,ti,cf,sas,saved,metrics):
    checks=0;rr=0;errors={}
    for name,scores in [('cf',cf),('sasrec',sas)]:
        expected=np.array([saved[q['id']][name+'_scores_by_item'][i] for i in q['candidates']])
        actual=scores[pools['sampled50']];errors[name]=float(np.max(np.abs(actual-expected)))
        assert np.allclose(actual,expected,rtol=1e-5,atol=2e-5),(q['id'],name,errors[name]);checks+=50
        for pool_name,pool in pools.items():
            order=pool[np.lexsort((pool,-scores[pool]))];rank=int(np.flatnonzero(order==ti)[0])+1
            row=metrics[q['id'],name,pool_name]
            assert row['target_rank']==rank and row['pool_size']==len(pool),(q['id'],name,pool_name,row['target_rank'],rank);checks+=2
            assert row['top20']==[ids[i] for i in order[:20]],(q['id'],name,pool_name,'top20');checks+=1
            vals=dict(ndcg_at_10=float(1/np.log2(rank+1)) if rank<=10 else 0.,recall_at_10=float(rank<=10),coverage_at_20=float(rank<=20),coverage_at_50=float(rank<=50))
            for k,v in vals.items():assert abs(row[k]-v)<1e-12;checks+=1
            rr+=1
    return checks,rr,errors
if __name__=='__main__':main()
