#!/usr/bin/env python3
"""Fit frozen SVD/SASRec on the new cohort; external outcomes never select epochs."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,json,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.cf import fit_cf
from train_mechanism_backend import seed_all,strict_windows,internal_partition,tensorize,train_epoch,metric

def read(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def rank(values,pool,target):
    return 1+int(np.sum(values[pool]>values[target]))+int(np.sum((values[pool]==values[target])&(pool<target)))

@torch.no_grad()
def validate(model,windows,data,ids,index,domains,batch):
    model.eval();seq,length,_=data;rr=[];repeated=0
    for start in range(0,len(windows),batch):
        scores=model.forward_eval(seq[start:start+batch],length[start:start+batch])[:,1:].cpu().numpy()
        for w,values in zip(windows[start:start+batch],scores):
            target=index[w['target_item']]-1
            seen=np.array([index[i]-1 for i in w['seen_items']],dtype=np.int64)
            repeated+=int(target in seen);target_value=float(values[target])
            values[seen]=-np.inf;values[target]=target_value
            rr.append(rank(values,domains[w['target_domain']],target))
    return dict({k:float(np.mean([metric(r)[k] for r in rr])) for k in metric(1)},repeated_target_windows=repeated)

def discover_heldout(manifest,source):
    for name in ['heldout_users','heldout_user_ids','evaluation_users','excluded_users']:
        if name in manifest:return set(manifest[name])
    for name in ['heldout_users.json','heldout_user_ids.json']:
        if (source/name).exists():
            value=read(source/name);return set(value if isinstance(value,list) else value['users'])
    raise ValueError('Full heldout bank required in manifest or heldout_users.json')

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',default='runs/verification_v5/prepared')
    p.add_argument('--output',default='runs/verification_v5/backend')
    p.add_argument('--sibling-src',default='../llm4rec-bias-Integrated/src');p.add_argument('--device',default='cuda:0')
    p.add_argument('--seed',type=int,default=20261106);p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--patience',type=int,default=2);p.add_argument('--batch-size',type=int,default=512)
    p.add_argument('--benchmark-steps',type=int,default=20);p.add_argument('--audit-only',action='store_true')
    a=p.parse_args();start=time.perf_counter();src,out=Path(a.prepared),Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():raise FileExistsError('Use fresh output; old artifacts immutable.')
    events,qs,metadata,manifest=[read(src/f) for f in ['train_events.json','requests.json','items.json','manifest.json']]
    ids=read(src/'catalog.json') if (src/'catalog.json').exists() else sorted({e['item_id'] for e in events})
    assert ids==sorted(set(ids))==sorted({e['item_id'] for e in events})
    index={item:i+1 for i,item in enumerate(ids)};heldout=discover_heldout(manifest,src);cutoff=1609459200
    assert not {e['user_id'] for e in events}&heldout and {q['user_id'] for q in qs}<=heldout
    assert all(e['timestamp']<cutoff for e in events)
    assert len({(e['user_id'],e['item_id'],e['timestamp']) for e in events})==len(events)
    for q in qs:
        assert all(e['timestamp']<q['target_timestamp'] for e in q['history']) and q['target_timestamp']>=cutoff
        assert q['target_id'] in q['candidates'] and q['target_id'] not in {e['item_id'] for e in q['history']}
        assert len(q['candidates'])==len(set(q['candidates']))==50
        assert all(metadata[i]['domain']==q['target_domain'] for i in q['candidates'])
    windows,ties=strict_windows(events,50);inner,val=internal_partition(windows,a.seed)
    assert len(inner)>100 and len(val)>100
    domains={d:np.array([i for i,item in enumerate(ids) if metadata[item]['domain']==d]) for d in {e['domain'] for e in events}}
    config=dict(hidden=64,blocks=2,heads=2,max_len=50,dropout=.2)
    names=['train_events.json','requests.json','items.json','manifest.json','catalog.json']
    protocol=dict(status='frozen_before_training_and_external_scoring',seed=a.seed,svd_seed=2026,cutoff_timestamp=cutoff,
        cutoff_utc='2021-01-01T00:00:00Z',config=config,epochs_cap=a.epochs,patience=a.patience,batch_size=a.batch_size,learning_rate=.001,
        training_events=len(events),training_users=len({e['user_id'] for e in events}),training_items=len(ids),
        heldout_bank_users=len(heldout),query_users=len({q['user_id'] for q in qs}),query_rows=len(qs),training_windows=len(windows),
        internal_training_windows=len(inner),internal_validation_windows=len(val),tied_timestamp_groups=ties,
        internal_repeated_targets=sum(w['target_item'] in w['seen_items'] for w in val),
        input_sha256={n:sha(src/n) for n in names if (src/n).exists()},adapter_sha256=sha(__file__),
        reused_helpers_sha256=sha(Path(__file__).with_name('train_mechanism_backend.py')),
        architecture='Existing compact SASRec; not official benchmark port.',
        selection='Last singleton target for hash-selected20% training users; full warm target-domain NDCG@10, earliest best, patience2. Refit all windows from same seed.',
        internal_repeat_policy='Exclude seen except restore current target if repeated; keep all strict training windows.',
        external_policy='New-user warm unseen singleton next interaction; frozen candidate pools.',
        objective='Joint-catalog last-position full-softmax CE; SAS ignores ratings, SVD32 uses rating/5.',
        tie_policy='Same-time histories ordered by item ID; no within-time target; exact-score ties lexicographic.',
        empty_history_policy='All-zero scores with lexicographic ties.',device=a.device,
        limitations=['Only ratings>=4; inherited full-period5-core.','Untimed metadata snapshot.',
                    'Sampled50 injects target; full catalog does not.','One training seed; compact SASRec.'])
    dump(out/'protocol.json',protocol)
    print('AUDIT',json.dumps({k:protocol[k] for k in ['training_events','training_users','training_items','training_windows','internal_training_windows','internal_validation_windows','internal_repeated_targets']}),flush=True)
    if a.audit_only:return
    tick=time.perf_counter();cf=fit_cf(events,32,2026);assert cf.item_ids==ids;cf.save(out/'cf.npz')
    dump(out/'cf_training.json',dict(cf.training_info,seconds=time.perf_counter()-tick))
    popularity=Counter(e['item_id'] for e in events)
    np.save(out/'popularity.npy',np.array([popularity[i] for i in ids],dtype=np.int64));del events
    sys.path.insert(0,str(Path(a.sibling_src).resolve()));from llm4rec.cf.sasrec import SASRec,encode_sequences
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    protocol.update(model_source_sha256=sha(Path(a.sibling_src)/'llm4rec/cf/sasrec.py'),torch_version=torch.__version__)
    dump(out/'protocol.json',protocol);device=torch.device(a.device)
    train_data=tensorize(inner,index,encode_sequences,device,50);val_data=tensorize(val,index,encode_sequences,device,50)
    train_and_score(a,out,src,protocol,start,cf,qs,ids,index,domains,config,windows,inner,val,train_data,val_data,SASRec,encode_sequences,device)


def train_and_score(a,out,src,protocol,start,cf,qs,ids,index,domains,config,windows,inner,val,train_data,val_data,SASRec,encode,device):
    seed_all(a.seed);model=SASRec(len(ids),**config).to(device);opt=torch.optim.Adam(model.parameters(),lr=.001)
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    tick=time.perf_counter()
    for step in range(a.benchmark_steps):
        off=step*a.batch_size%max(1,len(inner)-a.batch_size);s=slice(off,off+a.batch_size)
        opt.zero_grad(set_to_none=True);logits=model.forward_eval(train_data[0][s],train_data[1][s]);logits[:,0]=-1e9
        loss=F.cross_entropy(logits,train_data[2][s]);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
    if device.type=='cuda':torch.cuda.synchronize(device)
    bench=dict(steps=a.benchmark_steps,seconds=time.perf_counter()-tick,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type=='cuda' else None,reset_after_benchmark=True)
    dump(out/'benchmark.json',bench);print('BENCHMARK',json.dumps(bench),flush=True);del model,opt
    seed_all(a.seed);model=SASRec(len(ids),**config).to(device);opt=torch.optim.Adam(model.parameters(),lr=.001)
    best,selected,stale,log=-1.,0,0,[]
    for epoch in range(1,a.epochs+1):
        tick=time.perf_counter();loss=train_epoch(model,train_data,opt,a.batch_size,a.seed+epoch)
        values=validate(model,val,val_data,ids,index,domains,a.batch_size)
        row=dict(stage='selection',epoch=epoch,loss=loss,seconds=time.perf_counter()-tick,**values)
        log.append(row);dump(out/'training_log.json',log);print(json.dumps(row),flush=True)
        if values['ndcg_at_10']>best+1e-12:best,selected,stale=values['ndcg_at_10'],epoch,0
        else:stale+=1
        if stale>=a.patience:break
    selection=dict(selected_epochs=selected,internal_validation_ndcg=best,external_evaluation_outcomes_used=False,refit_same_seed=True)
    dump(out/'selection.json',selection);del model,opt,train_data,val_data
    seed_all(a.seed);model=SASRec(len(ids),**config).to(device);opt=torch.optim.Adam(model.parameters(),lr=.001)
    all_data=tensorize(windows,index,encode,device,50)
    for epoch in range(1,selected+1):
        tick=time.perf_counter();loss=train_epoch(model,all_data,opt,a.batch_size,a.seed+epoch)
        row=dict(stage='refit',epoch=epoch,loss=loss,seconds=time.perf_counter()-tick)
        log.append(row);dump(out/'training_log.json',log);print(json.dumps(row),flush=True)
    del all_data,opt;model.eval()
    torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},config=config,item_ids=ids,
        selected_epochs=selected,selection=selection),out/'checkpoint.pt')
    protocol.update(checkpoint_sha256=sha(out/'checkpoint.pt'),weights_frozen_before_external_scoring=True)
    dump(out/'protocol.json',protocol);rows=[];score_rows=[]
    with torch.no_grad():
        for start_q in range(0,len(qs),a.batch_size):
            batch=qs[start_q:start_q+a.batch_size]
            histories=[[e['item_id'] for e in sorted(q['history'],key=lambda e:(e['timestamp'],e['item_id']))] for q in batch]
            seq,length=encode(histories,index,max_len=50,device=device)
            logits=model.forward_eval(seq,length)[:,1:].cpu().numpy()
            for q,h,known,sas in zip(batch,histories,length.cpu().tolist(),logits):
                if known==0:sas[:]=0.
                cf_values=cf.embeddings@cf.user_state(q['history'])
                assert np.isfinite(sas).all() and np.isfinite(cf_values).all()
                ti=index[q['target_id']]-1;seen={index[i]-1 for i in h if i in index}
                full=np.array([i for i in domains[q['target_domain']] if i not in seen])
                candidates=np.array([index[i]-1 for i in q['candidates']]);assert ti in full
                context=dict(request_id=q['id'],pair_id=q.get('pair_id',q['id']),user_id=q['user_id'],
                    setting=q.get('setting','target_only'),target_domain=q['target_domain'],target_id=q['target_id'],
                    known_history_length=known,oov_history_events=sum(i not in index for i in h))
                score_rows.append(dict(context,candidates=q['candidates'],
                    cf_scores_by_item={i:float(cf_values[index[i]-1]) for i in q['candidates']},
                    sasrec_scores_by_item={i:float(sas[index[i]-1]) for i in q['candidates']}))
                for backend,values in [('cf',cf_values),('sasrec',sas)]:
                    for pool_name,pool in [('sampled50',candidates),('full_catalog',full)]:
                        r=rank(values,pool,ti);order=pool[np.lexsort((pool,-values[pool]))]
                        rows.append(dict(context,backend=backend,pool=pool_name,pool_size=len(pool),target_rank=r,
                            top20=[ids[i] for i in order[:20]],**metric(r)))
    dump(out/'scores.json',score_rows);dump(out/'metrics.json',rows);summary=[]
    for setting in sorted({r['setting'] for r in rows}):
        for backend in ['cf','sasrec']:
            for pool in ['sampled50','full_catalog']:
                use=[r for r in rows if r['setting']==setting and r['backend']==backend and r['pool']==pool]
                summary.append(dict(setting=setting,backend=backend,pool=pool,users=len(use),
                    **{k:float(np.mean([r[k] for r in use])) for k in metric(1)}))
    dump(out/'summary.json',summary)
    complete=dict(status='completed_new_cohort_backend',seconds=time.perf_counter()-start,
        selected_epochs=selected,request_rows=len(qs),metric_rows=len(rows),protocol_sha256=sha(out/'protocol.json'),
        output_sha256={n:sha(out/n) for n in ['cf.npz','checkpoint.pt','scores.json','metrics.json','summary.json']})
    dump(out/'manifest.json',complete);(out/'DONE').write_text('complete\n');print('DONE',json.dumps(complete),flush=True)

if __name__=='__main__':main()
