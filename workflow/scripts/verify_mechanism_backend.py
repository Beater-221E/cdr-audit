#!/usr/bin/env python3
"""Independent artifact, user/time split, score, and rank audit for SASRec run."""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='1'
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run',default='runs/mechanism_v2/backend')
    p.add_argument('--prepared',default='runs/study/prepared')
    p.add_argument('--sibling-src',default='../llm4rec-bias-Integrated/src')
    a=p.parse_args();run=Path(a.run);src=Path(a.prepared)
    sys.path.insert(0,str(Path(a.sibling_src).resolve()))
    from llm4rec.cf.sasrec import SASRec,encode_sequences
    torch.set_num_threads(2)
    checks=0
    def check(condition,message):
        nonlocal checks
        assert condition,message
        checks+=1
    manifest=json.loads((run/'manifest.json').read_text())
    for name,value in manifest['input_sha256'].items():
        check(sha(src/name)==value,'changed input '+name)
    check(sha(run/'checkpoint.pt')==manifest['checkpoint_sha256'],'checkpoint hash')
    check(sha(Path(a.sibling_src)/'llm4rec/cf/sasrec.py')==manifest['source_sha256'],'source hash')
    requests=json.loads((src/'requests_all.json').read_text())
    by_id={q['pair_id']+':'+q['setting']:q for q in requests}
    events=json.loads((src/'train_events.json').read_text())
    check(not {q['user_id'] for q in requests}&{e['user_id'] for e in events},'user leakage')
    check(all(e['timestamp']<manifest['cutoff_timestamp'] for e in events),'time leakage')
    grouped=defaultdict(lambda:defaultdict(list))
    for e in events:grouped[e['user_id']][e['timestamp']].append(e)
    val=json.loads((run/'internal_validation.json').read_text())
    for w in val:
        times=grouped[w['user_id']]
        check(len(times[w['target_timestamp']])==1,'ambiguous validation target')
        singleton=[t for t,g in times.items() if len(g)==1 and any(x<t for x in times)]
        check(w['target_timestamp']==max(singleton),'not final eligible target')
        check(max(w['history_timestamps'])<w['target_timestamp'],'history leakage')
        check(int(hashlib.sha256(f"{manifest['seed']}|{w['user_id']}".encode()).hexdigest()[:8],16)%5==0,'partition hash')
    selection=json.loads((run/'selection.json').read_text())
    log=json.loads((run/'training_log.json').read_text())
    choices=[r for r in log if r['stage']=='selection']
    best=max(choices,key=lambda r:(r['ndcg_at_10'],-r['epoch']))
    check(selection['selected_epochs']==best['epoch'],'epoch selection')
    check([r['epoch'] for r in log if r['stage']=='refit']==list(range(1,best['epoch']+1)),'refit epochs')
    saved=torch.load(run/'checkpoint.pt',map_location='cpu',weights_only=True)
    ids=saved['item_ids'];index={item:i+1 for i,item in enumerate(ids)}
    check(ids==np.load(src/'cf.npz',allow_pickle=True)['item_ids'].tolist(),'vocabulary mismatch')
    model=SASRec(len(ids),**saved['config']);model.load_state_dict(saved['state_dict']);model.eval()
    score_rows=json.loads((run/'scores_llm64.json').read_text())
    check(len(score_rows)==128,'score requests')
    score_npz=np.load(run/'scores_llm64.npz')
    max_error=0.
    for start in range(0,len(score_rows),32):
        batch=score_rows[start:start+32]
        queries=[by_id[r['request_id']] for r in batch]
        histories=[[e['item_id'] for e in sorted(q['history'],key=lambda e:(e['timestamp'],e['item_id']))] for q in queries]
        seq,length=encode_sequences(histories,index,max_len=50)
        with torch.no_grad():pred=model.forward_eval(seq,length).numpy()
        for n,(row,q,logits) in enumerate(zip(batch,queries,pred)):
            candidate=[index[i] for i in row['candidates']]
            actual=logits[candidate] if length[n]>0 else np.zeros(len(candidate))
            error=float(np.max(np.abs(actual-np.array(row['scores']))));max_error=max(max_error,error)
            check(np.allclose(actual,row['scores'],atol=3e-5,rtol=2e-5),'CPU reload score drift')
            check(row['candidates']==q['candidates'],'candidate change')
            check(row['scores']==[row['scores_by_item'][i] for i in row['candidates']],'score mapping mismatch')
            check(np.array_equal(score_npz['scores'][start+n],np.array(row['scores'],dtype=np.float32)),'npz mismatch')
    rank_rows=[json.loads(line) for line in (run/'rankings.jsonl').read_text().splitlines()]
    metrics=list(csv.DictReader((run/'per_request.csv').open()))
    check(len(rank_rows)==len(metrics)==2*len(requests),'ranking row count')
    for row,flat in zip(rank_rows,metrics):
        q=by_id[row['pair_id']+':'+row['setting']]
        rank=row['target_rank'];top=row['top50']
        check(row['target_id']==q['target_id'],'label mismatch')
        check(len(top)==len(set(top))==50,'top50 duplicates')
        check(rank>50 or top[rank-1]==q['target_id'],'rank/top mismatch')
        check(rank<=50 or q['target_id'] not in top,'outside top50 mismatch')
        check(float(row['ndcg_at_10'])==(float(1/np.log2(rank+1)) if rank<=10 else 0.),'NDCG')
        check(float(row['recall_at_10'])==float(rank<=10),'Recall')
        check(int(flat['target_rank'])==rank,'CSV mismatch')
        if row['pool']=='full_catalog':
            seen={e['item_id'] for e in q['history']}
            check(not set(top)&seen,'seen item in retrieval')
            check(all(i.split('|',1)[0]==q['target_domain'] for i in top),'cross-domain item')
        else:check(set(top)==set(q['candidates']),'sampled candidate membership')
    result=dict(status='passed',assertions=checks,cpu_checkpoint_score_max_abs_error=max_error,
        llm_score_requests=len(score_rows),ranking_rows=len(rank_rows),
        check_scope='Input/checkpoint/source hashes, excluded users, cutoff, independent internal holdout identities/times and epoch choice, CPU reload of all128 LLM score vectors, every ranking metric/top50/mask artifact.',
        limitation='Does not independently retrain optimization or recompute all full-catalog scores; rank metrics audited from persisted ranks/top50.')
    (run/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
