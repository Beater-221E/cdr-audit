#!/usr/bin/env python3
"""Audit batch-sensitive SAS ranks; never modifies frozen predictions."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
B=Path('runs/verification_v5/backend');P=Path('runs/verification_v5/prepared')
def read(p):return json.loads(p.read_text())
start=time.perf_counter();qs=read(P/'requests.json');ids=read(P/'catalog.json');meta=read(P/'items.json')
sys.path.insert(0,'../llm4rec-bias-Integrated/src')
from llm4rec.cf.sasrec import SASRec,encode_sequences
ck=torch.load(B/'checkpoint.pt',map_location='cpu',weights_only=False)
torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
model=SASRec(len(ids),**ck['config']).to('cuda:0');model.load_state_dict(ck['state_dict']);model.eval()
ix={i:j for j,i in enumerate(ids)};ix1={i:j+1 for j,i in enumerate(ids)};saved={r['request_id']:r for r in read(B/'scores.json')}
hs=[[e['item_id'] for e in sorted(q['history'],key=lambda e:(e['timestamp'],e['item_id']))] for q in qs];values={}
with torch.no_grad():
 for batch in [512,64]:
  parts=[]
  for s in range(0,len(qs),batch):
   seq,n=encode_sequences(hs[s:s+batch],ix1,max_len=50,device='cuda:0');v=model.forward_eval(seq,n)[:,1:].cpu().numpy();v[n.cpu().numpy()==0]=0.;parts.append(v)
  values[batch]=np.concatenate(parts)
changes=[];top20=[];visible=[];metric=[]
for j,q in enumerate(qs):
 seen=set(hs[j]);ti=ix[q['target_id']]
 pools={'full_catalog':np.array([i for i,item in enumerate(ids) if meta[item]['domain']==q['target_domain'] and item not in seen]),'sampled50':np.array([ix[i] for i in q['candidates']]),'cf20':np.array([ix[i] for i in sorted(q['candidates'],key=lambda i:(-saved[q['id']]['cf_scores_by_item'][i],i))[:20]])}
 for name,pool in pools.items():
  orders=[pool[np.lexsort((pool,-values[b][j,pool]))] for b in [512,64]];ranks=[int(np.flatnonzero(o==ti)[0])+1 if ti in o else None for o in orders]
  if ranks[0]!=ranks[1]:
   row=dict(request_id=q['id'],pool=name,rank512=ranks[0],rank64=ranks[1]);changes.append(row)
   if min(r or 999999 for r in ranks)<=50:metric.append(row)
  if not np.array_equal(orders[0][:20],orders[1][:20]):top20.append(dict(request_id=q['id'],pool=name))
  if name=='cf20' and not np.array_equal(*orders):visible.append(q['id'])
r=dict(status='completed',requests=len(qs),batches=[512,64],first_failed_strict_replay=dict(request_id='v5-08677cd00b8b8b5150d7',pool='full_catalog',rank512=17509,rank64=17508),original_batch512_replay='All3200 rankings,top20,metrics and sampled scores exactly replayed: verification.json',max_all_catalog_score_difference=float(np.abs(values[512]-values[64]).max()),changed_target_ranks=changes,changed_top20_order=top20,changed_cf20_order=visible,changed_target_ranks_within50=metric,seconds=time.perf_counter()-start,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),interpretation='Float32 score computation depends on matrix batch shape; frozen artifacts unchanged.')
(B/'batch_stability.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps({k:v for k,v in r.items() if k!='changed_target_ranks'},indent=2));print('changed_target_ranks_count',len(changes))
