#!/usr/bin/env python3
"""Full-text frozen encoder and CF fusion; no outcome-driven representation edits."""
import argparse,hashlib,json,math
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():
  if read(p)!=x:raise ValueError('Frozen file differs: '+str(p))
  return
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def key(r):return digest({k:r[k] for k in ('user_id','request_id')})
def ranking(row,scores,w):
 dense=sorted(row['candidates'],key=lambda c:(-scores[c['alias']],c['item_id']))
 ranks={c['alias']:i+1 for i,c in enumerate(dense)}
 return [c['alias'] for c in sorted(row['candidates'],key=lambda c:(-((1-w)/(60+c['cf_rank'])+w/(60+ranks[c['alias']])),c['item_id']))[:10]]
def ndcg(row,rank):
 target=next(c['alias'] for c in row['candidates'] if c['item_id']==row['target_item_id'])
 return 1/math.log2(rank.index(target)+2) if target in rank else 0.
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT/'runs/cross_domain_memory_use_v1');p.add_argument('--phase',required=True,choices=['development','confirmation']);p.add_argument('--gpu',type=int,default=1);p.add_argument('--batch-size',type=int,default=8);a=p.parse_args()
 root=a.root;out=root/'embeddings';out.mkdir(parents=True,exist_ok=True)
 if (out/f'fusion_{a.phase}.json').exists():raise FileExistsError('Already complete')
 proto=read(root/'protocol.json');rows=read(root/'prepared'/f'{a.phase}.json')
 writers={x['request_id']:x for f in (root/'reader'/a.phase/'writers').glob('*.json') for x in [read(f)]};donors=read(root/'reader'/a.phase/'donors.json');bykey={key(r):r for r in rows}
 if set(writers)!={r['request_id'] for r in rows}:raise ValueError('Incomplete writer population')
 texts={};materials={}
 for r in rows:
  donor=donors[key(r)];m={'F':r['source_text'],'M':writers[r['request_id']]['summary'],'D':writers[bykey[donor['donor_episode_key']]['request_id']]['summary']}
  if digest(m['M'])!=donor['own_summary_hash'] or digest(m['D'])!=donor['donor_summary_hash']:raise ValueError('Summary byte mismatch')
  materials[r['request_id']]=m
  for text in list(m.values())+[c['text'] for c in r['candidates']]:texts[digest(text)]=text
 import torch
 from transformers import AutoModel,AutoTokenizer
 torch.set_num_threads(2);device=f'cuda:{a.gpu}';free,total=torch.cuda.mem_get_info(a.gpu)
 if free<12*1024**3:raise RuntimeError('Insufficient free GPU memory; do not disturb resident tasks')
 mp=ROOT/'data/models/Qwen3-Embedding-4B-pinned'
 tok=AutoTokenizer.from_pretrained(str(mp),local_files_only=True,padding_side='left')
 identity={'model':proto['encoder'],'download_manifest_sha256':sha(mp/'DOWNLOAD_DONE.json'),'implementation_sha256':sha(__file__),'torch':torch.__version__,'dtype':'bfloat16'}
 save(out/'encoder_identity.json',identity)
 cache=out/'cache';cache.mkdir(exist_ok=True);vectors={};audit=[];pending=[];size=proto['encoder']['chunk_tokens']
 for k,text in sorted(texts.items()):
  ids=tok.encode(text,add_special_tokens=False)
  if not ids:raise ValueError('Empty document')
  spans=[[i,min(i+size,len(ids))] for i in range(0,len(ids),size)]
  audit.append({'text_sha256':k,'tokens':len(ids),'ranges':spans,'truncated_tokens':0})
  file=cache/(k+'.npy')
  if file.exists():vectors[k]=np.load(file,allow_pickle=False)
  else:pending.append((k,[ids[i:j] for i,j in spans]))
 model=AutoModel.from_pretrained(str(mp),local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to(device).eval()
 flat=[(k,j,ch) for k,chs in pending for j,ch in enumerate(chs)];cv={};pad=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
 for start in range(0,len(flat),a.batch_size):
  batch=flat[start:start+a.batch_size];n=max(len(ch) for _,_,ch in batch)
  ids=torch.tensor([[pad]*(n-len(ch))+ch for _,_,ch in batch],device=device);mask=torch.tensor([[0]*(n-len(ch))+[1]*len(ch) for _,_,ch in batch],device=device)
  with torch.inference_mode():arr=torch.nn.functional.normalize(model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state[:,-1,:].float(),p=2,dim=1).cpu().numpy()
  for (k,j,ch),v in zip(batch,arr):cv[k,j]=v
  if start%(a.batch_size*25)==0:print('ENCODING',a.phase,start,len(flat),flush=True)
 for k,chs in pending:
  v=sum(cv[k,j]*len(ch) for j,ch in enumerate(chs))/sum(map(len,chs));v=v/max(float(np.linalg.norm(v)),1e-12);vectors[k]=v;np.save(cache/(k+'.npy'),v,allow_pickle=False)
 del model;torch.cuda.empty_cache()
 save(out/f'token_audit_{a.phase}.json',{'documents':audit,'new_documents':len(pending),'truncated_tokens':0,'identity_sha256':sha(out/'encoder_identity.json')})
 grid=proto['fusion']['competitive_dev_grid'];result=[]
 for r in rows:
  scores={k:{c['alias']:float(vectors[digest(text)]@vectors[digest(c['text'])]) for c in r['candidates']} for k,text in materials[r['request_id']].items()}
  item={'request_id':r['request_id'],'user_id':r['user_id'],'donor_component_id':donors[key(r)]['donor_component_id'],'source_hashes':{k:digest(v) for k,v in materials[r['request_id']].items()},'dense_scores':scores,'rankings_by_lambda':{k:{str(w):ranking(r,s,w) for w in grid} for k,s in scores.items()}}
  item.update({'B'+k:ranking(r,s,0.5) for k,s in scores.items()});result.append(item)
 if a.phase=='development':
  performance={k:{str(w):float(np.mean([ndcg(r,x['rankings_by_lambda'][k][str(w)]) for r,x in zip(rows,result)])) for w in grid} for k in ['F','M']}
  chosen={k:min(grid,key=lambda w:(-performance[k][str(w)],w)) for k in performance}
  save(out/'competitive_freeze.json',{'grid':grid,'development_ndcg10':performance,'chosen_lambda':chosen,'confirmation_outcomes_observed':False,'protocol_sha256':sha(root/'protocol.json'),'created_utc':datetime.now(timezone.utc).isoformat()})
 else:chosen=read(out/'competitive_freeze.json')['chosen_lambda']
 for x in result:
  for k in ['F','M']:x['B'+k+'_competitive']=x['rankings_by_lambda'][k][str(chosen[k])]
 save(out/f'fusion_{a.phase}.json',result);print('FUSION_DONE',a.phase,len(rows),flush=True)
if __name__=='__main__':main()
