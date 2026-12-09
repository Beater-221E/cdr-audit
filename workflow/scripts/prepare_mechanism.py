#!/usr/bin/env python3
"""Label-blind E3 selection, frozen writer, and controlled reader cases."""
import argparse,hashlib,json,sys,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.run import dump,digest,append,item_text

def atomic(p,x):
 t=p.with_suffix('.tmp');dump(t,x);t.replace(p)
def render_event(e,items,prose=False):
 title=item_text(items[e['item_id']]);day=datetime.fromtimestamp(e['timestamp'],timezone.utc).strftime('%Y-%m-%d')
 return f"On {day}, rated {title} {e['rating']:g}/5." if prose else f"{day} | {e['rating']:g}/5 | {title}"
def joint_cap_selection(history,order,items,count,cap):
 """Select full rendered events, with the same events fitting facts and prose."""
 chosen=[]
 for i in order:
  trial=chosen+[i]
  forms=['\n'.join(render_event(history[j],items,prose) for j in trial) for prose in (False,True)]
  if max(map(count,forms))<=cap:chosen=trial
 return chosen
def select(a):
 from transformers import AutoTokenizer
 from sklearn.feature_extraction.text import TfidfVectorizer
 import numpy as np
 root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
 if (root/'selection.json').exists():raise FileExistsError('Preserve frozen selection; use new output')
 old=Path('runs/attribution_v1/prepared');requests=json.loads((old/'requests.json').read_text());cases=json.loads((old/'cases.json').read_text())
 controls={c['request_id']:c for c in json.loads((old/'controls.json').read_text())};request_by_id={q['id']:q for q in requests}
 items=json.loads(Path('runs/study/prepared/items.json').read_text());train=json.loads(Path('runs/study/prepared/train_events.json').read_text())
 # Fit the unsupervised lexical representation only on training-catalog metadata.
 ids=sorted({e['item_id'] for e in train});vec=TfidfVectorizer(stop_words='english',sublinear_tf=True,max_features=12000)
 vec.fit([item_text(items[i]) for i in ids]);tok=AutoTokenizer.from_pretrained(a.model_path,local_files_only=True)
 count=lambda s:len(tok.encode(s,add_special_tokens=False));base={c['request_id']:c for c in cases if c['method']=='cf_minmax_correct'}
 records=[]
 for qi,q in enumerate(requests):
  started=time.perf_counter();history=q['history'];c=base[q['id']]
  assert all(e['timestamp']<q['target_timestamp'] for e in history)
  h=vec.transform([item_text(items[e['item_id']]) for e in history]);v=vec.transform([item_text(items[i]) for i in c['visible_ids']])
  relevance=np.asarray((h@v.T).toarray()).max(axis=1)
  recent=sorted(range(len(history)),key=lambda i:(-history[i]['timestamp'],history[i]['item_id']))
  retrieved=sorted(range(len(history)),key=lambda i:(-float(relevance[i]),-history[i]['timestamp'],history[i]['item_id']))
  variants={};selected={}
  for name,order in [('recent',recent),('retrieved',retrieved)]:
   for cap in [64,128]:
    chosen=joint_cap_selection(history,order,items,count,cap)
    if not chosen:raise ValueError(('No complete fact fits cap',q['id'],cap))
    method=f'{name}_facts{cap}';variants[method]='\n'.join(render_event(history[j],items) for j in chosen);selected[method]=chosen
  chosen=selected['retrieved_facts128'];variants['retrieved_prose128']='\n'.join(render_event(history[j],items,True) for j in chosen);selected['retrieved_prose128']=chosen
  # Reuse the already-frozen E2 donor. Selection uses the recipient's whole
  # visible shortlist, not its held-out target, and never changes CF state.
  donor=request_by_id[controls[q['id']]['donor_request_id']];donor_history=donor['history']
  assert donor['user_id']!=q['user_id'] and donor['target_domain']==q['target_domain']
  assert all(e['timestamp']<q['target_timestamp'] for e in donor_history)
  dh=vec.transform([item_text(items[e['item_id']]) for e in donor_history])
  donor_relevance=np.asarray((dh@v.T).toarray()).max(axis=1)
  donor_order=sorted(range(len(donor_history)),key=lambda i:(-float(donor_relevance[i]),-donor_history[i]['timestamp'],donor_history[i]['item_id']))
  chosen=joint_cap_selection(donor_history,donor_order,items,count,128)
  if not chosen:raise ValueError(('No complete donor fact fits cap',q['id']))
  variants['wrong_retrieved_facts128']='\n'.join(render_event(donor_history[j],items) for j in chosen);selected['wrong_retrieved_facts128']=chosen
  records.append({'request_id':q['id'],'request_index':qi,'base_case':c,'variants':variants,'selected_event_indices':selected,'history':history,'history_relevance':relevance.tolist(),'donor_request_id':donor['id'],'donor_user_id':donor['user_id'],'donor_history':donor_history,'donor_history_sha256':digest(donor_history),'donor_history_relevance':donor_relevance.tolist(),'selection_seconds':time.perf_counter()-started,'payload_tokens':{k:count(v) for k,v in variants.items()}})
 dump(root/'selection.json',records);dump(root/'requests.json',requests)
 dump(root/'selection_manifest.json',{'scope':'development E3; same previous64 users; no confirmation','created_at_utc':datetime.now(timezone.utc).isoformat(),'selection_sha256':digest(records),'base_cases_sha256':digest(cases),'item_metadata_sha256':digest(items),'retriever':'TF-IDF fitted training catalog; history max similarity to fixed visible CF20; no target identity or rating used for selection','budgets':[64,128],'same_evidence_pair':'retrieved_facts128 and retrieved_prose128; both fit128','reader_conditions':['recent_facts64','retrieved_facts64','recent_facts128','retrieved_facts128','retrieved_prose128','wrong_retrieved_facts128','retrieved_summary128'],'wrong_memory':'Frozen attribution E2 donor, same domain and historical eligibility; retrieve donor history against recipient CF20; no donor rematching or outcome-based exclusions; event counts and actual token lengths may differ','event_rendering':'Existing item_text truncates title/categories; full rendered events are selected without further token truncation. Facts/prose share identical dates, ratings and rendered item metadata.','writer':'fixed Qwen2.5-3B BF16; supplied exactly retrieved_facts128 evidence','code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
 print('Frozen',len(records),'users',flush=True)
def write(a):
 from personal_rec.llm import LocalLLM
 root=Path(a.output);out=root.parent/'writer';out.mkdir(parents=True,exist_ok=True);(out/'call_cache').mkdir(exist_ok=True)
 records=json.loads((root/'selection.json').read_text());llm=LocalLLM(a.model_path,a.device,seed=2026,dtype_name='bfloat16')
 system='Summarize the shopping preferences supported by the supplied past ratings. Be specific about categories and products. Do not invent preferences. Write at most 60 words.'
 config={'model':llm.identity,'selection_sha256':digest(records),'system':system,'max_new_tokens':128}
 if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=config:raise ValueError('Changed writer config')
 dump(out/'config.json',config);memories=[]
 for r in records:
  messages=[{'role':'system','content':system},{'role':'user','content':r['variants']['retrieved_facts128']}]
  key=digest([messages,llm.identity,128]);path=out/'call_cache'/f'{key}.json'
  if path.exists():c=json.loads(path.read_text())
  else:
   c=llm.generate(messages,max_new_tokens=128,stage='build');c['call_id']=key;c['request_id']=r['request_id'];atomic(path,c);append(out/'calls.jsonl',c)
  n=len(llm.tokenizer.encode(c['text'],add_special_tokens=False));assert n<=128
  memories.append({'request_id':r['request_id'],'text':c['text'],'memory_tokens':n,'writer_call_id':key,'build_input':c['input_tokens'],'build_output':c['output_tokens'],'hit_output_cap':c['output_tokens']==128 and c['output_token_ids'][-1]!=llm.tokenizer.eos_token_id})
  atomic(out/'memories.json',memories)
  if len(memories)%8==0:print('Writer',len(memories),flush=True)
 atomic(out/'DONE.json',{'memories':len(memories),'calls':len(list((out/'call_cache').glob('*.json')))})
def finalize(a):
 from transformers import AutoTokenizer
 root=Path(a.output);records=json.loads((root/'selection.json').read_text());writer=root.parent/'writer'
 memories={r['request_id']:r for r in json.loads((writer/'memories.json').read_text())};assert len(memories)==len(records)==64
 tok=AutoTokenizer.from_pretrained(a.model_path,local_files_only=True);cases=[]
 for r in records:
  variants=dict(r['variants']);variants['retrieved_summary128']=memories[r['request_id']]['text']
  for name,memory in variants.items():
   c=deepcopy(r['base_case']);c.update(method=name,experiment='E3',memory=name,memory_text=memory,memory_payload_tokens=len(tok.encode(memory,add_special_tokens=False)),memory_call_ids=[])
   c['memory_origin_request_id']=r['donor_request_id'] if name=='wrong_retrieved_facts128' else r['request_id']
   c['memory_history_sha256']=r['donor_history_sha256'] if name=='wrong_retrieved_facts128' else digest(r['history'])
   if name=='wrong_retrieved_facts128':c['donor_user_id']=r['donor_user_id']
   c['selected_event_indices']=r['selected_event_indices'].get(name,r['selected_event_indices']['retrieved_facts128'])
   c['retrieval_seconds']=r['selection_seconds'];c['memory_cap']=64 if name.endswith('64') else 128
   for stage in ('build','update'):
    for direction in ('input','output'):c[f'memory_{stage}_{direction}']=0
   if name=='retrieved_summary128':
    m=memories[r['request_id']];c.update(memory_build_input=m['build_input'],memory_build_output=m['build_output'],memory_call_ids=[m['writer_call_id']],writer_hit_cap=m['hit_output_cap'])
   old=c['messages'][1]['content'];request=old.split('\nPersonal memory:\n',1)[0];payload=old.split('\nCandidates:\n',1)[1]
   c['messages'][1]['content']=request+'\nPersonal memory:\n'+memory+'\nCandidates:\n'+payload
   assert c['memory_payload_tokens']<=c['memory_cap'];cases.append(c)
 dump(root/'cases.json',cases);manifest=json.loads((root/'selection_manifest.json').read_text());manifest.update(cases_sha256=digest(cases),cases=len(cases),writer_memories_sha256=digest(list(memories.values())))
 dump(root/'manifest.json',manifest);print('Prepared',len(cases),'reader cases',flush=True)
def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','write','finalize']);p.add_argument('--output',default='runs/mechanism_v2/prepared');p.add_argument('--model-path',default='data/models/Qwen2.5-3B-Instruct');p.add_argument('--device',default='cuda:0');a=p.parse_args();{'select':select,'write':write,'finalize':finalize}[a.stage](a)
if __name__=='__main__':main()
