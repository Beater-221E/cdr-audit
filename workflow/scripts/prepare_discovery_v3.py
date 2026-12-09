#!/usr/bin/env python3
"""Freeze D1 state reliability and D2 metadata semantics before new inference."""
import argparse,json,hashlib,random,sys
from copy import deepcopy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.cf import RankingTool
from personal_rec.run import dump,digest,item_text
from personal_rec.metrics import ranking_metrics

def read(p):return json.loads(Path(p).read_text())
def main():
 from transformers import AutoTokenizer
 p=argparse.ArgumentParser();p.add_argument('--output',default='runs/discovery_v3/llm/prepared');a=p.parse_args()
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 if (out/'manifest.json').exists():raise FileExistsError('Use fresh prepared output')
 tok=AutoTokenizer.from_pretrained('data/models/Qwen2.5-3B-Instruct',local_files_only=True);count=lambda x:len(tok.encode(x,add_special_tokens=False))
 old=read('runs/attribution_v1/prepared/cases.json');old={(c['request_id'],c['method']):c for c in old}
 requests=read('runs/attribution_v1/prepared/requests.json');byid={q['id']:q for q in requests}
 controls={r['request_id']:r for r in read('runs/attribution_v1/prepared/controls.json')}
 facts={r['request_id']:r for r in read('runs/mechanism_v2/prepared_e3/selection.json')}
 items=read('runs/study/prepared/items.json');cf=RankingTool.load('runs/study/prepared/cf.npz');content=RankingTool.load('runs/study/prepared/content.npz')
 import numpy as np
 pop=np.load('runs/study/prepared/popularity.npy');popmap=dict(zip(cf.item_ids,pop.tolist()))
 new=[];reused=[];direct=[];states=[];checks=0
 def finish(c):
  c['candidate_payload_tokens']=count(c['messages'][1]['content'].split('\nCandidates:\n',1)[1]);c['memory_payload_tokens']=count(c['memory_text'])
  c['prepared_input_tokens']=count(tok.apply_chat_template(c['messages'],tokenize=False,add_generation_prompt=True));assert c['prepared_input_tokens']+61<=2400
  c['prompt_messages_sha256']=digest(c['messages']);return c
 assert len(pop)==len(cf.item_ids)
 for q in requests:
  base=old[q['id'],'random_minmax_none'];summary=old[q['id'],'random_minmax_correct'];shown=base['visible_ids']
  donor=byid[controls[q['id']]['donor_request_id']];cut=q['target_timestamp']-180*86400
  histories={'clean':q['history'],'lag180':[e for e in q['history'] if e['timestamp']<cut],'wrong':donor['history']}
  state_record={'request_id':q['id'],'cutoff':cut,'own_events':len(q['history']),'lag_events':len(histories['lag180']),'lag_changed':histories['lag180']!=q['history'],'lag_empty':not histories['lag180'],'donor_request_id':donor['id']}
  states.append(state_record)
  fresh_content=[r['item_id'] for r in content.rank_candidates(q['history'],shown)];content_rank={i:k+1 for k,i in enumerate(fresh_content)}
  for state,history in histories.items():
   assert all(e['timestamp']<q['target_timestamp'] for e in history)
   scored=cf.rank_candidates(history,shown);scores={r['item_id']:r['score'] for r in scored};low=min(scores.values());high=max(scores.values())
   visible=[dict(r,score=scores[r['item_id']],normalized_score=(scores[r['item_id']]-low)/(high-low) if high>low else 0.,display_score=f"{(scores[r['item_id']]-low)/(high-low):.6f}" if high>low else '0.000000') for r in base['visible_scores']]
   payload='\n'.join(r['alias']+' | score='+r['display_score']+' | '+item_text(items[r['item_id']]) for r in visible)
   if state=='clean':assert payload==base['messages'][1]['content'].split('\nCandidates:\n',1)[1]
   ordering=[r['item_id'] for r in scored];state_rank={i:k+1 for k,i in enumerate(ordering)}
   pop_order=sorted(shown,key=lambda i:(-scores[i],-popmap[i],i))
   fusion=sorted(shown,key=lambda i:(-(1/(60+state_rank[i])+1/(60+content_rank[i])),i))
   for name,ranking in [('direct',ordering),('pop_tiebreak',pop_order),('rrf_fresh_content',fusion)]:
    direct.append({'request_id':q['id'],'user_id':q['user_id'],'target_id':q['target_id'],'method':f'd1_{state}_{name}','ranking':ranking[:10],'input_tokens':0,'output_tokens':0,**ranking_metrics(ranking[:10],q['target_id'],10)})
   for memory in ['none','facts','summary']:
    c=deepcopy(summary if memory=='summary' else base);text='' if memory=='none' else summary['memory_text'] if memory=='summary' else facts[q['id']]['variants']['recent_facts128']
    c.update(method=f'd1_{state}_{memory}',experiment='D1',memory=memory,memory_text=text,tool_state=state,tool_state_history_sha256=digest(history),tool_state_events=len(history),tool_state_origin=donor['id'] if state=='wrong' else q['id'],visible_scores=deepcopy(visible),lag_changed=state_record['lag_changed'],lag_empty=state_record['lag_empty'])
    if memory=='facts':c.update(memory_origin_request_id=q['id'],selected_event_indices=facts[q['id']]['selected_event_indices']['recent_facts128'])
    c['messages'][1]['content']=q['request']+'\nPersonal memory:\n'+(text or 'None supplied.')+'\nCandidates:\n'+payload
    if state=='clean' and memory in ['none','summary']:
     c['reuse_run']='runs/attribution_v1';c['reuse_method']='random_minmax_none' if memory=='none' else 'random_minmax_correct';assert c['messages']==old[q['id'],c['reuse_method']]['messages'];reused.append(finish(c))
    else:new.append(finish(c))
    assert c['visible_ids']==base['visible_ids'] and c['alias_to_item']==base['alias_to_item'];checks+=1
 sources={'AA':('runs/attribution_v1','cf_minmax_none'),'AB':('runs/mechanism_v2/backend_interface','cf_sasrec_minmax_none'),'BB':('runs/mechanism_v2/backend_followup','sasrec_sasrec_minmax_none'),'BA':('runs/mechanism_v2/provenance_cross','sasrec_cf_minmax_none')}
 source_cases={pair:{c['request_id']:c for c in read(Path(root)/'prepared/cases.json') if c['method']==method} for pair,(root,method) in sources.items()}
 for q in requests:
  ids=sorted(old[q['id'],'cf_minmax_none']['visible_ids']);random.Random(int(digest([q['id'],'metadata-derangement-v3'])[:12],16)).shuffle(ids)
  permutation={item:ids[(j+1)%len(ids)] for j,item in enumerate(ids)};assert all(k!=v for k,v in permutation.items())
  metadata={i:item_text(items[i]) for i in ids}
  for pair,(source_root,source_method) in sources.items():
   base=source_cases[pair][q['id']]
   for mode in ['aligned','omitted','permuted']:
    c=deepcopy(base);c.update(method=f'd2_{pair}_{mode}',experiment='D2',order_source=pair[0],score_source=pair[1],metadata_mode=mode,metadata_item_mapping=permutation if mode=='permuted' else {i:i for i in ids})
    lines=[]
    for r in c['visible_scores']:
     line=r['alias']+' | score='+r['display_score']
     if mode!='omitted':line+=' | '+metadata[permutation[r['item_id']] if mode=='permuted' else r['item_id']]
     lines.append(line)
    payload='\n'.join(lines);c['messages'][1]['content']=q['request']+'\nPersonal memory:\nNone supplied.\nCandidates:\n'+payload
    if mode=='aligned':
     assert c['messages']==base['messages'];c.update(reuse_run=source_root,reuse_method=source_method);reused.append(finish(c))
    else:new.append(finish(c))
    assert c['visible_ids']==base['visible_ids'] and c['visible_scores']==base['visible_scores'] and c['alias_to_item']==base['alias_to_item'];checks+=1
 assert len(new)==960 and len(reused)==384 and len({(c['request_id'],c['method']) for c in new+reused})==1344
 dump(out/'cases.json',new);dump(out/'reused_cases.json',reused);dump(out/'requests.json',requests);dump(out/'direct_results.json',direct);dump(out/'states.json',states)
 manifest={'protocol':'discovery-v3','scope':'Exploratory old64; D1 state faults are hypothetical, D2 permutation is synthetic metadata corruption; real heldout interactions unchanged','registry':'reports/discovery_v3/registry.json','new_cases_per_reader':len(new),'reused_cases_per_reader':len(reused),'new_methods':sorted({c['method'] for c in new}),'cases_sha256':digest(new),'reused_cases_sha256':digest(reused),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'checks':checks}
 dump(out/'manifest.json',manifest);print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
