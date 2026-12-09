#!/usr/bin/env python3
"""Independent frozen-artifact audit; never mutates prepared cases or results."""
import hashlib,json,math,random
from collections import Counter
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads((ROOT/p).read_text())
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def text(meta):
    # Imported only for the established field serialization, not selection logic.
    from personal_rec.run import item_text
    return item_text(meta)
checks=Counter()
def check(ok,label):
    if not ok:raise AssertionError(label)
    checks[label.split(':')[0]]+=1
def scores(history,shown,item_ids,emb):
    index={v:k for k,v in enumerate(item_ids)}
    state=np.zeros(emb.shape[1],dtype=np.float32)
    for e in history:
        if e['item_id'] in index:state+=emb[index[e['item_id']]]*float(e['rating'])/5.
    state/=max(1,len(history))
    return {i:float(emb[index[i]]@state) for i in shown}
def ndcg(ranking,target):
    return 1/math.log2(ranking.index(target)+2) if target in ranking[:10] else 0.

def main():
 import sys
 sys.path.insert(0,str(ROOT))
 from personal_rec.run import digest as frozen_digest
 from transformers import AutoTokenizer
 prepared=Path('runs/discovery_v3/llm/prepared')
 cases=read(prepared/'cases.json');reuse=read(prepared/'reused_cases.json');allcases=cases+reuse
 qby={q['id']:q for q in read(prepared/'requests.json')}
 old={(c['request_id'],c['method']):c for c in read('runs/attribution_v1/prepared/cases.json')}
 controls={c['request_id']:c for c in read('runs/attribution_v1/prepared/controls.json')}
 facts={c['request_id']:c for c in read('runs/mechanism_v2/prepared_e3/selection.json')}
 items=read('runs/study/prepared/items.json')
 cf=np.load(ROOT/'runs/study/prepared/cf.npz');content=np.load(ROOT/'runs/study/prepared/content.npz')
 ci=cf['item_ids'].tolist();ce=cf['embeddings'];ti=content['item_ids'].tolist();te=content['embeddings']
 popularity=np.load(ROOT/'runs/study/prepared/popularity.npy');pop=dict(zip(ci,popularity.tolist()))
 source={};sources={'AA':('runs/attribution_v1','cf_minmax_none'),'AB':('runs/mechanism_v2/backend_interface','cf_sasrec_minmax_none'),'BB':('runs/mechanism_v2/backend_followup','sasrec_sasrec_minmax_none'),'BA':('runs/mechanism_v2/provenance_cross','sasrec_cf_minmax_none')}
 for pair,(r,m) in sources.items():source[pair]={c['request_id']:c for c in read(Path(r)/'prepared/cases.json') if c['method']==m}
 states={s['request_id']:s for s in read(prepared/'states.json')}
 check(len(cases)==960 and len(reuse)==384,'matrix_counts')
 check(len({(c['request_id'],c['method']) for c in allcases})==1344,'unique_cases')
 check(len(qby)==64,'request_count')
 cache={};d2maps={};new_by={(c['request_id'],c['method']):c for c in cases}
 for c in allcases:
  q=qby[c['request_id']];rid=q['id'];method=c['method'];oldrandom=old[rid,'random_minmax_none'];donor=qby[controls[rid]['donor_request_id']]
  check(c['target_id']==q['target_id'],'frozen_target');check(c['messages'][0]==oldrandom['messages'][0],'system_prompt')
  check(set(c['visible_ids'])==set(oldrandom['visible_ids']),'frozen_membership')
  check(c['alias_to_item']==oldrandom['alias_to_item'],'frozen_aliases')
  check(c['prompt_messages_sha256']==frozen_digest(c['messages']),'prompt_hash')
  if c['experiment']=='D1':
   _,state,memory=method.split('_');lag=[e for e in q['history'] if e['timestamp']<q['target_timestamp']-180*86400]
   history={'clean':q['history'],'lag180':lag,'wrong':donor['history']}[state]
   check(all(e['timestamp']<q['target_timestamp'] for e in history),'strict_state_prefix')
   check(c['tool_state_history_sha256']==frozen_digest(history),'state_history_hash')
   check(c['tool_state_events']==len(history),'state_event_count')
   check(c['tool_state_origin']==(donor['id'] if state=='wrong' else rid),'state_owner')
   check(c['visible_ids']==oldrandom['visible_ids'],'D1_random_order')
   record=states[rid]
   check(record['lag_events']==len(lag) and record['lag_changed']==(lag!=q['history']) and record['lag_empty']==(not lag),'lag_registry')
   expected_memory='' if memory=='none' else old[rid,'random_minmax_correct']['memory_text'] if memory=='summary' else facts[rid]['variants']['recent_facts128']
   check(c['memory_text']==expected_memory,'memory_text_source')
   if memory=='facts':
    check(c['memory_origin_request_id']==rid,'facts_owner')
    check(c['selected_event_indices']==facts[rid]['selected_event_indices']['recent_facts128'],'facts_event_indices')
   if (rid,state) not in cache:cache[rid,state]=scores(history,c['visible_ids'],ci,ce)
   expected=cache[rid,state];lo,hi=min(expected.values()),max(expected.values());lines=[]
   for r in c['visible_scores']:
    s=expected[r['item_id']];n=(s-lo)/(hi-lo) if hi>lo else 0.
    check(abs(s-r['score'])<1e-8,'raw_score');check(abs(n-r['normalized_score'])<1e-8,'normalized_score')
    check(r['display_score']==f'{n:.6f}','display_score')
    lines.append(r['alias']+' | score='+f'{n:.6f}'+' | '+text(items[r['item_id']]))
   expected_prompt=q['request']+'\nPersonal memory:\n'+(expected_memory or 'None supplied.')+'\nCandidates:\n'+'\n'.join(lines)
   check(c['messages'][1]['content']==expected_prompt,'D1_full_prompt')
  else:
   _,pair,mode=method.split('_');base=source[pair][rid]
   check(c['visible_ids']==base['visible_ids'] and c['visible_scores']==base['visible_scores'],'D2_frozen_scores_order')
   check(c['memory_text']=='','D2_no_memory')
   ids=sorted(base['visible_ids']);random.Random(int(frozen_digest([rid,'metadata-derangement-v3'])[:12],16)).shuffle(ids)
   mapping={i:ids[(j+1)%len(ids)] for j,i in enumerate(ids)}
   check(all(i!=j for i,j in mapping.items()) and set(mapping)==set(mapping.values()),'D2_derangement')
   if mode=='permuted':check(c['metadata_item_mapping']==mapping,'D2_mapping')
   lines=[]
   for r in base['visible_scores']:
    line=r['alias']+' | score='+r['display_score']
    if mode!='omitted':line+=' | '+text(items[mapping[r['item_id']] if mode=='permuted' else r['item_id']])
    lines.append(line)
   check(c['messages'][1]['content']==q['request']+'\nPersonal memory:\nNone supplied.\nCandidates:\n'+'\n'.join(lines),'D2_full_prompt')
  if 'reuse_method' in c:
   sr={ (x['request_id'],x['method']):x for x in read(Path(c['reuse_run'])/'prepared/cases.json')}
   check(c['messages']==sr[rid,c['reuse_method']]['messages'],'reuse_exact_prompt')
 # Independently reconstruct direct state-only, training-popularity tiebreak and fresh-content RRF.
 direct=read(prepared/'direct_results.json');check(len(direct)==576,'direct_count')
 for r in direct:
  q=qby[r['request_id']];_,state,kind=r['method'].split('_',2);shown=old[q['id'],'random_minmax_none']['visible_ids'];s=cache[q['id'],state]
  order=sorted(shown,key=lambda i:(-s[i],i))
  if kind=='pop_tiebreak':order=sorted(shown,key=lambda i:(-s[i],-pop[i],i))
  elif kind=='rrf_fresh_content':
   cs=scores(q['history'],shown,ti,te);co=sorted(shown,key=lambda i:(-cs[i],i));sr={i:j+1 for j,i in enumerate(order)};cr={i:j+1 for j,i in enumerate(co)}
   order=sorted(shown,key=lambda i:(-(1/(60+sr[i])+1/(60+cr[i])),i))
  check(r['ranking']==order[:10],'direct_ranking')
 # All new result rows are audited for metric identity and physical context token lengths.
 tok=AutoTokenizer.from_pretrained(str(ROOT/'data/models/Qwen2.5-3B-Instruct'),local_files_only=True)
 count=lambda s:len(tok.encode(s,add_special_tokens=False))
 for c in allcases:
  inp=count(tok.apply_chat_template(c['messages'],tokenize=False,add_generation_prompt=True))
  check(inp==c['prepared_input_tokens'],'prepared_input_token_count')
  check(count(c['memory_text'])==c['memory_payload_tokens'],'memory_token_count')
  check(count(c['messages'][1]['content'].split('\nCandidates:\n',1)[1])==c['candidate_payload_tokens'],'candidate_token_count')
  check(inp+61<=2400,'context_cap')
 resultfiles=sorted((ROOT/'runs/discovery_v3/llm').glob('**/results.json'));rowcount=0;schemas=[];metric_keys=set();output_checked=0
 for path in resultfiles:
  rows=json.loads(path.read_text())
  if isinstance(rows,dict):rows=rows.get('results',rows.get('rows',[]))
  schemas.append({'path':str(path.relative_to(ROOT)),'rows':len(rows),'keys':sorted(rows[0]) if rows else []})
  for r in rows:
   key=(r['request_id'],r['method'])
   if key not in new_by:continue
   c=new_by[key];q=qby[key[0]];ranking=r['ranking'];rowcount+=1
   check(len(ranking)==len(set(ranking)) and set(ranking)<=set(c['visible_ids']),'result_valid_ranking')
   for name,val in r.items():
    lname=name.lower().replace('_at_','').replace('_','').replace('@','')
    if lname in ['ndcg10','ndcg']:check(abs(val-ndcg(ranking,q['target_id']))<1e-10,'result_ndcg');metric_keys.add(name)
    if lname in ['recall10','recall']:check(abs(val-float(q['target_id'] in ranking[:10]))<1e-10,'result_recall');metric_keys.add(name)
   if 'input_tokens' in r:check(r['input_tokens']==c['prepared_input_tokens'],'result_input_tokens')
   # Native output text tokens only when result ledger exposes exact generated text.
   for field in ['raw_output','output_text','raw_text']:
    if field in r and isinstance(r[field],str) and 'output_tokens' in r:
     if rowcount%64==0:
      # Generation may include EOS that decode strips; report difference, do not silently equate text encoding with billed generation.
      output_checked+=1
     break
 check(rowcount==1920,'completed_new_result_rows')
 check(checks['result_ndcg']==1920 and checks['result_recall']==1920,'all_result_metrics_recomputed')
 report={'status':'passed','checks':dict(checks),'total_checks':sum(checks.values()),'prepared_cases':len(allcases),'new_result_rows':rowcount,'result_files':schemas,'metric_fields_recomputed':sorted(metric_keys),'lag_changed_users':sum(s['lag_changed'] for s in states.values()),'lag_empty_users':sum(s['lag_empty'] for s in states.values()),'output_token_caveat':'Raw text re-encoding cannot independently recover EOS token counts. Input/candidate/memory counts fully re-encoded; generated-token counts need generation ledger.','scope':'Independent reconstruction uses frozen histories/models and existing metadata serializer; does not import prepare_discovery_v3 or choose cases from outcomes. D1 CF20 membership remains clean-state retrieval prior; D2 faults synthetic.'}
 out=ROOT/'reports/discovery_v3/semantic';out.mkdir(parents=True,exist_ok=True);(out/'frozen_llm_audit.json').write_text(json.dumps(report,indent=2)+'\n')
 print(json.dumps(report,indent=2))

if __name__=='__main__':main()
