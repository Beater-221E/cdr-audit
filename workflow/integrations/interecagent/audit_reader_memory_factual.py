"""Independent label-free LE factual memory, tool, prompt, and call audit."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from reader_memory_core import canonical, digest, strict_ranking

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/interecagent_reproduction/reader_memory_dev32_factual_v1'
BASE=ROOT/'runs/interecagent_reproduction/reader_memory_dev32_v2'
FIX=ROOT/'runs/interecagent_reproduction/reader_memory_dev32_v1/fixture'
def read(path): return json.loads(path.read_text())

def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('--stage',choices=['preflight','smoke','full'],required=True); args=p.parse_args()
 expected_n={'preflight':0,'smoke':8,'full':64}[args.stage]
 rows=read(FIX/'requests.json'); by_id={r['request_id']:r for r in rows}; by_key={digest(r['request_id'])[:24]:r for r in rows}
 memories=list(RUN.glob('shard?/memories/*.json')); tools=list(RUN.glob('shard?/tool_payloads/*.json')); prompts=list(RUN.glob('shard?/preflight_prompts/*.json')); results=list(RUN.glob('shard?/results/*.json'))
 assert len(rows)==len(by_id)==len(by_key)==32
 assert (len(memories),len(tools),len(prompts),len(results))==(32,64,64,expected_n)
 assert not list(RUN.glob('shard?/summaries/*.json'))
 memory_by_id={}; memory_checks=[]; tool_checks=[]
 for path in memories:
  m=read(path); row=by_id[m['request_id']]; facts=row['history_facts']
  assert all({'fact_id','title','rating','source','timestamp'}<=set(f) for f in facts)
  selected=sorted(facts,key=lambda f:(f['timestamp'],f['fact_id']))[-6:]
  expected={'history_interaction_count':len(facts),'rating_counts_over_all_history':dict(Counter(str(float(f['rating'])) for f in facts)),
   'most_recent_history_interactions_chronological':[{'title':f['title'],'rating':float(f['rating']),'source':f['source'],'date_utc':datetime.fromtimestamp(f['timestamp'],timezone.utc).date().isoformat()} for f in selected]}
  assert m['source_fact_ids']==[f['fact_id'] for f in facts] and m['excerpt_source_fact_ids']==[f['fact_id'] for f in selected]
  assert m['rendered_content']==expected and m['memory_text']==canonical(expected) and m['memory_sha256']==digest(expected)
  assert m['history_facts_sha256']==row['history_facts_sha256']==digest(facts)
  assert m['construction_llm_calls']==0 and m['construction_usage']==dict(prompt_tokens=0,completion_tokens=0,total_tokens=0)
  assert all(f['timestamp']<row['prediction_timestamp'] for f in selected)
  memory_by_id[row['request_id']]=m
  memory_checks.append(dict(request_id=row['request_id'],history_n=len(facts),excerpt_n=len(selected),all_bindings_exact=True))
 assert len(memory_by_id)==32
 for path in tools:
  tool=read(path); assert tool==read(BASE/path.relative_to(RUN)),(str(path),'tool changed')
  key,order,_=path.name.split('.'); row=by_key[key]
  assert tool['exposed_count']==50 and {x['id'] for x in tool['records']}==set(row['candidate_aliases'].values())
  assert tool['history_sha256']==row['history_sha256']
  tool_checks.append(dict(request_id=row['request_id'],order=order,entire_tool_json_exact_v2_match=True))
 assert len({(x['request_id'],x['order']) for x in tool_checks})==64
 for path in prompts:
  payload=read(path); key,order,arm,_=path.name.split('.'); assert arm=='LE'; row=by_key[key]
  base_dir=BASE/path.relative_to(RUN).parts[0]; old_result=read(base_dir/'results'/(key+'.'+order+'.L0.json'))
  old=read(base_dir/'calls'/(old_result['client_call_id']+'.started.json'))['payload']
  assert {k:v for k,v in payload.items() if k!='messages'}=={k:v for k,v in old.items() if k!='messages'}
  assert payload['messages'][0]==old['messages'][0] and len(payload['messages'])==len(old['messages'])==2
  assert payload['messages'][1]['role']==old['messages'][1]['role']
  split_m='\n\nUser memory:\n'; split_t='\n\nActual recommendation tool output (all 50 candidates):\n'
  a=old['messages'][1]['content']; b=payload['messages'][1]['content']
  assert a.split(split_m,1)[0]==b.split(split_m,1)[0] and a.split(split_t,1)[1]==b.split(split_t,1)[1]
  assert b.split(split_m,1)[1].split(split_t,1)[0]==memory_by_id[row['request_id']]['memory_text']
 invalid=[]; pairs=set()
 for path in results:
  x=read(path); rid,order=x['request_id'],x['order']; assert (rid,order) not in pairs; pairs.add((rid,order)); row=by_id[rid]; m=memory_by_id[rid]
  assert x['arm']=='LE' and x['summary_call_id'] is None and x['memory_sha256']==m['memory_sha256']
  assert x['source_fact_ids']==m['source_fact_ids'] and x['excerpt_source_fact_ids']==m['excerpt_source_fact_ids']
  assert x['history_facts_sha256']==row['history_facts_sha256'] and x['candidate_pool_sha256']==row['candidate_pool_sha256']
  prompt=read(path.parent.parent/'preflight_prompts'/path.name); assert x['prompt_sha256']==digest(prompt['messages'])
  parsed=strict_ranking(x['raw_response'],set(row['candidate_aliases'].values()))
  if x['finish_reason']=='length': parsed['errors'].append('truncated_reader_output'); parsed['valid']=False
  assert parsed==x['parse'] and x['strict_ranking_aliases']==(parsed['ranking'] if parsed['valid'] else [])
  assert x['deployed_ranking_aliases']==(parsed['ranking'] if parsed['valid'] else x['cf_ranking_aliases'][:10])
  call=read(path.parent.parent/'calls'/(x['client_call_id']+'.result.json')); assert x['usage']==call['usage']
  if not parsed['valid']: invalid.append(dict(request_id=rid,order=order,errors=parsed['errors']))
 assert len({rid for rid,_ in pairs})*2==expected_n
 starts=list(RUN.glob('shard?/calls/*.started.json')); calls=list(RUN.glob('shard?/calls/*.result.json')); assert len(starts)==len(calls)==expected_n
 for path in calls:
  x=read(path); assert x['status']=='ok' and x['phase']=='query'; u=x['usage']; assert u['total_tokens']==u['prompt_tokens']+u['completion_tokens']
 for path in RUN.glob('shard?/manifest.json'):
  config=read(path)['configuration']; assert config['arms']==['LE'] and config['summary_max_tokens']==0
  for source,h in config['source_hashes'].items(): assert hashlib.sha256((ROOT/source).read_bytes()).hexdigest()==h
 report=dict(status='passed',stage=args.stage,memories=32,tool_outputs_exactly_equal_to_v2=64,reader_prompts_checked=64,reader_system_request_tool_context_and_parameters_unchanged=True,observed_query_calls=len(calls),observed_memory_calls=0,reader_rows=len(results),reader_invalid=invalid,memory_checks=sorted(memory_checks,key=lambda x:x['request_id']),tool_checks=tool_checks,audit_llm_calls=0,labels_read=False,interpretation='LE changes selection and presentation including hiding noncandidate item IDs; deterministic factual control, not generated preference summary or single-factor intervention.')
 out=ROOT/'reports/interecagent_reproduction'/('reader_memory_dev32_factual_v1_'+args.stage+'_audit.json')
 with out.open('x') as f: json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
 print(json.dumps({k:v for k,v in report.items() if k not in ['memory_checks','tool_checks']}))

if __name__=='__main__': main()
