#!/usr/bin/env python3
"""Target-blind head profiling, continuous probes, and reserved-user rankings."""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse, collections, json, math, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_feature_salience_v10 import SYSTEM,prompt,positions,parse_ranking,read,sha,digest,write,freeze
DELTA=math.log(2)
SCREEN_ARMS=['sham','Aplus','Bplus']
LIST_ARMS=['selected4_sham','selected4_Aplus','selected4_Bplus','repeat_A','repeat_B']

def append(path,row):
 with Path(path).open('a') as f:
  f.write(json.dumps(row,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def rows(path):
 return [json.loads(s) for s in Path(path).read_text().splitlines() if s] if Path(path).exists() else []
def spec(name,layers,heads=None):return dict(id=name,layers=list(layers),heads=heads)
def arm_parameters(arm):
 feature='B' if arm.endswith(('Bplus','Bminus','_B')) else 'A'
 delta=-DELTA if arm.endswith('minus') else DELTA if arm.endswith('plus') else 0.
 if arm=='history_plus':feature='history'
 return feature,delta,arm if arm.startswith('repeat_') else 'plain'

def prepare(args):
 from transformers import AutoTokenizer,AutoConfig
 from personal_rec.choice_probe import build_choice_scheme,validate_prompt_boundary
 tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
 mc=AutoConfig.from_pretrained(args.model,local_files_only=True)
 if (mc.num_hidden_layers,mc.num_attention_heads)!=(28,28):raise ValueError('Expected existing Qwen 28 layers/28 heads')
 scheme=build_choice_scheme(tok);views={}
 for cohort in ['development','validation']:
  for c in read(args.prepared/(cohort+'_views.json')):
   if c['request_id'] in views:raise ValueError('Duplicate view')
   v=dict(request_id=c['request_id'],source_request_id=c['source_request_id'],user_id=c['user_id'],domain=c['domain'],
    cohort=cohort,aliases=c['candidate_aliases'],candidates=c['candidates'],features=c['features'],direct_ranking=c['direct_ranking'][:10],texts={})
   if len(v['candidates'])!=50 or len(set(v['aliases'].values()))!=50:raise ValueError('Invalid candidate pool')
   for kind in ['plain','repeat_A','repeat_B']:
    user,start=prompt(c,kind)
    text=tok.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=user)],tokenize=False,add_generation_prompt=True)
    if text.count(user)!=1:raise ValueError('Ambiguous history offset')
    ids=tok(text,add_special_tokens=False)['input_ids']
    if len(ids)>6144:raise ValueError('Overlong selected view '+c['request_id'])
    validate_prompt_boundary(tok,text,ids,scheme)
    offset=text.index(user)+start
    pp={f:positions(tok,text,offset,c['features'][f]['spans']) for f in ['A','B']}
    pp['history']=positions(tok,text,offset,c['all_history_metadata_spans'])
    v['texts'][kind]=dict(input_ids=ids,prompt=text,prompt_sha256=digest(text),
     input_ids_sha256=digest(json.dumps(ids,separators=(',',':'))),token_positions=pp,input_tokens=len(ids))
   views[v['request_id']]=v
 users={s:{v['user_id'] for v in views.values() if v['cohort']==s} for s in ['development','validation']}
 if users['development']&users['validation']:raise ValueError('User overlap')
 for cohort in users:
  counts=collections.Counter(v['user_id'] for v in views.values() if v['cohort']==cohort)
  if not counts or set(counts.values())!={2}:raise ValueError('Expected two views per user')
 files=[Path(__file__).resolve(),ROOT/'scripts/run_feature_salience_v10.py',ROOT/'personal_rec/attention_steering.py',ROOT/'personal_rec/choice_probe.py']
 config=dict(schema='attention-heads-v11-v1',model=args.model.name,
  model_manifest_sha256=sha(ROOT/'runs/local_qwen25_7b_v1/model_manifest_v4.json'),model_config_sha256=sha(args.model/'config.json'),
  scripts_sha256={str(p.relative_to(ROOT)):sha(p) for p in files},
  prepared_sha256={f:sha(args.prepared/f) for f in ['development_views.json','validation_views.json','manifest.json']},
  users={s:len(u) for s,u in users.items()},views=len(views),scheme=scheme,delta=DELTA,max_input_tokens=6144,
  stages='7 four-layer blocks; best block four layers; best layer 28 individual query heads',
  selection='Maximum signed mean D_q after averaging views within user; config ID tie-break; no targets',
  primary_metric='sum_i (I_A/nA-I_B/nB)*(q_Aplus_i-q_Bplus_i), raw two-digit-prefix probabilities normalized over 50 candidates',
  top_k=4,negative_scores_retained=True,list_arms=LIST_ARMS,
  validation_probe_families=['selected4 +/-','selected1 +','last4 +','repeat_A/B','history_plus'],
  numerical_sensitivity=dict(users=sorted(users['validation'],key=lambda u:digest('v11-numerical|'+u))[:8],
   selection='First eight validation users by SHA256(v11-numerical|user_id), both views; no outcomes',
   arms=['selected4_sham','selected4_Aplus','selected4_Bplus'],
   stages={'sensitivity_independent':dict(mode='independent',closed=False),'sensitivity_closed':dict(mode='cached',closed=True)}),
  decoding=dict(do_sample=False,max_new_tokens=128,seed=20261109),attention_implementation='sdpa',dtype='bfloat16',repetition_penalty=1.05,
  limitations=['Validation users were used in v8, but do not participate in v11 head selection; not pristine study holdout.',
   'q measures a fixed two-digit first-item prefix, not full JSON validity or listwise exposure.',
   'Lexical features and longer-history eligibility; not natural-summary mediation.',
   'Selected4 is primary; selected1 and last4 are prespecified secondary comparisons.'])
 args.output.mkdir(parents=True,exist_ok=True)
 freeze(args.output/'config.json',config);freeze(args.output/'views.json',list(views.values()))
 freeze(args.output/'preflight.json',dict(status='ready',config_sha256=sha(args.output/'config.json'),
  views_sha256=sha(args.output/'views.json'),labels_accessed=False,users=config['users'],
  max_input_tokens=max(t['input_tokens'] for v in views.values() for t in v['texts'].values())))
 print(json.dumps(dict(status='ready',users=config['users'],views=len(views))),flush=True)
 return config,views

class CallLimit(Exception):pass

class Experiment:
 def __init__(self,args,config,views):
  import torch,transformers
  from transformers import AutoModelForCausalLM,AutoTokenizer
  self.args,self.config,self.views=args,config,views;self.out=args.output
  self.config_hash=sha(self.out/'config.json')
  self.probes=self.load_records('probe_predictions.jsonl');self.lists=self.load_records('list_predictions.jsonl')
  self.new_calls=0;self.start=time.monotonic()
  if not torch.cuda.is_available():raise RuntimeError('Requires an existing authorized GPU pod')
  torch.set_num_threads(4);torch.manual_seed(20261109);torch.cuda.manual_seed_all(20261109)
  self.model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
  self.tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
  freeze(self.out/'runtime.json',dict(torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),
   model_class=type(self.model).__name__,generation_config=self.model.generation_config.to_dict(),config_sha256=self.config_hash))
 def load_records(self,filename):
  result={}
  for p in rows(self.out/filename):
   if p['key'] in result or p['config_sha256']!=self.config_hash:raise ValueError('Duplicate/mixed results')
   result[p['key']]=p
  return result
 def start_call(self,kind,stage,cfg,view,arm):
  if self.args.limit_new_calls and self.new_calls>=self.args.limit_new_calls:raise CallLimit()
  row=dict(key='|'.join([kind,stage,cfg['id'],view['request_id'],arm]),kind=kind,stage=stage,configuration=cfg,
   request_id=view['request_id'],source_request_id=view['source_request_id'],user_id=view['user_id'],domain=view['domain'],cohort=view['cohort'],
   arm=arm,config_sha256=self.config_hash,started_utc=datetime.now(timezone.utc).isoformat(),labels_accessed=False)
  append(self.out/'attempts.jsonl',dict(row,status='started'));return row
 def fail_call(self,row,exc,t0):
  append(self.out/'attempts.jsonl',dict(key=row['key'],status='failed',config_sha256=self.config_hash,error_type=type(exc).__name__,
   error=str(exc),partial_probe_counts=getattr(exc,'choice_probe_counts',None),wall_seconds=time.monotonic()-t0))
 def end_call(self,row,filename,records):
  append(self.out/filename,row);append(self.out/'attempts.jsonl',dict(key=row['key'],status='completed',config_sha256=self.config_hash,wall_seconds=row['wall_seconds']))
  records[row['key']]=row;self.new_calls+=1
  progress=dict(status='running',probes=len(self.probes),lists=len(self.lists),newly_executed=self.new_calls,
   stage=row['stage'],configuration=row['configuration']['id'],arm=row['arm'],elapsed_seconds=time.monotonic()-self.start)
  write(self.out/'progress.json',progress)
  if self.new_calls%16==0:print(json.dumps(progress),flush=True)
 def probe(self,stage,cfg,view,arm,mode='cached',closed=False):
  import torch
  from personal_rec.choice_probe import score_choices
  key='|'.join(['probe',stage,cfg['id'],view['request_id'],arm])
  if key in self.probes:return self.probes[key]
  row=self.start_call('probe',stage,cfg,view,arm);feature,delta,kind=arm_parameters(arm);t=view['texts'][kind]
  t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
  try:
   result=score_choices(self.model,t['input_ids'],self.config['scheme'],token_positions=t['token_positions'][feature],
    layers=cfg['layers'],heads=cfg['heads'],delta=delta,force_bias=True,repetition_penalty=1.05,audit_probabilities=True,mode=mode,closed=closed)
   if result['counts']['model_forward_calls']!=(57 if closed else 7):raise ValueError('Unexpected probe call count')
   for flavor in ['raw','processed']:
    q=result[flavor]['probabilities']
    if set(q)!=set(view['aliases'].values()) or abs(sum(q.values())-1)>1e-5:raise ValueError('Invalid candidate probabilities')
   for check in result['attention_audit']['probability_checks']:
    if check['mass_identity_abs_error']>1e-5 or check['blocked_probability_after']>1e-7:raise ValueError('Attention audit failed')
  except Exception as exc:self.fail_call(row,exc,t0);raise
  row.update(probe=result,mode=mode,closed=closed,delta=delta,feature=feature,text_kind=kind,prompt_sha256=t['prompt_sha256'],input_ids_sha256=t['input_ids_sha256'],
   input_tokens=t['input_tokens'],selected_token_count=len(t['token_positions'][feature]),wall_seconds=time.monotonic()-t0,
   peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated())
  self.end_call(row,'probe_predictions.jsonl',self.probes);return row
 def generation(self,cfg,view,arm):
  import torch
  from personal_rec.attention_steering import steering_context
  key='|'.join(['list','validation_lists',cfg['id'],view['request_id'],arm])
  if key in self.lists:return self.lists[key]
  row=self.start_call('list','validation_lists',cfg,view,arm);feature,delta,kind=arm_parameters(arm);t=view['texts'][kind]
  t0=time.monotonic();ids=torch.tensor([t['input_ids']],dtype=torch.long,device='cuda')
  try:
   with torch.inference_mode(),steering_context(self.model,t['token_positions'][feature],layers=cfg['layers'],heads=cfg['heads'],delta=delta,force_bias=True) as audit:
    result=self.model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=128,use_cache=True,pad_token_id=self.tok.eos_token_id)
   outputs=result[0,len(t['input_ids']):].tolist();response=self.tok.decode(outputs,skip_special_tokens=True)
   ranking,normalized,error=parse_ranking(response,list(view['aliases'].values()));inverse={v:k for k,v in view['aliases'].items()}
   native=[inverse[a] for a in ranking] if ranking is not None else view['direct_ranking']
   for check in audit['probability_checks']:
    if check['mass_identity_abs_error']>1e-5 or check['blocked_probability_after']>1e-7:raise ValueError('Attention audit failed')
  except Exception as exc:self.fail_call(row,exc,t0);raise
  eos=self.model.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos or []
  row.update(ranking=native,ranking_aliases=ranking,response=response,output_token_ids=outputs,valid_output=ranking is not None,
   alias_normalized=normalized,parse_error=error,fallback_used=ranking is None,fallback_policy='fixed_full_cf_top10',
   input_tokens=t['input_tokens'],output_tokens=len(outputs),prompt_sha256=t['prompt_sha256'],input_ids_sha256=t['input_ids_sha256'],
   truncated=len(outputs)>=128 and outputs[-1] not in eos,delta=delta,feature=feature,attention_audit=audit,wall_seconds=time.monotonic()-t0)
  self.end_call(row,'list_predictions.jsonl',self.lists);return row
 def cohort_views(self,cohort):
  return sorted([v for v in self.views.values() if v['cohort']==cohort],key=lambda v:digest('v11-order|'+v['request_id']))
 def select(self,stage,configs):
  # This function accepts no target labels or quality scores.
  table=[]
  for cfg in configs:
   by_user=collections.defaultdict(list)
   for v in self.cohort_views('development'):
    results={}
    for arm in sorted(SCREEN_ARMS,key=lambda a:digest(stage+cfg['id']+v['request_id']+a)):
     results[arm]=self.probe(stage,cfg,v,arm)
    a,b=(set(v['features'][f]['candidate_match_ids']) for f in ['A','B'])
    qa=results['Aplus']['probe']['raw']['probabilities'];qb=results['Bplus']['probe']['raw']['probabilities']
    d=sum(((item in a)/len(a)-(item in b)/len(b))*(qa[v['aliases'][item]]-qb[v['aliases'][item]]) for item in v['candidates'])
    by_user[v['user_id']].append(d)
   means={u:statistics.fmean(values) for u,values in by_user.items()}
   table.append(dict(configuration=cfg,mean_D_q=statistics.fmean(means.values()),per_user=means))
  table.sort(key=lambda r:(-r['mean_D_q'],r['configuration']['id']))
  result=dict(stage=stage,ordered_scores=table,winner=table[0]['configuration'],labels_accessed=False,config_sha256=self.config_hash,criterion=self.config['selection'])
  freeze(self.out/(stage+'_selection.json'),result)
  print(json.dumps(dict(stage=stage,winner=result['winner'],mean_D_q=table[0]['mean_D_q'])),flush=True)
  return result
 def execute(self):
  blocks=[spec(f'block_{i:02d}_{i+3:02d}',range(i,i+4)) for i in range(0,28,4)]
  block=self.select('screen_blocks',blocks)['winner']
  layers=[spec(f'layer_{i:02d}',[i]) for i in block['layers']]
  layer=self.select('screen_layers',layers)['winner']['layers'][0]
  heads=[spec(f'layer_{layer:02d}_head_{h:02d}',[layer],[h]) for h in range(28)]
  selected=self.select('screen_heads',heads)
  four=sorted(row['configuration']['heads'][0] for row in selected['ordered_scores'][:4])
  primary=spec('selected4',[layer],four);single=spec('selected1',[layer],selected['winner']['heads']);reference=spec('last4',range(24,28))
  freeze(self.out/'selected_configuration.json',dict(primary=primary,secondary=single,reference=reference,config_sha256=self.config_hash,
   head_selection_predictions_sha256=digest(json.dumps([p for p in self.probes.values() if p['stage'].startswith('screen_')],sort_keys=True)),
   labels_accessed=False,validation_seen_during_selection=False))
  if self.args.phase=='screen':return 'screen_completed'
  validation=[]
  families=[(primary,['selected4_sham','selected4_Aplus','selected4_Bplus','selected4_Aminus','selected4_Bminus','repeat_A','repeat_B','history_plus']),
   (single,['selected1_sham','selected1_Aplus','selected1_Bplus']),(reference,['last4_sham','last4_Aplus','last4_Bplus'])]
  for cfg,arms in families:validation.extend((cfg,v,arm) for v in self.cohort_views('validation') for arm in arms)
  validation.sort(key=lambda t:(digest('v11-val|'+t[1]['request_id']),digest(t[0]['id']+t[2])))
  for cfg,v,arm in validation:self.probe('validation',cfg,v,arm)
  sensitivity=self.config['numerical_sensitivity']
  for stage,settings in sensitivity['stages'].items():
   for v in self.cohort_views('validation'):
    if v['user_id'] not in sensitivity['users']:continue
    for arm in sorted(sensitivity['arms'],key=lambda a:digest(stage+v['request_id']+a)):
     self.probe(stage,primary,v,arm,**settings)
  if self.args.phase=='probes':return 'probes_completed'
  for v in self.cohort_views('validation'):
   for arm in sorted(LIST_ARMS,key=lambda a:digest('list|'+v['request_id']+a)):self.generation(primary,v,arm)
  write(self.out/'INFERENCE_DONE.json',dict(status='completed',probes=len(self.probes),lists=len(self.lists),config_sha256=self.config_hash,
   probe_predictions_sha256=sha(self.out/'probe_predictions.jsonl'),list_predictions_sha256=sha(self.out/'list_predictions.jsonl'),labels_accessed=False))
  return 'completed'

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--prepared',type=Path,default=ROOT/'runs/attention_heads_v11/prepared')
 p.add_argument('--model',type=Path,default=ROOT/'data/models/Qwen2.5-7B-Instruct')
 p.add_argument('--output',type=Path,default=ROOT/'runs/attention_heads_v11/pilot_v1')
 p.add_argument('--prepare-only',action='store_true')
 p.add_argument('--phase',choices=['screen','probes','all'],default='all')
 p.add_argument('--limit-new-calls',type=int,default=0)
 args=p.parse_args();config,views=prepare(args)
 if args.prepare_only:return
 if (args.output/'INFERENCE_DONE.json').exists():print('already_complete',flush=True);return
 experiment=Experiment(args,config,views)
 try:status=experiment.execute()
 except CallLimit:status='partial_limit'
 write(args.output/'progress.json',dict(status=status,probes=len(experiment.probes),lists=len(experiment.lists),newly_executed=experiment.new_calls,
  elapsed_seconds=time.monotonic()-experiment.start))
 print(status,flush=True)
if __name__=='__main__':main()
