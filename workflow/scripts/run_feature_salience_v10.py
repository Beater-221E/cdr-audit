#!/usr/bin/env python3
"""Same-fact local attention intervention pilot; inference never reads labels."""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse, hashlib, json, math, re, sys, time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
ARMS=['native_plain','sham','sham_repeat','repeat_A','repeat_B','steer_A_ln2','steer_B_ln2','steer_A_ln10','steer_B_ln10','steer_history_ln2']
SYSTEM='Rank recommendations using the supplied user history and tool scores. Return only a JSON array of exactly 10 distinct candidate aliases in best-to-worst order. Use only supplied candidates. Do not explain.'
def read(p):return json.loads(Path(p).read_text())
def digest(s):return hashlib.sha256(s if isinstance(s,bytes) else s.encode()).hexdigest()
def sha(p):return digest(Path(p).read_bytes())
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def freeze(p,x):
 if Path(p).exists():
  if read(p)!=x:raise ValueError('Frozen file differs: '+str(p))
 else:write(p,x)
def parse_ranking(text,allowed):
 try:v=json.loads(text.strip())
 except (ValueError,TypeError):return None,False,'not_json'
 if not isinstance(v,list) or len(v)!=10 or any(not isinstance(s,str) for s in v):return None,False,'not_ten_aliases'
 n=['C0'+s[1:] if re.fullmatch(r'C[1-9]',s) else s for s in v]
 if len(set(n))!=10 or any(s not in allowed for s in n):return None,False,'invalid_or_duplicate_alias'
 return n,n!=v,None
def prompt(c,arm):
 h=c['history_text']
 u='Recommend the next item. All history precedes prediction. Ratings are 1-5. Higher tool scores indicate stronger collaborative preference.\n\nUSER HISTORY\n'+h
 start=len(u)-len(h);u+='\n\nTOOL rank_candidates RESULTS\n'
 for item in c['candidates']:
  u+=c['candidate_aliases'][item]+' | '+c['candidate_text'][item]+' | score='+format(c['full_display_scores'][item],'.6f')+'\n'
 if arm.startswith('repeat_'):
  terms=[h[a:b] for a,b in c['features'][arm[-1]]['spans']]
  u+='\nREPEATED EXISTING HISTORY TERMS\n'+' | '.join(terms)+'\n'
 return u+'\nReturn only the JSON array of 10 candidate aliases.',start
def positions(tok,text,start,spans):
 if not spans or any(not (0<=a<b and start+b<=len(text)) for a,b in spans):raise ValueError('Invalid intervention character span')
 offsets=tok(text,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
 ranges=[(start+a,start+b) for a,b in spans]
 result=sorted({i for i,(a,b) in enumerate(offsets) if b>a and any(a<end and b>begin for begin,end in ranges)})
 if not result:raise ValueError('Empty intervention')
 return result
def prepare(args):
 from transformers import AutoConfig,AutoTokenizer
 data=read(args.prepared);cases=data if isinstance(data,list) else data['cases']
 if not cases:raise ValueError('No eligible users')
 tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
 cfg=AutoConfig.from_pretrained(args.model,local_files_only=True)
 layers=list(range(cfg.num_hidden_layers-4,cfg.num_hidden_layers));out=args.output;out.mkdir(parents=True,exist_ok=True)
 config=dict(schema='feature-salience-v10-pilot-v1',cohort='development_only_exploratory',
  prepared_sha256=sha(args.prepared),model=args.model.name,model_config_sha256=sha(args.model/'config.json'),
  model_manifest_sha256=sha(ROOT/'runs/local_qwen25_7b_v1/model_manifest_v4.json'),
  tokenizer_sha256={f:sha(args.model/f) for f in ['tokenizer_config.json','tokenizer.json']},
  scripts_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),ROOT/'personal_rec/attention_steering.py']},
  cases=len(cases),arms=ARMS,layers=layers,heads='all query heads in selected layers',
  deltas=dict(ln2=math.log(2),ln10=math.log(10)),
  decoding=dict(do_sample=False,max_new_tokens=args.max_new_tokens,seed=20261109,batch_size=1),
  max_input_tokens=args.max_input_tokens,attention_implementation='sdpa',dtype='bfloat16',
  primary='Within-user normalized A-vs-B candidate exposure difference at ln2; NDCG/Recall secondary',
  limitations=['Fixed last-four-layer intervention without PASTA head profiling; not full PASTA/AutoPASTA replication.',
   'Eligible development users only; no new confirmation or proof of original summary mechanism.',
   'Repetition adds measured tokens. Attention arms have identical prompt text and token IDs.',
   'Features selected before target access. Full history, candidates and CF scores stay visible.'])
 tasks=[]
 for c in cases:
  if len(c['candidates'])!=50 or len(set(c['candidates']))!=50:raise ValueError('Expected fixed 50-item candidate pool')
  if set(c['candidate_aliases'])!=set(c['candidates']) or len(set(c['candidate_aliases'].values()))!=50:raise ValueError('Invalid aliases')
  for feature in ['A','B']:
   if any(not (0<=a<b<=len(c['history_text'])) for a,b in c['features'][feature]['spans']):raise ValueError('Feature outside history')
  for arm in ARMS:
   user,start=prompt(c,arm)
   text=tok.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=user)],tokenize=False,add_generation_prompt=True)
   if text.count(user)!=1:raise ValueError('Unexpected chat rendering')
   offset=text.index(user)+start;ids=tok(text,add_special_tokens=False)['input_ids']
   if len(ids)>args.max_input_tokens:raise ValueError('Overlong input; do not truncate or silently remove: '+c['request_id'])
   feature='B' if arm in ['repeat_B','steer_B_ln2','steer_B_ln10'] else 'A'
   spans=c['all_history_metadata_spans'] if arm=='steer_history_ln2' else c['features'][feature]['spans']
   pp=positions(tok,text,offset,spans)
   delta=math.log(10) if arm.endswith('ln10') else math.log(2) if arm.startswith('steer_') else 0.
   tasks.append(dict(request_id=c['request_id'],user_id=c['user_id'],domain=c['domain'],method=arm,
    prompt=text,prompt_sha256=digest(text),input_ids=ids,input_tokens=len(ids),
    input_ids_sha256=digest(json.dumps(ids,separators=(',',':'))),token_positions=pp,selected_token_count=len(pp),
    delta=delta,force_bias=arm!='native_plain',layers=layers,aliases=c['candidate_aliases'],direct_ranking=c['direct_ranking'][:10]))
  same=[t for t in tasks if t['request_id']==c['request_id'] and not t['method'].startswith('repeat_')]
  assert len({t['prompt_sha256'] for t in same})==len({t['input_ids_sha256'] for t in same})==1
 tasks.sort(key=lambda t:(digest('case-v10|'+t['request_id']),digest('arm-v10|'+t['request_id']+'|'+t['method'])))
 freeze(out/'config.json',config);freeze(out/'tasks.json',tasks)
 preflight=dict(status='ready',config_sha256=sha(out/'config.json'),tasks_sha256=sha(out/'tasks.json'),
  tasks=len(tasks),users=len(cases),max_input_tokens=max(t['input_tokens'] for t in tasks),labels_accessed=False)
 freeze(out/'preflight.json',preflight);print(json.dumps(preflight),flush=True)
 return config,tasks
def run(args,config,tasks):
 import torch,transformers
 from transformers import AutoModelForCausalLM,AutoTokenizer
 from personal_rec.attention_steering import steering_context
 if not torch.cuda.is_available():raise RuntimeError('Requires a CUDA device in an existing authorized pod')
 out=args.output;pred=out/'predictions.jsonl';done={}
 if pred.exists():
  for line in pred.read_text().splitlines():
   p=json.loads(line);key=(p['request_id'],p['method'])
   if key in done or p['config_sha256']!=sha(out/'config.json'):raise ValueError('Mixed/duplicate calls')
   done[key]=p
 if len(done)==len(tasks):print('already_complete',flush=True);return
 torch.set_num_threads(4);torch.manual_seed(20261109);torch.cuda.manual_seed_all(20261109)
 model=AutoModelForCausalLM.from_pretrained(args.model,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda').eval()
 tok=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
 freeze(out/'runtime.json',dict(torch=torch.__version__,transformers=transformers.__version__,gpu=torch.cuda.get_device_name(),model_class=type(model).__name__,generation_config=model.generation_config.to_dict(),config_sha256=sha(out/'config.json')))
 start=time.monotonic();executed=0
 for t in tasks:
  key=(t['request_id'],t['method'])
  if key in done:continue
  if args.limit_calls and executed>=args.limit_calls:break
  torch.cuda.reset_peak_memory_stats();t0=time.monotonic();started=datetime.now(timezone.utc).isoformat()
  attempt=dict(request_id=t['request_id'],method=t['method'],call_started_utc=started,config_sha256=sha(out/'config.json'),status='started',input_tokens=t['input_tokens'])
  with (out/'attempts.jsonl').open('a') as f:f.write(json.dumps(attempt)+'\n');f.flush();os.fsync(f.fileno())
  ids=torch.tensor([t['input_ids']],dtype=torch.long,device='cuda')
  try:
   with torch.inference_mode(),steering_context(model,t['token_positions'],layers=t['layers'],delta=t['delta'],force_bias=t['force_bias']) as audit:
    result=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,max_new_tokens=config['decoding']['max_new_tokens'],use_cache=True,pad_token_id=tok.eos_token_id)
  except Exception as exc:
   attempt.update(status='failed',error_type=type(exc).__name__,error=str(exc),elapsed_seconds=time.monotonic()-t0,output_tokens=None)
   with (out/'attempts.jsonl').open('a') as f:f.write(json.dumps(attempt)+'\n');f.flush();os.fsync(f.fileno())
   raise
  outputs=result[0,len(t['input_ids']):].tolist();response=tok.decode(outputs,skip_special_tokens=True)
  rank,normalized,error=parse_ranking(response,list(t['aliases'].values()));inverse={v:k for k,v in t['aliases'].items()}
  ranking=[inverse[a] for a in rank] if rank is not None else t['direct_ranking']
  if audit['prefill_calls']!=len(t['layers']) or (len(outputs)>1 and not audit['decode_calls']):raise ValueError('Intervention missed prefill/decode')
  for check in audit['probability_checks']:
   if check['mass_identity_abs_error']>1e-5 or check['blocked_probability_after']>1e-7:raise ValueError('Attention audit failed')
  eos=model.generation_config.eos_token_id;eos=[eos] if isinstance(eos,int) else eos or []
  p=dict(request_id=t['request_id'],user_id=t['user_id'],domain=t['domain'],method=t['method'],
   config_sha256=sha(out/'config.json'),prompt_sha256=t['prompt_sha256'],input_ids_sha256=t['input_ids_sha256'],
   physical_model_call=True,call_started_utc=started,input_tokens=t['input_tokens'],output_tokens=len(outputs),output_token_ids=outputs,
   response=response,ranking=ranking,ranking_aliases=rank,valid_output=rank is not None,alias_normalized=normalized,parse_error=error,
   fallback_used=rank is None,fallback_policy='fixed_full_cf_top10',truncated=len(outputs)>=config['decoding']['max_new_tokens'] and outputs[-1] not in eos,
   delta=t['delta'],force_bias=t['force_bias'],selected_token_count=t['selected_token_count'],attention_audit=audit,
   wall_seconds=time.monotonic()-t0,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),model_returned='Qwen2.5-7B-Instruct',labels_accessed=False)
  with pred.open('a') as f:f.write(json.dumps(p,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
  attempt.update(status='completed',output_tokens=len(outputs),elapsed_seconds=p['wall_seconds'])
  with (out/'attempts.jsonl').open('a') as f:f.write(json.dumps(attempt)+'\n');f.flush();os.fsync(f.fileno())
  done[key]=p;executed+=1
  write(out/'progress.json',dict(status='running',complete=len(done),total=len(tasks),newly_executed=executed,elapsed_seconds=time.monotonic()-start,last_request=t['request_id'],last_method=t['method']))
  print(json.dumps({k:p[k] for k in ['request_id','method','valid_output','input_tokens','output_tokens','wall_seconds']}),flush=True)
  del ids,result
 status='completed' if len(done)==len(tasks) else 'partial_limit'
 write(out/'progress.json',dict(status=status,complete=len(done),total=len(tasks),newly_executed=executed,elapsed_seconds=time.monotonic()-start))
 if status=='completed':write(out/'INFERENCE_DONE.json',dict(status=status,config_sha256=sha(out/'config.json'),predictions_sha256=sha(pred),physical_model_calls=len(done),labels_accessed=False,attention_arms_same_prompt=True))
 print(status,flush=True)
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--prepared',type=Path,default=ROOT/'runs/feature_salience_v10/prepared/requests.json')
 p.add_argument('--model',type=Path,default=ROOT/'data/models/Qwen2.5-7B-Instruct')
 p.add_argument('--output',type=Path,default=ROOT/'runs/feature_salience_v10/pilot_v1')
 p.add_argument('--max-input-tokens',type=int,default=6144);p.add_argument('--max-new-tokens',type=int,default=128)
 p.add_argument('--prepare-only',action='store_true');p.add_argument('--limit-calls',type=int,default=0)
 args=p.parse_args();config,tasks=prepare(args)
 if not args.prepare_only:run(args,config,tasks)
if __name__=='__main__':main()
