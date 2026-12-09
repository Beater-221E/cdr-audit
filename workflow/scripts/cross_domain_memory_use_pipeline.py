#!/usr/bin/env python3
"""Durable execution of frozen development, confirmation and paired analysis."""
import json,hashlib,os,subprocess,sys,time,traceback
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/cross_domain_memory_use_v1'
REMOTE=Path('/home/user/agent4rec')
SOURCES=['scripts/prepare_cross_domain_memory_use.py','scripts/run_cross_domain_memory_use.py','scripts/encode_cross_domain_memory_use.py','scripts/analyze_cross_domain_memory_use.py','scripts/cross_domain_memory_use_pipeline.py']
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def save(p,x):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def status(stage,**kwargs):
 value={'updated_utc':now(),'stage':stage,**kwargs};temp=RUN/'STATUS.tmp';temp.write_text(json.dumps(value,indent=2));temp.replace(RUN/'STATUS.json');print(json.dumps(value),flush=True)
def verify():
 for p,h in read(RUN/'EXECUTION_FREEZE.json')['source_sha256'].items():
  if sha(ROOT/p)!=h:raise ValueError('Execution source changed: '+p)
def run(label,cmd):
 verify();status(label,command=cmd)
 with (RUN/(label+'.log')).open('x') as f:subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
def reader(phase,limit=None):
 cmd=['kubectl','exec','user-1928703','--','python','-B','-u',str(REMOTE/'scripts/run_cross_domain_memory_use.py'),'--phase',phase,'--prepared-root',str(REMOTE/'runs/cross_domain_memory_use_v1/prepared'),'--output-root',str(REMOTE/'runs/cross_domain_memory_use_v1/reader'),'--base-url','http://127.0.0.1:18090/v1','--workers','4','--timeout','900']
 if limit:cmd+=['--reader-limit',str(limit)]
 return cmd
def technical(phase,expected_writers,expected_readers,name):
 rd=RUN/'reader'/phase;writers=[read(p) for p in (rd/'writers').glob('*.json')];readers=[read(p) for p in (rd/'readers').glob('*.json')];calls=writers+readers
 if len(writers)!=expected_writers or len(readers)!=expected_readers:raise ValueError('Unexpected completed call population')
 ledger=[json.loads(s) for s in (rd/'requests.jsonl').read_text().splitlines() if s.strip()];starts={x['call_id']:x for x in ledger if x['event']=='START'};dones={x['call_id']:x for x in ledger if x['event']=='DONE'}
 if len(starts)!=len(calls) or set(starts)!=set(dones) or len(ledger)!=2*len(calls):raise ValueError('Physical client ledger mismatch')
 for x in calls:
  if x['transport_error'] or not x['physical_usage_known'] or x['response_model']!='Qwen2.5-7B-Instruct':raise ValueError('Technical call failure')
  if x['usage']['total_tokens']!=x['usage']['prompt_tokens']+x['usage']['completion_tokens']:raise ValueError('Token accounting mismatch')
  h=hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
  if dones[x['call_id']]['result_hash']!=h:raise ValueError('Result hash mismatch')
 save(RUN/name,{'passed':True,'phase':phase,'writer_calls':len(writers),'reader_calls':len(readers),'invalid_writers':sum(not x['valid'] for x in writers),'invalid_readers':sum(not x['valid'] for x in readers),'client_ledger_reconciled':True,'server_ledger_independently_reconciled':False,'quality_values_used':False,'invalid_format_does_not_fail_gate':True,'created_utc':now()})
def encoder(phase):
 return ['kubectl','exec','user-1929223','--','/home/user/.conda/envs/bias/bin/python','-B','-u',str(REMOTE/'scripts/encode_cross_domain_memory_use.py'),'--root',str(REMOTE/'runs/cross_domain_memory_use_v1'),'--phase',phase,'--gpu','1','--batch-size','8']
def main():
 import fcntl
 RUN.mkdir(exist_ok=True)
 with (RUN/'pipeline.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  save(RUN/'EXECUTION_FREEZE.json',{'created_utc':now(),'source_sha256':{p:sha(ROOT/p) for p in SOURCES},'protocol_sha256':sha(RUN/'protocol.json'),'expected_development_users':96,'expected_confirmation_users':840,'primary':'J','confirmatory_sample_fixed_before_outcomes':True,'practical_margin':.01,'effect_direction_not_a_gate':True})
  technical('development',2,0,'WRITER_SMOKE_GATE.json')
  run('development_smoke',reader('development',4));technical('development',96,16,'DEVELOPMENT_SMOKE_GATE.json')
  run('development_readers',reader('development'));technical('development',96,384,'DEVELOPMENT_TECHNICAL_GATE.json')
  run('development_encoder',encoder('development'))
  run('development_analysis',[sys.executable,'-B',str(ROOT/'scripts/analyze_cross_domain_memory_use.py'),'--phase','development'])
  status('waiting_for_frozen_confirmation_inputs')
  deadline=time.monotonic()+3600
  while not (RUN/'prepared/DONE.json').exists():
   if time.monotonic()>deadline:raise TimeoutError('Prepared confirmation inputs did not complete')
   time.sleep(10)
  done=read(RUN/'prepared/DONE.json')
  for filename,h in done['files'].items():
   if sha(RUN/'prepared'/filename)!=h:raise ValueError('Prepared file hash mismatch')
  analysis=read(RUN/'analysis/development.json');variance=analysis['primary_cf_fallback']['effects']['J']['user_equivalent_variance'];precision=(1.96+.841621)**2*variance/(.01**2)
  save(RUN/'CONFIRMATION_FREEZE.json',{'created_utc':now(),'users':len(read(RUN/'prepared/confirmation.json')),'sample_size_rule':'Fixed 840 available fresh users; no sample size or direction changes based on dev outcomes','approximate_required_n_for_delta_001_power_80':precision,'precision_limited':precision>840,'development_cluster_variance_J':variance,'competitive_freeze_sha256':sha(RUN/'embeddings/competitive_freeze.json'),'prepared_sha256':sha(RUN/'prepared/confirmation.json'),'execution_freeze_sha256':sha(RUN/'EXECUTION_FREEZE.json'),'quality_direction_used_to_gate':False})
  run('confirmation_readers',reader('confirmation'));technical('confirmation',840,3360,'CONFIRMATION_TECHNICAL_GATE.json')
  run('confirmation_encoder',encoder('confirmation'))
  run('confirmation_analysis',[sys.executable,'-B',str(ROOT/'scripts/analyze_cross_domain_memory_use.py'),'--phase','confirmation'])
  status('complete',report=str(RUN/'analysis/confirmation.json'),physical_calls=4680)
if __name__=='__main__':
 try:main()
 except Exception as e:
  status('halted_technical_error',error=type(e).__name__+': '+str(e));traceback.print_exc();sys.exit(1)
