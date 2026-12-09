#!/usr/bin/env python3
"""Technical recovery only: preserve the original protocol, cohort and inference."""
import fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
import cross_domain_memory_use_pipeline as original
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/cross_domain_memory_use_v1';REC=RUN/'recovery_v1';REMOTE=Path('/home/user/agent4rec')
def now():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def remote(path):return REMOTE/Path(path).resolve().relative_to(ROOT)
def status(stage,**extra):original.status(stage,recovery='recovery_v1',**extra)
def verify():
 original.verify()
 freeze=read(RUN/'EXECUTION_FREEZE.json')
 if sha(RUN/'protocol.json')!=freeze['protocol_sha256']:raise ValueError('Protocol changed')
 done=read(RUN/'prepared/DONE.json')
 for name,h in done['files'].items():
  if sha(RUN/'prepared'/name)!=h:raise ValueError('Prepared inputs changed')
def remote_run(label,pod,command,outputs,reader=False):
 verify();jobfile=REC/(label+'.json');base=jobfile.with_suffix('')
 job={'command':command,'cwd':str(REMOTE),'source_sha256':{str(REMOTE/p):h for p,h in read(RUN/'EXECUTION_FREEZE.json')['source_sha256'].items()},'expected_outputs':{str(remote(p)):v for p,v in outputs.items()}}
 if reader:
  job.update(expected_writer_rows=840,expected_reader_rows=3360,reader_directory=str(REMOTE/'runs/cross_domain_memory_use_v1/reader/confirmation'),expected_server_identity=read(RUN/'reader/development/run_config.json')['config']['server_identity'])
 save(jobfile,job);status(label,pod=pod)
 script=REMOTE/'scripts/cross_domain_memory_use_remote_job.py'
 launch="from pathlib import Path;import subprocess,sys,json;job=Path("+repr(str(remote(jobfile)))+");base=job.with_suffix('');log=Path(str(base)+'.wrapper.log').open('x');p=subprocess.Popen([sys.executable,'-B','-u',"+repr(str(script))+",str(job)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True);Path(str(base)+'.launch.json').write_text(json.dumps({'pid':p.pid}));print(p.pid)"
 completed=subprocess.run(['kubectl','exec',pod,'--','python','-u','-c',launch],capture_output=True,text=True,timeout=40)
 save(REC/(label+'.launch_transport.json'),{'exit_code':completed.returncode,'stdout':completed.stdout,'stderr':completed.stderr,'time':now()})
 # Never resubmit on a transport ambiguity. A shared-file receipt is authoritative.
 launchfile=Path(str(base)+'.launch.json');finished=Path(str(base)+'.finished.json');deadline=time.monotonic()+8*3600
 while not finished.exists():
  if time.monotonic()>deadline:raise TimeoutError('Remote job lacks terminal receipt: '+label)
  time.sleep(10)
 receipt=read(finished)
 if not receipt['passed']:raise RuntimeError('Remote job failed: '+json.dumps(receipt))
 for p,contract in outputs.items():
  value=read(p)
  if contract.get('rows') is not None and len(value)!=contract['rows']:raise ValueError('Local output population incomplete')
  if receipt['verified_outputs'].get(str(remote(p)))!=sha(p):raise ValueError('Remote/local output hash mismatch')
 save(REC/(label+'.local_verified.json'),{'passed':True,'time':now(),'remote_receipt_sha256':sha(finished),'outputs':{str(p):sha(p) for p in outputs}})
def local_analysis(phase):
 verify();status(phase+'_analysis_recovery')
 with (REC/(phase+'_analysis.log')).open('x') as log:subprocess.run([sys.executable,'-B',str(ROOT/'scripts/analyze_cross_domain_memory_use.py'),'--phase',phase],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,check=True)
 report=read(RUN/'analysis'/f'{phase}.json')
 if report['users']!={'development':96,'confirmation':840}[phase]:raise ValueError('Incomplete analysis')
def main():
 with (RUN/'pipeline.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);verify()
  save(REC/'RECOVERY_FREEZE.json',{'created_utc':now(),'reason':'Original encoder did not finish cache serialization, one partial vector; fusion file absent despite kubectl returning zero. Original development analysis halted.','original_execution_freeze_sha256':sha(RUN/'EXECUTION_FREEZE.json'),'source_sha256':{p:sha(ROOT/p) for p in ['scripts/cross_domain_memory_use_recover.py','scripts/cross_domain_memory_use_remote_job.py']},'protocol_changed':False,'reader_writer_code_changed':False,'cohort_changed':False,'outcome_direction_used':False,'development_calls_repeated':0})
  enc=original.encoder('development')[4:]
  remote_run('development_encoder_recovery','user-1929223',enc,{RUN/'embeddings/fusion_development.json':{'rows':96},RUN/'embeddings/token_audit_development.json':{},RUN/'embeddings/competitive_freeze.json':{}})
  local_analysis('development')
  analysis=read(RUN/'analysis/development.json');variance=analysis['primary_cf_fallback']['effects']['J']['user_equivalent_variance'];n_req=(1.96+.841621)**2*variance/(.01**2)
  save(RUN/'CONFIRMATION_FREEZE.json',{'created_utc':now(),'users':840,'sample_size_rule':'Original fixed 840 fresh users; no outcome-driven change','approximate_required_n_for_delta_001_power_80':n_req,'precision_limited':n_req>840,'development_cluster_variance_J':variance,'competitive_freeze_sha256':sha(RUN/'embeddings/competitive_freeze.json'),'prepared_sha256':sha(RUN/'prepared/confirmation.json'),'execution_freeze_sha256':sha(RUN/'EXECUTION_FREEZE.json'),'quality_direction_used_to_gate':False,'recovery_freeze_sha256':sha(REC/'RECOVERY_FREEZE.json')})
  reader_cmd=original.reader('confirmation')[4:]
  remote_run('confirmation_readers_recovery','user-1928703',reader_cmd,{},reader=True)
  original.technical('confirmation',840,3360,'CONFIRMATION_TECHNICAL_GATE.json')
  remote_run('confirmation_encoder_recovery','user-1929223',original.encoder('confirmation')[4:],{RUN/'embeddings/fusion_confirmation.json':{'rows':840},RUN/'embeddings/token_audit_confirmation.json':{}})
  local_analysis('confirmation')
  status('complete',report=str(RUN/'analysis/confirmation.json'),physical_calls=4680)
if __name__=='__main__':
 try:main()
 except Exception as e:
  status('halted_technical_error',error=type(e).__name__+': '+str(e));raise
