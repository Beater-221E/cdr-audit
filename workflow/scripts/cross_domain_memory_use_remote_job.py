#!/usr/bin/env python3
"""Detached, receipt-producing execution for the frozen memory-use experiment."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,traceback,urllib.request
from pathlib import Path
from datetime import datetime,timezone
def now():return datetime.now(timezone.utc).isoformat()
def atomic(p,v):
 t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)
def main():
 p=argparse.ArgumentParser();p.add_argument('job',type=Path);args=p.parse_args();job=json.loads(args.job.read_text());base=args.job.with_suffix('')
 with Path(str(base)+'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  started=Path(str(base)+'.started.json');finished=Path(str(base)+'.finished.json')
  if started.exists() or finished.exists():raise RuntimeError('Do not repeat a started job')
  atomic(started,{'started_utc':now(),'pid':os.getpid(),'job_sha256':hashlib.sha256(args.job.read_bytes()).hexdigest()})
  result={'completed_utc':None,'returncode':None,'verified_outputs':{},'error':None}
  try:
   for file,wanted in job['source_sha256'].items():
    if hashlib.sha256(Path(file).read_bytes()).hexdigest()!=wanted:raise ValueError('Frozen code changed: '+file)
   if job.get('expected_server_identity'):
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    health=json.load(opener.open('http://127.0.0.1:18090/health',timeout=15));m=health['manifest']
    identity={'model':health['model'],**{k:m[k] for k in ('reference_manifest_sha256','server_source_sha256','chat_template_sha256')}}
    if identity!=job['expected_server_identity']:raise ValueError('Reader server identity changed')
   with Path(str(base)+'.log').open('x') as log:
    child=subprocess.run(job['command'],cwd=job['cwd'],stdout=log,stderr=subprocess.STDOUT)
   result['returncode']=child.returncode
   if child.returncode!=0:raise RuntimeError('Remote child failed: '+str(child.returncode))
   for file,contract in job['expected_outputs'].items():
    path=Path(file);value=json.loads(path.read_text())
    if contract.get('rows') is not None and (not isinstance(value,list) or len(value)!=contract['rows']):raise ValueError('Wrong output population: '+file)
    result['verified_outputs'][file]=hashlib.sha256(path.read_bytes()).hexdigest()
   if job.get('expected_reader_rows') is not None:
    rd=Path(job['reader_directory']);counts={k:len(list((rd/k).glob('*.json'))) for k in ['writers','readers']}
    if counts!={'writers':job['expected_writer_rows'],'readers':job['expected_reader_rows']}:raise ValueError('Incomplete reader stage: '+str(counts))
    result['reader_counts']=counts
  except Exception as e:
   result['error']=type(e).__name__+': '+str(e);traceback.print_exc()
  result['completed_utc']=now();result['passed']=result['returncode']==0 and not result['error'];atomic(finished,result)
  return 0 if result['passed'] else 1
if __name__=='__main__':sys.exit(main())
