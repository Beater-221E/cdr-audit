"""Run fixed shards on existing pods; preflight performs no LLM calls."""
import argparse,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
REMOTE='/home/user/agent4rec'
BASE=ROOT/'runs/interecagent_reproduction/reader_memory_dev32_v1'
PODS=['user-1928703','user-1928703','user-1929223'];PORTS=[18090,18092,18093]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['preflight','smoke','full'],default='preflight');p.add_argument('--shards',nargs='+',type=int,choices=[0,1,2],default=[0,1,2]);p.add_argument('--run-root',type=Path,default=BASE);p.add_argument('--fixture-dir',type=Path,default=BASE/'fixture');p.add_argument('--runner-script',type=Path,default=ROOT/'integrations/interecagent/reader_memory_run.py');p.add_argument('--request-ids-file',type=Path);a=p.parse_args()
BASE=a.run_root.resolve();fixture=a.fixture_dir.resolve()
remote_run=REMOTE+'/'+str(BASE.relative_to(ROOT));remote_fixture=REMOTE+'/'+str(fixture.relative_to(ROOT))
remote_runner=REMOTE+'/'+str(a.runner_script.resolve().relative_to(ROOT))
BASE.mkdir(parents=True,exist_ok=True)
smoke=json.loads((fixture/'selection.json').read_text())['smoke_request_ids'];sfile=BASE/'smoke_request_ids.json'
if sfile.exists(): assert json.loads(sfile.read_text())==smoke
else:
 with sfile.open('x') as f: json.dump(smoke,f,indent=2)
active=[]
for shard in a.shards:
 command=['kubectl','exec',PODS[shard],'--','env','PYTHONPATH='+REMOTE+'/.venvs/interecagent/lib/python3.9/site-packages','OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=2','MKL_NUM_THREADS=2','PYTHONDONTWRITEBYTECODE=1',REMOTE+'/.cache/interecagent-python/cpython-3.9.25-linux-x86_64-gnu/bin/python3.9','-u',remote_runner,'--fixture-dir',remote_fixture,'--output-dir',remote_run+'/shard'+str(shard),'--base-url','http://127.0.0.1:'+str(PORTS[shard])+'/v1','--shard-index',str(shard),'--num-shards','3','--resume']
 if a.mode=='preflight':command+=['--preflight-only']
 if a.request_ids_file:command+=['--request-ids-file',REMOTE+'/'+str(a.request_ids_file.resolve().relative_to(ROOT))]
 elif a.mode=='smoke':command+=['--request-ids-file',remote_run+'/smoke_request_ids.json']
 log=BASE/('shard%d.%s.log'%(shard,a.mode));stream=log.open('x');process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT);active.append((shard,process,stream,log));print(json.dumps({'event':'launched','mode':a.mode,'shard':shard,'log':str(log)}),flush=True)
failed=False
for shard,process,stream,log in active:
 code=process.wait();stream.close();failed=failed or bool(code);print(json.dumps({'event':'completed','mode':a.mode,'shard':shard,'exit_code':code,'log':str(log)}),flush=True)
raise SystemExit(2 if failed else 0)
