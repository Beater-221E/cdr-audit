import hashlib,json,os,subprocess,time
from pathlib import Path
root=Path('$PROJECT_HOME/agent4rec');out=root/'runs/evidence_complement_v8/local_qwen7b_v1'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 assert not p.exists(),str(p)
 p.write_text(json.dumps(x,indent=2)+'\n')
tp=out/'technical_overlay_epoch2.json';technical=read(tp)
audit=read(out/'epoch2_cache_audit.json');tests=read(out/'epoch2_tests.json')
assert audit['status']=='verified' and audit['physical_calls']==26 and audit['new_network_calls']==0
assert audit['technical_overlay_sha256']==sha(tp) and tests['status']=='passed' and tests['tests']==11
for p,h in audit['source_files_sha256'].items():assert sha(p)==h,p
expected=dict(technical['expected_sha256'])
for p in [tp,out/'epoch2_cache_audit.json',Path(__file__)]:expected[str(p)]=sha(p)
for p,h in expected.items():assert sha(p)==h,p
assert not (out/'api/HALTED.json').exists()
gate=read(out/'preflight_gate.json');gate.update(expected_sha256=expected,approval_scope='formal_local_v8_epoch2',approval='Root conditionally approved formal launch after 11 passing tests, exact 26-call zero-network reuse, and unchanged science. Only rolling format monitoring becomes 200 calls with at least 190 valid.',technical_overlay=str(tp),technical_overlay_sha256=sha(tp))
gp=out/'execution_gate_epoch2.json';write(gp,gate)
command=['$PROJECT_HOME/.conda/envs/bias/bin/python','-B','scripts/run_evidence_complement_local_epoch2.py','driver','--technical-overlay',str(tp),'--gate',str(gp)]
env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
log=out/'formal_epoch2.log'
with log.open('ab') as stream:
 child=subprocess.Popen(command,cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
metadata=dict(pid=child.pid,started_unix=time.time(),command=command,log=str(log),gate_sha256=sha(gp),technical_overlay_sha256=sha(tp),initial_physical_calls=26)
write(out/'formal_epoch2_launch.json',metadata)
print(json.dumps(metadata),flush=True)
