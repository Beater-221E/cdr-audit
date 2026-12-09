#!/usr/bin/env bash
# Durable v7 execution. Root must explicitly approve the technical gate first.
set -Eeuo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec python -X faulthandler - "$@" <<'PY'
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path.cwd()
BASE=ROOT/'runs/evidence_coverage_v7'
REPORT=ROOT/'reports/evidence_coverage_v7'
API_BASE=BASE/'api_v3'
GATE=BASE/'gates/technical_preflight_v3_approved.json'
POD='user-1929223'
POD_ROOT='/home/user/agent4rec'
CURRENT='initializing'
CHILD=None
OWNS_EXECUTION=False
START=datetime.now(timezone.utc).isoformat()

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()
def resolve(p):
    p=str(p)
    if p.startswith(POD_ROOT+'/'):p=str(ROOT/p[len(POD_ROOT)+1:])
    return Path(p) if Path(p).is_absolute() else ROOT/p
def atomic(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+f'.tmp.{os.getpid()}')
    temp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    temp.replace(p)
def hashes(paths):return {str(Path(p).relative_to(ROOT)):sha(p) for p in paths}
def status(state,**extra):
    atomic(BASE/'execution_status_v3.json',dict(status=state,stage=CURRENT,pid=os.getpid(),
        child_pid=None if CHILD is None else CHILD.pid,started_utc=START,
        updated_utc=datetime.now(timezone.utc).isoformat(),**extra))
def gate():
    g=read(GATE)
    if g.get('approved') is not True:raise RuntimeError('Technical preflight gate has not been approved by root.')
    for group in ('code_sha256','input_sha256'):
        if not isinstance(g.get(group),dict) or not g[group]:raise RuntimeError('Missing gate hash map: '+group)
        for path,expected in g[group].items():
            if sha(resolve(path))!=expected:raise RuntimeError('Gate hash drift: '+path)
    required={'run_evidence_coverage_formal_v3.sh','run_evidence_coverage_api_v3.py',
        'run_evidence_coverage_api.py',
        'prepare_evidence_coverage_text.py','plan_evidence_coverage_power.py','report_evidence_coverage.py',
        'prepare_evidence_coverage_auxiliary.py','evidence_coverage_repeats.py',
        'run_memory_boundary_api.py'}
    if not required <= {Path(p).name for p in g['code_sha256']}:
        raise RuntimeError('Gate does not freeze every execution/analysis component.')
    for key,path in [('protocol_sha256',ROOT/'configs/evidence_coverage_v7_protocol_v3.json'),
                     ('checkpoint_sha256',BASE/'backend/cf.npz')]:
        if g.get(key)!=sha(path):raise RuntimeError('Gate mismatch: '+key)
    if (API_BASE/'HALTED.json').exists():raise RuntimeError('API protocol halt exists; do not silently resume.')
    return g
def interrupted(signum,frame):
    if CHILD is not None and CHILD.poll() is None:CHILD.terminate()
    if OWNS_EXECUTION:status('halted',reason='signal',signal=signum)
    raise SystemExit(128+signum)
signal.signal(signal.SIGTERM,interrupted)
signal.signal(signal.SIGINT,interrupted)

def execute(name,command,inputs=(),outputs=(),always=False):
    """Skip immutable completed stages only after checking input/output hashes.

    API stages always re-enter their own verified cache/resume path; this also
    verifies cumulative prediction exports after later stages append rows.
    """
    global CURRENT,CHILD
    CURRENT=name;gate()
    record=BASE/'execution_stages_v3'/f'{name}.json'
    source=dict(gate_sha256=sha(GATE),input_sha256=hashes(inputs),command=list(map(str,command)))
    if record.exists() and not always:
        old=read(record)
        if old['source']!=source:raise RuntimeError('Completed stage inputs changed: '+name)
        for path,expected in old['output_sha256'].items():
            if sha(resolve(path))!=expected:raise RuntimeError('Completed stage output changed: '+path)
        status('running',stage_action='verified_cached_stage')
        return
    log=BASE/'logs_v3'/f'{name}.log';log.parent.mkdir(parents=True,exist_ok=True)
    status('running',stage_action='starting',log=str(log))
    with log.open('ab') as stream:
        stream.write(('[stage '+name+' '+datetime.now(timezone.utc).isoformat()+']\n').encode());stream.flush()
        CHILD=subprocess.Popen(list(map(str,command)),cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
        while CHILD.poll() is None:
            status('running',stage_action='executing',log=str(log))
            time.sleep(10)
        code=CHILD.returncode;CHILD=None
    if code:raise RuntimeError(f'Stage {name} exited {code}; inspect {log}')
    atomic(record,dict(status='completed',source=source,output_sha256=hashes(outputs),
        completed_utc=datetime.now(timezone.utc).isoformat(),log=str(log)))
    status('running',stage_action='completed')

def local(*args):return ['python','-X','faulthandler',*map(str,args)]
def pod(*args):
    return ['kubectl','exec',POD,'--','bash','-c','cd "$1"; shift; exec "$@"',
        'bash',POD_ROOT,*map(str,args)]
def relative(p):return str(Path(p).relative_to(ROOT))
def numeric(script,*args):return pod('python','-X','faulthandler',script,*args)
def api(command,phase,aux=False):
    assets_phase='development' if phase=='development' else 'confirmation_v3'
    args=['scripts/run_evidence_coverage_api_v3.py',command,
        '--requests',relative(BASE/'prepared'/assets_phase/'requests.json'),
        '--text',relative(BASE/'text'/assets_phase/'text.json'),
        '--scores',relative(BASE/'scored'/('development' if phase=='development' else 'confirmation_pool')/'scores.json'),
        '--checkpoint',relative(BASE/'backend/cf.npz'),
        '--protocol','configs/evidence_coverage_v7_protocol_v3.json','--output',relative(API_BASE)]
    if aux:args+=['--auxiliary-json',relative(BASE/'auxiliary_v3/jobs.json')]
    return local(*args)

parser=argparse.ArgumentParser()
parser.add_argument('--check-gate',action='store_true',help='Validate approval and hashes, make no API calls.')
args=parser.parse_args()
try:
    gate()
    if args.check_gate:
        print(json.dumps(dict(status='technical_gate_verified',new_api_calls=0)));raise SystemExit(0)
    BASE.mkdir(parents=True,exist_ok=True)
    lock=(BASE/'formal_execution_v3.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('Another formal wrapper owns the execution lock; leaving its status unchanged.',file=sys.stderr)
        raise SystemExit(0)
    OWNS_EXECUTION=True
    (BASE/'execution_stages_v3').mkdir(exist_ok=True)
    status('running',stage_action='gate_verified')
    dev=BASE/'prepared/development/requests.json'
    pool=BASE/'prepared/confirmation_pool/requests.json'
    weights=BASE/'prepared/confirmation_pool/domain_weights.json'
    dev_predictions=API_BASE/'development/predictions.jsonl'
    confirmation=BASE/'prepared/confirmation_v3/requests.json'
    power=REPORT/'power_v3/sample_size_plan.json'
    protocol=ROOT/'configs/evidence_coverage_v7_protocol_v3.json'
    checkpoint=BASE/'backend/cf.npz'
    repeat_plan=REPORT/'repetition_plan_final_v3.json'
    repeat_rows=API_BASE/'development/repetition_rows.jsonl'
    repeat_report=REPORT/'repeatability_final_v3.json'
    execute('repeat_plan',local('scripts/evidence_coverage_repeats.py','plan',
        '--requests',relative(dev),'--scope','final_checkpoint_development',
        '--weights-json',relative(weights),'--output',relative(repeat_plan)),
        inputs=[dev,weights],outputs=[repeat_plan])
    execute('pilot',api('pilot','development'),outputs=[API_BASE/'development/pilot_DONE.json'],always=True)
    execute('repeats',api('repeats','development'),outputs=[API_BASE/'development/repeats_DONE.json'],always=True)
    filter_code='''import json,sys
from pathlib import Path
plan=json.loads(Path(sys.argv[1]).read_text())
expected={(j['request_id'],j['method'],j['replicate_id']) for j in plan['jobs']}
rows=[json.loads(x) for x in Path(sys.argv[2]).read_text().splitlines() if x.strip()]
rows=[r for r in rows if (r['request_id'],r['method'],r['replicate_id']) in expected]
assert len(rows)==len(expected)==384
assert len({(r['request_id'],r['method'],r['replicate_id']) for r in rows})==384
Path(sys.argv[3]).write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\\n' for r in rows))
'''
    execute('repeat_rows',local('-c',filter_code,relative(repeat_plan),relative(dev_predictions),relative(repeat_rows)),
        inputs=[repeat_plan,dev_predictions],outputs=[repeat_rows])
    execute('repeatability_report',local('scripts/evidence_coverage_repeats.py','report',
        '--plan',relative(repeat_plan),'--predictions',relative(repeat_rows),'--output',relative(repeat_report)),
        inputs=[repeat_plan,repeat_rows],outputs=[repeat_report])
    development_results=API_BASE/'development/call_results_snapshot.jsonl'
    development_calls=API_BASE/'development/calls_snapshot.jsonl'
    ledger_code='''import json,sys
from pathlib import Path
for source,destination in zip(sys.argv[1::2],sys.argv[2::2]):
    rows=[json.loads(x) for x in Path(source).read_text().splitlines() if x.strip()]
    rows=[r for r in rows if r.get('phase')=='development']
    data=''.join(json.dumps(r,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\\n' for r in rows)
    path=Path(destination)
    if path.exists(): assert path.read_text()==data, 'Frozen development ledger changed'
    else: path.write_text(data)
'''
    execute('development_ledger_snapshot',local('-c',ledger_code,
        relative(API_BASE/'call_results.jsonl'),relative(development_results),
        relative(API_BASE/'calls.jsonl'),relative(development_calls)),
        inputs=[API_BASE/'development/pilot_DONE.json',API_BASE/'development/repeats_DONE.json'],
        outputs=[development_results,development_calls],always=True)
    execute('power_and_selection',numeric('scripts/plan_evidence_coverage_power.py',
        '--pilot-requests',relative(dev),'--predictions',relative(dev_predictions),
        '--call-results',relative(development_results),
        '--pool-requests',relative(pool),'--pool-weights',relative(weights),
        '--checkpoint',relative(checkpoint),'--protocol',relative(protocol),
        '--output',relative(REPORT/'power_v3'),'--selection-output',relative(confirmation)),
        inputs=[dev,dev_predictions,development_results,pool,weights,checkpoint,protocol],outputs=[power,confirmation,REPORT/'power_v3/index.html'])
    execute('confirmation_text',numeric('scripts/prepare_evidence_coverage_text.py',
        '--requests',relative(confirmation),'--items',relative(BASE/'prepared/items.json'),
        '--model-path','data/models/Qwen2.5-7B-Instruct','--protocol',relative(protocol),
        '--output',relative(BASE/'text/confirmation_v3')),
        inputs=[confirmation,BASE/'prepared/items.json'],
        outputs=[BASE/'text/confirmation_v3/text.json',BASE/'text/confirmation_v3/manifest.json'])
    execute('auxiliary_preparation',numeric('scripts/prepare_evidence_coverage_auxiliary.py',
        '--confirmation',relative(confirmation),'--output',relative(BASE/'auxiliary_v3')),
        inputs=[confirmation,BASE/'scored/DONE.json'],
        outputs=[BASE/'auxiliary_v3/DONE.json',BASE/'auxiliary_v3/jobs.json',BASE/'auxiliary_v3/provenance.json',BASE/'auxiliary_v3/manifest.json'])
    freeze_file=BASE/'confirmation_v3_freeze.json'
    freeze_inputs=[GATE,protocol,checkpoint,power,confirmation,BASE/'prepared/DONE.json',
        BASE/'scored/DONE.json',BASE/'text/confirmation_v3/text.json',BASE/'text/confirmation_v3/manifest.json',
        BASE/'auxiliary_v3/DONE.json',BASE/'auxiliary_v3/jobs.json',BASE/'auxiliary_v3/provenance.json',
        API_BASE/'provider_identity.json',API_BASE/'development/pilot_DONE.json',
        API_BASE/'development/repeats_DONE.json',repeat_report,development_results,development_calls]
    freeze_code='''import hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
out=Path(sys.argv[1]);predictions=Path(sys.argv[2]);inputs=json.loads(sys.argv[3]);api=Path(sys.argv[4])
assert not predictions.exists() or not predictions.read_text().strip(), 'Confirmation outcomes predate freeze'
for ledger in ('call_results.jsonl','calls.jsonl'):
    path=api/ledger
    if path.exists():
        assert not any(json.loads(line).get('phase')=='confirmation' for line in path.read_text().splitlines() if line.strip()), 'Confirmation ledger entries predate freeze'
for path in (api/'call_cache').glob('*/request.json'):
    assert json.loads(path.read_text())['identity'].get('phase')!='confirmation', 'Confirmation cached requests predate freeze'
value=dict(status='final_assets_frozen_before_confirmation',created_utc=datetime.now(timezone.utc).isoformat(),
    input_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in inputs},
    confirmation_results_observed=False,selection_uses_only_prespecified_pilot_variances=True)
assert not out.exists(), 'Preexisting freeze without stage manifest requires audit'
out.write_text(json.dumps(value,indent=2)+'\\n')
'''
    execute('confirmation_freeze',local('-c',freeze_code,relative(freeze_file),
        relative(API_BASE/'confirmation/predictions.jsonl'),json.dumps([relative(p) for p in freeze_inputs]),relative(API_BASE)),
        inputs=freeze_inputs,outputs=[freeze_file])
    execute('confirmation',api('confirmation','confirmation'),
        outputs=[API_BASE/'confirmation/confirmation_DONE.json'],always=True)
    execute('auxiliary',api('auxiliary','confirmation',aux=True),
        outputs=[API_BASE/'confirmation/auxiliary_DONE.json'],always=True)
    final_predictions=API_BASE/'confirmation/predictions.jsonl'
    calls=API_BASE/'calls.jsonl'
    report_dir=REPORT/'confirmation_v3'
    execute('confirmation_report',numeric('scripts/report_evidence_coverage.py',
        '--requests',relative(confirmation),'--predictions',relative(final_predictions),
        '--scores',relative(BASE/'scored/confirmation_pool/scores.json'),
        '--plan',relative(power),'--checkpoint',relative(checkpoint),'--protocol',relative(protocol),
        '--calls',relative(calls),'--auxiliary-provenance',relative(BASE/'auxiliary_v3/provenance.json'),
        '--call-results',relative(API_BASE/'call_results.jsonl'),
        '--output',relative(report_dir)),
        inputs=[confirmation,final_predictions,BASE/'scored/confirmation_pool/scores.json',power,checkpoint,protocol,
            calls,API_BASE/'call_results.jsonl',BASE/'auxiliary_v3/provenance.json'],
        outputs=[report_dir/n for n in ('results.json','summary.csv','primary_tests.csv','transitions.csv',
            'per_user_metrics.csv','index.html','manifest.json')])
    CURRENT='completed';gate()
    atomic(BASE/'FORMAL_V3_DONE.json',dict(status='completed_formal_experiment',
        finished_utc=datetime.now(timezone.utc).isoformat(),selected_n=read(power)['selected_n'],
        report=str(report_dir/'index.html'),final_report_sha256=hashes([report_dir/'manifest.json',report_dir/'results.json']),
        gate_sha256=sha(GATE),confirmation_freeze_sha256=sha(freeze_file)))
    status('completed',selected_n=read(power)['selected_n'],report=str(report_dir/'index.html'))
    print(json.dumps(dict(status='completed_formal_experiment',report=str(report_dir/'index.html'))))
except BaseException as error:
    if OWNS_EXECUTION and (not isinstance(error,SystemExit) or error.code):
        status('halted',reason=str(error),error_type=type(error).__name__)
    raise
PY
