#!/usr/bin/env python3
"""New namespace recovery preserving all frozen v7 scientific artifacts."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import run_evidence_coverage_api_v3 as v7
from evidence_coverage_recovery_runtime import RecoveryClient, configure_ca, validate_completed_stage

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/evidence_coverage_v7'
OLD=BASE/'api_v3'
RECOVERY=BASE/'recovery_v1'
OUTPUT=RECOVERY/'api'
PROTOCOL=ROOT/'configs/evidence_coverage_v7_protocol_v3.json'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text())
def args_for(command):
    phase='development' if command=='preflight' else 'confirmation_v3'
    result=[command,'--requests',str(BASE/'prepared'/phase/'requests.json'),
        '--text',str(BASE/'text'/phase/'text.json'),
        '--scores',str(BASE/'scored'/('development' if phase=='development' else 'confirmation_pool')/'scores.json'),
        '--checkpoint',str(BASE/'backend/cf.npz'),'--protocol',str(PROTOCOL),'--output',str(OUTPUT)]
    if command=='auxiliary':result+=['--auxiliary-json',str(BASE/'auxiliary_v3/jobs.json')]
    return result

def protected_hashes():
    freeze=read(BASE/'confirmation_v3_freeze.json')
    mapping={}
    for key, expected in freeze['input_sha256'].items():
        path=ROOT/key
        if sha(path)!=expected:raise RuntimeError('Frozen confirmation source drift: '+key)
        mapping[key]=expected
    gate=read(BASE/'gates/technical_preflight_v3_approved.json')
    for group in ('code_sha256','input_sha256'):
        for key,expected in gate[group].items():
            p=Path(key)
            if str(p).startswith('/home/user/agent4rec/'):
                p=ROOT/str(p).split('/home/user/agent4rec/',1)[1]
            elif not p.is_absolute():p=ROOT/p
            if sha(p)!=expected:raise RuntimeError('Original gate drift: '+str(p))
            mapping[str(p.relative_to(ROOT))]=expected
    extra=[OLD/'calls.jsonl',OLD/'call_results.jsonl',OLD/'confirmation/predictions.jsonl',
        BASE/'FORMAL_V3_DONE.json',BASE/'FORMAL_V3_INVALID.json',BASE/'confirmation_v3_freeze.json']
    extra+=list((ROOT/'reports/evidence_coverage_v7/confirmation_v3').glob('*'))
    for p in extra:
        if p.is_file():mapping[str(p.relative_to(ROOT))]=sha(p)
    return mapping

def verify():
    meta=read(RECOVERY/'recovery_overlay.json')
    for p,expected in meta['protected_source_sha256'].items():
        if sha(ROOT/p)!=expected:raise RuntimeError('Protected old artifact changed: '+p)
    for p,expected in meta['recovery_code_sha256'].items():
        if sha(ROOT/p)!=expected:raise RuntimeError('Recovery code drift: '+p)
    return meta

def prepare():
    RECOVERY.mkdir(parents=True,exist_ok=True)
    if (RECOVERY/'recovery_overlay.json').exists():verify();print('Verified existing recovery freeze');return
    protected=protected_hashes()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    v7.freeze(OUTPUT/'provider_identity.json',read(OLD/'provider_identity.json'))
    # Reconstruct every eligible writer request from frozen confirmation inputs.
    ns=argparse.Namespace(protocol=str(PROTOCOL),checkpoint=str(BASE/'backend/cf.npz'),
        model='api-glm-5.3',base_url='$LLM_ENDPOINT',timeout=180,
        requests=str(BASE/'prepared/confirmation_v3/requests.json'),
        text=str(BASE/'text/confirmation_v3/text.json'),scores=str(BASE/'scored/confirmation_pool/scores.json'))
    ctx=v7.config(ns);qs,texts,scores=v7.load_inputs(ns)
    expected={}
    for q in qs:
        q['_phase']='confirmation';messages=texts[q['_rid']]['writer_messages']
        identity=v7.identity(ctx,q,'writer','B_summary',0,messages)
        payload=dict(model='api-glm-5.3',messages=messages,temperature=0.,max_tokens=128,stream=False,
            chat_template_kwargs={'enable_thinking':False})
        cid=v7.digest([v7.shared.SCHEMA,ctx['endpoint'],identity,payload])
        expected[cid]=dict(call_id=cid,endpoint=ctx['endpoint'],identity=identity,request=payload,request_sha256=v7.digest(payload))
    imported=[]
    # Terminal ledger restricts import to genuinely successful confirmation writers.
    calls=[json.loads(x) for x in (OLD/'call_results.jsonl').read_text().splitlines() if x.strip()]
    for call in calls:
        if call.get('phase')!='confirmation' or call.get('stage')!='writer' or call.get('status')!='ok':continue
        cid=call['call_id'];folder=OLD/'call_cache'/cid
        request=read(folder/'request.json');raw=read(folder/'call.json')
        if cid not in expected or request!=expected[cid] or raw['identity']!=request['identity']:
            raise RuntimeError('Successful writer identity/payload mismatch')
        provider=dict(model=raw['api_model_returned'],system_fingerprint=raw['system_fingerprint'])
        if provider!=read(OLD/'provider_identity.json') or not raw['usage_complete'] or raw['reasoning_tokens']!=0:
            raise RuntimeError('Successful writer provider/usage mismatch')
        if raw['request_sha256']!=v7.digest(request['request']) or not raw['text'].strip():raise RuntimeError('Writer digest/empty')
        response=read(folder/'response.json')
        if response.get('model')!=provider['model'] or response.get('system_fingerprint')!=provider['system_fingerprint']:
            raise RuntimeError('Provider response mismatch')
        if response['choices'][0]['message']['content']!=raw['text']:raise RuntimeError('Writer response text mismatch')
        target=OUTPUT/'call_cache'/cid
        if target.exists():
            for p in folder.iterdir():
                if p.is_file() and sha(target/p.name)!=sha(p):raise RuntimeError('Imported writer cache drift')
        else:shutil.copytree(folder,target)
        imported.append(dict(call_id=cid,source_run='api_v3',destination_run='recovery_v1/api',
            request_sha256=sha(folder/'request.json'),call_sha256=sha(folder/'call.json'),
            response_sha256=sha(folder/'response.json'),physical_attempts=raw['attempts']))
    if len(imported)!=53:raise RuntimeError('Expected exactly 53 eligible successful writers')
    v7.write(RECOVERY/'imported_writer_provenance.json',imported)
    code=[ROOT/'scripts/evidence_coverage_recovery_runtime.py',Path(__file__),
        ROOT/'scripts/test_evidence_coverage_recovery.py',ROOT/'scripts/run_evidence_coverage_recovery_formal.py']
    meta=dict(schema='v7-technical-recovery-1',created_utc=datetime.now(timezone.utc).isoformat(),
        scientific_protocol_unchanged=True,selected_users=2000,old_run_invalid=True,
        fresh_development_probe=dict(reader_calls=8,writer_calls=1),old_development_calls_not_repeated=928,
        imported_confirmation_writer_calls=53,protected_source_sha256=protected,
        recovery_code_sha256={str(p.relative_to(ROOT)):sha(p) for p in code},trusted_ca=configure_ca(),
        technical_changes=['explicit trusted system CA','three transport failures stop','rolling20 valid rate>=95%',
            'per-method completed validity>=95%','new namespace; preserved old failed costs'],
        frozen_model='api-glm-5.3',frozen_provider=read(OLD/'provider_identity.json'),
        cost_policy='Count original and new run namespaces separately; imported successful writer attempts count once. Unknown old usage remains unknown.',
        fixed_confirmation_sha256=sha(BASE/'prepared/confirmation_v3/requests.json'))
    v7.freeze(RECOVERY/'recovery_overlay.json',meta)
    print(json.dumps(dict(status='recovery_prepared',selected_users=2000,imported_successful_writers=len(imported),new_api_calls=0)))

def stage(command):
    verify();configure_ca()
    if command!='preflight':
        gate=read(RECOVERY/'ROOT_APPROVED.json')
        if not gate.get('approved') or gate.get('overlay_sha256')!=sha(RECOVERY/'recovery_overlay.json'):
            raise RuntimeError('Matching root technical recovery approval required')
    v7.MonitoredClient=RecoveryClient
    sys.argv=[str(ROOT/'scripts/run_evidence_coverage_api_v3.py'),*args_for(command)]
    v7.main()
    result=validate_completed_stage(OUTPUT,command)
    verify()
    print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','verify','preflight','confirmation','auxiliary'])
    args=p.parse_args()
    if args.command=='prepare':prepare()
    elif args.command=='verify':verify();print('Recovery and protected source hashes verified')
    else:stage(args.command)
