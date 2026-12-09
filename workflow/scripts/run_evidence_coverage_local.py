#!/usr/bin/env python3
"""Independent local Qwen replication; never import hosted-model generations."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import ipaddress
import json
from pathlib import Path
import sys
from urllib.parse import urlparse
import urllib.error
import urllib.request
import run_evidence_coverage_api_v3 as v7
from evidence_coverage_recovery_runtime import RecoveryHealth
import local_alias_normalization as local_aliases

local_aliases.install(v7.shared)
_original_prediction=v7.prediction
def local_prediction(case,call,replicate,ctx,phase,memory=None):
    row=_original_prediction(case,call,replicate,ctx,phase,memory)
    row.update(local_aliases.diagnostics(call['text'],case['allowed_aliases']))
    return row
v7.prediction=local_prediction

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'runs/evidence_coverage_v7'
RUN=BASE/'local_qwen7b_v1'
OUTPUT=RUN/'api'
PROTOCOL=ROOT/'configs/evidence_coverage_v7_local_qwen7b_v1.json'
MODEL='Qwen2.5-7B-Instruct'
CONCURRENCY=16
read,write,freeze=v7.read,v7.write,v7.freeze
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def local_url(value):
    parsed=urlparse(value)
    if parsed.scheme!='http' or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('Only credential-free local HTTP endpoints are allowed')
    if parsed.path.rstrip('/')!='/v1':raise ValueError('Expected local /v1 base URL')
    host=parsed.hostname
    if host!='localhost':
        try:address=ipaddress.ip_address(host or '')
        except ValueError:raise ValueError('Explicit local IP or localhost required') from None
        if not (address.is_loopback or address.is_private) or address.is_unspecified:
            raise ValueError('Public API endpoints are forbidden in the local replication')
    return value.rstrip('/')

class LocalClient(v7.MonitoredClient):
    def __init__(self,args,output,secret=None):
        local_url(args.base_url)
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self,request,fp,code,msg,headers,newurl):
                raise urllib.error.HTTPError(request.full_url,code,'Local inference redirects are forbidden',headers,fp)
        # Local inference must not be forwarded through ambient external proxies.
        urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect()))
        super().__init__(args,output,'local-inference-no-external-credential')
        if self.expected is None:raise ValueError('Local provider identity must be frozen before any call')
        self.health=RecoveryHealth(output,self.stop)
    def cached_call(self,identity,messages,cap):
        local_url(self.args.base_url)
        cid=v7.digest([v7.shared.SCHEMA,self.endpoint,identity,self.payload(messages,cap)])
        cached=(self.output/'call_cache'/cid/'call.json').exists()
        call=super().cached_call(identity,messages,cap)
        self.health.observe(identity,call,cache_hit=cached)
        return call

def verify():
    meta=read(RUN/'local_freeze.json')
    for group in ('source_sha256','code_sha256'):
        for name,expected in meta[group].items():
            path=Path(name) if Path(name).is_absolute() else ROOT/name
            if sha(path)!=expected:raise ValueError('Frozen local dependency changed: '+name)
    server=meta['local_server_inputs']
    validate_provider_receipt(server['identity'],server['manifest'],server['live_ready'],server['backend_code'])
    return meta

def validate_provider_receipt(identity_path,manifest_path,ready_path,backend_code=None):
    backend_code=Path(backend_code or ROOT/'scripts/serve_local_qwen.py').resolve()
    if backend_code.parent!=(ROOT/'scripts').resolve() or backend_code.suffix!='.py':
        raise ValueError('Backend source must be an explicit repository scripts/*.py file')
    identity=read(identity_path)
    if 'provider_identity' in identity:identity=identity['provider_identity']
    identity={k:identity[k] for k in ('model','system_fingerprint')}
    manifest=read(manifest_path);ready=read(ready_path)
    if identity['model']!=MODEL or not identity['system_fingerprint']:raise ValueError('Wrong local provider')
    if {k:manifest.get(k) for k in identity}!=identity:raise ValueError('Model manifest/provider identity mismatch')
    if ready.get('provider_identity')!=identity:raise ValueError('Ready server/provider identity mismatch')
    if ready.get('model_manifest_sha256')!=sha(manifest_path):raise ValueError('Ready server loaded another manifest')
    if ready.get('source_sha256')!=sha(backend_code):raise ValueError('Ready server source changed')
    if not manifest.get('identity_sha256') or not manifest.get('files') or not manifest.get('chat_template_sha256'):
        raise ValueError('Incomplete model/tokenizer provenance')
    if manifest.get('token_accounting',{}).get('reasoning_tokens')!=0:
        raise ValueError('Unexpected local reasoning accounting contract')
    return identity

def prepare(base_url,identity_path,manifest_path,ready_path,backend_code):
    RUN.mkdir(parents=True,exist_ok=True)
    if (RUN/'local_freeze.json').exists():verify();print('Existing local freeze verified');return
    base_url=local_url(base_url)
    backend_code=Path(backend_code).resolve()
    identity=validate_provider_receipt(identity_path,manifest_path,ready_path,backend_code)
    if read(ready_path).get('port')!=urlparse(base_url).port:
        raise ValueError('Ready receipt is for a different local server port')
    receipt=RUN/'provenance/server_ready_snapshot.json'
    freeze(receipt,read(ready_path))
    old=read(ROOT/'configs/evidence_coverage_v7_protocol_v3.json')
    old['version']='evidence-coverage-v7-local-qwen7b-v1'
    old['status']='Independent local Qwen replication; all generations regenerated, fixed 2000-user cohort.'
    old['memory']['summary_writer']=MODEL+'; identical archived evidence-only writer messages'
    old['revision_basis']='User-requested return to the prior local model after hosted quota exhaustion; all writer and reader generations are new.'
    old['scope']['inherited_limitations']=[
        'one locally hosted Qwen checkpoint with immutable weight/tokenizer/template/runtime fingerprints' if 'hosted model' in value else value
        for value in old['scope']['inherited_limitations']]
    old['sample_size']=dict(development_n=96,confirmed_n=2000,
        n_rule='Reuse the fixed original 2000-person confirmation cohort; no local outcome-based adaptation.',
        hosted_model_power_not_applicable=True,stop_for_significance=False,pilot_users_in_confirmation=False)
    for section in old.values():
        if isinstance(section,dict) and section.get('reader')=='api-glm-5.3':
            section.update(reader=MODEL,endpoint=base_url,concurrency=CONCURRENCY,requests_per_minute=600,
                timeout_seconds=900,http_timeout_seconds=900,http_retries=1,transport_retries_max=1,
                retry_terminal_transport_failures=False,
                thinking_verification='Qwen2.5 has no separate reasoning stream; native server reports zero reasoning and exact generated-token count.',
                parser='Original strict array10 parser plus deterministic JSON C1..C9 to uniquely allowed C01..C09 padding; preserve order and raw response; reject canonical duplicates.',
                secrets='No external API secret is read; fixed non-secret local bearer marker only.')
    old['format_revision']['unchanged']=[x for x in old['format_revision']['unchanged'] if 'model' not in x and 'sample-size' not in x]
    old['format_revision']['unchanged'].append('Same reader prompts/parser/caps; model and fixed-N planning explicitly revised for local replication.')
    old['local_model_revision']=dict(model=MODEL,base_url=base_url,provider_identity=identity,
        reader_max_tokens=256,writer_max_tokens=128,temperature=0,concurrency=CONCURRENCY,requests_per_minute=600,
        http_timeout_seconds=900,http_retries=1,retry_terminal_transport_failures=False,
        local_model_manifest_sha256=sha(manifest_path),all_generations_new=True,
        sample_size_rule='Fixed 2000 users retained from the pre-existing frozen cohort; no local effect-based sample-size change.',
        power_claim='Previous GLM development power estimate does not apply to this local model.',
        cost='Exact native-tokenizer prompt and generated tokens, including chat template and tool context; GPU compute is not zero cost.',
        provider_change='Separate replication, not a continuation or pooled analysis of GLM outputs.',
        output_alias_compatibility='Local-only deterministic padding of C1..C9 in strict JSON string arrays; raw_strict_valid, alias_normalized and canonical_valid reported separately; no generation retries.',
        confirmation_means_not_used_for_design=True)
    freeze(PROTOCOL,old)
    source={}
    original=read(BASE/'confirmation_v3_freeze.json')['input_sha256']
    for name,expected in original.items():
        if sha(ROOT/name)!=expected:raise ValueError('Original frozen source changed: '+name)
        source[name]=expected
    for path in (PROTOCOL,Path(manifest_path),Path(identity_path),receipt,backend_code,
        BASE/'prepared/development/requests.json',BASE/'text/development/text.json',
        BASE/'scored/development/scores.json',BASE/'scored/confirmation_pool/scores.json'):
        source[str(path.resolve())]=sha(path)
    names=['run_evidence_coverage_local.py','run_evidence_coverage_local_formal.py','launch_evidence_coverage_local.py',
        'local_alias_normalization.py','test_local_alias_normalization.py',
        'report_evidence_coverage_local.py','test_evidence_coverage_local.py',
        'run_evidence_coverage_api_v3.py','run_memory_boundary_api.py','evidence_coverage_recovery_runtime.py',
        'prepare_evidence_coverage_text.py','report_evidence_coverage.py','plan_evidence_coverage_power.py']
    code={str((ROOT/'scripts'/n).relative_to(ROOT)):sha(ROOT/'scripts'/n) for n in names}
    OUTPUT.mkdir(parents=True,exist_ok=True)
    freeze(OUTPUT/'provider_identity.json',identity)
    freeze(RUN/'local_freeze.json',dict(schema='v7-local-qwen-independent-replication-v1',
        created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=source,code_sha256=code,
        provider_identity=identity,base_url=base_url,model=MODEL,imported_hosted_calls=0,
        local_server_inputs=dict(identity=str(Path(identity_path).resolve()),manifest=str(Path(manifest_path).resolve()),
            live_ready=str(Path(ready_path).resolve()),backend_code=str(backend_code),frozen_ready_snapshot=str(receipt.relative_to(ROOT))),
        selected_users=2000,quality_values_observed_for_local_design=False,
        confirmation_requests_sha256=sha(BASE/'prepared/confirmation_v3/requests.json'),
        prior_hosted_results_pooling=False,power_from_hosted_model_valid=False))
    print(json.dumps(dict(status='prepared',selected_users=2000,imported_calls=0,new_calls=0)))

def arguments(command):
    meta=verify();development=command in ('preflight','pilot','repeats','dry-run-development')
    phase='development' if development else 'confirmation_v3'
    return argparse.Namespace(command='dry-run' if command.startswith('dry-run') else command,
        phase='development' if development else 'confirmation',
        protocol=str(PROTOCOL),requests=str(BASE/'prepared'/phase/'requests.json'),
        text=str(BASE/'text'/phase/'text.json'),scores=str(BASE/'scored'/('development' if development else 'confirmation_pool')/'scores.json'),
        checkpoint=str(BASE/'backend/cf.npz'),output=str(OUTPUT),
        model=MODEL,base_url=meta['base_url'],timeout=900,concurrency=CONCURRENCY,requests_per_minute=600,
        http_retries=1,retry_transport_failures=False,
        auxiliary_json=str(BASE/'auxiliary_v3/jobs.json') if command=='auxiliary' else None)

def configuration(args):
    ctx=v7.config(args)
    ctx.update(schema='evidence-coverage-local-qwen-v1',concurrency=CONCURRENCY,requests_per_minute=600,http_retries=1,
        http_timeout_seconds=900,retry_terminal_transport_failures=False,
        frozen_local_overlay_sha256=sha(RUN/'local_freeze.json'),
        token_source='local_server_exact_native_tokenizer',provider=read(OUTPUT/'provider_identity.json'))
    ctx['parser']='original_strict_array10_plus_unambiguous_JSON_C1_to_C9_zero_padding'
    return ctx

def validate(output,command,phase):
    pdir=Path(output)/phase;schedule=read(pdir/f'{command}_schedule.json')['specs']
    expected={(r['request_id'],r['method'],r['replicate_id']) for r in schedule}
    rows=[json.loads(s) for s in (pdir/'predictions.jsonl').read_text().splitlines() if s.strip()]
    rows=[r for r in rows if (r['request_id'],r['method'],r['replicate_id']) in expected]
    actual={(r['request_id'],r['method'],r['replicate_id']) for r in rows};by={}
    for r in rows:
        m=by.setdefault(r['method'],dict(rows=0,valid=0));m['rows']+=1
        m['valid']+=int(r.get('valid') is True and r.get('usage_complete') is True and r.get('reasoning_tokens')==0)
    threshold=1 if command=='preflight' else .95
    okay=actual==expected and len(rows)==len(expected) and all(m['valid']/m['rows']>=threshold for m in by.values())
    result=dict(status='valid_completed' if okay else 'invalid',phase=phase,command=command,
        requested_rows=len(expected),exported_rows=len(rows),by_method=by,minimum_valid_fraction=threshold,
        all_users_retained=True,semantic_retries=False)
    write(pdir/f'{command}_VALIDITY.json',result)
    if not okay:write(Path(output)/'HALTED.json',result);raise v7.ProtocolDeviation('Local stage validity below frozen gate')
    return result

def run(command):
    args=arguments(command);phase=args.phase;ctx=configuration(args)
    if (OUTPUT/'HALTED.json').exists():raise v7.ProtocolDeviation('Preserved local halt requires a new frozen version')
    if command not in ('preflight','dry-run','dry-run-development'):
        gate=read(RUN/'ROOT_APPROVED.json')
        if not gate.get('approved') or gate.get('freeze_sha256')!=sha(RUN/'local_freeze.json'):
            raise ValueError('Matching technical review required before formal execution')
    qs,texts,scores=v7.load_inputs(args)
    for q in qs:q['_phase']=phase
    pdir=OUTPUT/phase;pdir.mkdir(parents=True,exist_ok=True)
    freeze(OUTPUT/'config.json',ctx)
    freeze(pdir/'input_manifest.json',dict(requests_sha256=sha(args.requests),text_sha256=sha(args.text),
        scores_sha256=sha(args.scores),request_count=len(qs),config_sha256=v7.digest(ctx)))
    checks=[]
    for q in qs:
        t,s=texts[q['_rid']],scores[q['_rid']];full=v7.make_case(q,t,s,'full_none')['messages']
        for name in ('null','restored'):
            control=v7.make_case(q,t,s,'full_none',override=dict(s[name],tool_state='full',memory_text=''))['messages']
            if full!=control:raise ValueError('Null/restoration payload mismatch')
        checks.append(dict(request_id=q['_rid'],null_exact=True,restoration_exact=True,messages_sha256=v7.digest(full)))
    freeze(pdir/'payload_identity_checks.json',checks)
    if args.command=='dry-run':
        write(pdir/'dry_run.json',dict(requests=len(qs),core_reader_calls=len(qs)*6,writer_calls=len(qs),
            controls_passed=len(checks),new_calls=0,phase=phase));print('DRY RUN PASSED',len(qs));return
    if command!='preflight':
        marker=read(OUTPUT/'PREFLIGHT.json')
        if not marker.get('ready') or marker.get('config_sha256')!=v7.digest(ctx):raise ValueError('Fresh local preflight required')
    auxiliary=read(args.auxiliary_json) if args.auxiliary_json else {}
    if auxiliary:
        freeze(pdir/'auxiliary_manifest.json',dict(sha256=sha(args.auxiliary_json)))
        if set(auxiliary)-{q['_rid'] for q in qs} or any(not set(x)<=set(v7.AUX) for x in auxiliary.values()):
            raise ValueError('Invalid auxiliary cohort or methods')
    client=LocalClient(args,OUTPUT)
    if command=='preflight':specs=v7.preflight_specs(qs)
    elif command=='repeats':specs=[(q,m,r) for q in v7.repeat_users(qs) for m in v7.PRIMARY for r in (0,1,2)]
    elif command=='auxiliary':specs=[(q,m,0) for q in qs for m in auxiliary.get(q['_rid'],{})]
    else:specs=[(q,m,0) for q in qs for m in v7.METHODS]
    freeze(pdir/f'{command}_schedule.json',dict(specs=[dict(request_id=q['_rid'],method=m,replicate_id=r) for q,m,r in specs],
        scheduling=f'Fixed original SHA256 interleaving; at most {CONCURRENCY} in flight; preflight serial'))
    original_bounded=v7.bounded_calls
    def local_bounded(client,tasks,output,concurrency=6):
        return original_bounded(client,tasks,output,1 if command=='preflight' else CONCURRENCY)
    v7.bounded_calls=local_bounded
    try:v7.execute(args,client,ctx,qs,texts,scores,auxiliary,specs,checks,pdir,OUTPUT,phase)
    finally:v7.bounded_calls=original_bounded
    result=validate(OUTPUT,command,phase);verify();print(json.dumps(result))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['prepare','verify','dry-run','dry-run-development','preflight','pilot','repeats','confirmation','auxiliary'])
    p.add_argument('--base-url');p.add_argument('--provider-identity');p.add_argument('--model-manifest');p.add_argument('--server-ready');p.add_argument('--backend-code')
    a=p.parse_args()
    if a.command=='prepare':
        if not all((a.base_url,a.provider_identity,a.model_manifest,a.server_ready,a.backend_code)):p.error('prepare requires endpoint, provider identity, model manifest, ready receipt and backend code')
        prepare(a.base_url,a.provider_identity,a.model_manifest,a.server_ready,a.backend_code)
    elif a.command=='verify':verify();print('Local replication freeze verified')
    else:
        OUTPUT.mkdir(parents=True,exist_ok=True)
        with (OUTPUT/'.run.lock').open('w') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(a.command)

if __name__=='__main__':main()
