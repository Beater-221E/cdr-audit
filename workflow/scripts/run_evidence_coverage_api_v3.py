#!/usr/bin/env python3
"""V7 design-3 runner: format-only alias clarification and separate cache."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_memory_boundary_api as shared
from prepare_evidence_coverage_text import SYSTEM, sha_file
SCHEMA='evidence-coverage-api-v3-alias-format'
FORMAT_SYSTEM_APPEND=' Each candidate line starts with its candidate ID (C01 through C50), followed by the tool score and product title. The product title is not the candidate ID.'
FORMAT_USER_APPEND='\nReturn only a JSON array of exactly 10 distinct candidate IDs from the first field (C01 through C50). Do not return product titles, scores, or explanations.'
SYSTEM=SYSTEM+FORMAT_SYSTEM_APPEND
METHODS=('full_none','full_facts','full_summary','masked_none','masked_facts','masked_summary')
PRIMARY=('full_none','full_facts','masked_none','masked_facts')
AUX=('full_donor','masked_donor','noisy_full_none','noisy_full_facts')
read,write,digest=shared.read,shared.write,shared.digest
class ProtocolDeviation(RuntimeError):pass

def execute(args,client,ctx,qs,texts,scores,auxiliary,specs,checks,pdir,output,phase):
    try:
        needed={q['_rid']:q for q,m,r in specs if m.endswith('_summary')}
        wt=[task(client,ctx,q,texts[rid]['writer_messages'],'writer','B_summary',0) for rid,q in needed.items()]
        wt.sort(key=lambda t:digest(['coverage-v7-writer-schedule',t['identity']]))
        wc=bounded_calls(client,wt,pdir,1 if args.command=='preflight' else 6)
        memories={rid:memory_row(q,texts[rid],wc[(rid,'B_summary',0)]) for rid,q in needed.items()}
        if memories:merge_rows(pdir/'memories.jsonl',list(memories.values()),('request_id',))
        tasks=[];unavailable=[]
        for q,method,rep in specs:
            rid=q['_rid'];memory=memories.get(rid) if method.endswith('_summary') else None
            if memory is not None and not memory['valid']:
                unavailable.append((q,method,rep,memory));continue
            case=make_case(q,texts[rid],scores[rid],method,summary=memory['text'] if memory else None,
                override=auxiliary.get(rid,{}).get(method))
            tasks.append(task(client,ctx,q,case['messages'],'reader',method,rep,case))
        keys={t['key'] for t in tasks}
        for q,method,rep,memory in unavailable:
            none=method.split('_')[0]+'_none';key=(q['_rid'],none,rep)
            if key not in keys:
                case=make_case(q,texts[q['_rid']],scores[q['_rid']],none)
                tasks.append(task(client,ctx,q,case['messages'],'reader',none,rep,case));keys.add(key)
        tasks.sort(key=lambda t:digest(['coverage-v7-reader-schedule',t['identity']]))
        answers=bounded_calls(client,tasks,pdir,1 if args.command=='preflight' else 6)
        rows=[]
        for t in tasks:
            memory=memories.get(t['key'][0]) if t['key'][1].endswith('_summary') else None
            rows.append(prediction(t['case'],answers[t['key']],t['key'][2],ctx,phase,memory))
        lookup={(r['request_id'],r['method'],r['replicate_id']):r for r in rows}
        for q,method,rep,memory in unavailable:
            none=method.split('_')[0]+'_none';row=copy.deepcopy(lookup[(q['_rid'],none,rep)])
            row.update(method=method,memory_kind='summary',valid=False,valid_output=False,writer_valid=False,
                reader_call_executed=False,fallback_used=True,fallback_source_method=none,
                fallback_policy='unavailable_summary_uses_own_state_cached_none',writer_call_id=memory['call_id'],
                writer_input_tokens=memory['input_tokens'],writer_output_tokens=memory['output_tokens'],
                writer_reasoning_tokens=memory['reasoning_tokens'],writer_unknown_cost_attempts=memory['unknown_cost_attempts'],
                writer_truncated=memory['truncated'])
            rows.append(row)
        allrows=merge_rows(pdir/'predictions.jsonl',rows,('request_id','method','replicate_id'))
        direct=[]
        for q in qs:
            for state in ('full','masked'):
                ranking=scores[q['_rid']][state]['ranking'][:10]
                direct.append(dict(request_id=q['_rid'],user_id=q['user_id'],domain=q['target_domain'],phase=phase,
                    checkpoint_sha256=ctx['checkpoint_sha256'],method='direct_'+state,ranking=ranking,target_id=q['target_id'],
                    input_tokens=0,output_tokens=0,**shared.metrics(ranking,q['target_id'])))
        freeze(pdir/'direct_results.json',direct)
        if args.command=='preflight':
            expected={(q['_rid'],m,r) for q,m,r in specs}
            actual=[r for r in rows if (r['request_id'],r['method'],r['replicate_id']) in expected]
            okay=len(actual)==8 and all(r['valid'] and r['usage_complete'] and r['reasoning_tokens']==0 for r in actual)
            okay=okay and all(m['valid'] and m['usage_complete'] and m['reasoning_tokens']==0 for m in memories.values())
            result=dict(ready=okay,reader_calls=8,config_sha256=digest(ctx),provider=client.expected,
                calls=[r['call_id'] for r in actual],writer_calls=[m['call_id'] for m in memories.values()],
                payload_controls_passed=len(checks),no_quality_based_retries=True)
            write(output/('PREFLIGHT.json' if okay else 'PREFLIGHT_FAILED.json'),result)
            if not okay:raise ValueError('Technical preflight failed; inspect preserved outputs; no semantic retry')
        write(pdir/f'{args.command}_DONE.json',dict(command=args.command,requested_rows=len(specs),exported_rows=len(rows),
            config_sha256=digest(ctx),invalid_rows=sum(not r['valid'] for r in rows),
            unknown_usage_rows=sum(not r['usage_complete'] for r in rows),note='No development LLM effect means/signs reported.'))
        print('COMPLETED',args.command,'rows',len(rows),'invalid',sum(not r['valid'] for r in rows),flush=True)
    finally:export_physical(output)

def self_test():
    aliases=[f'C{i:02d}' for i in range(1,51)]
    assert shared.strict_ranking(json.dumps(aliases[:10]),aliases)[0]==aliases[:10]
    assert shared.strict_ranking('Here is '+json.dumps(aliases[:10]),aliases)[0] is None
    assert shared.strict_ranking(json.dumps(aliases[:9]+aliases[:1]),aliases)[0] is None
    q=dict(_rid='test',user_id='u',target_domain='domain',target_id='i1',request='Recommend.',history=[{},{}],
        b_item_ids=['old'],candidates=[f'i{i}' for i in range(1,51)])
    t=dict(aliases=dict(zip(q['candidates'],aliases)),candidate_text={i:i for i in q['candidates']},facts='Example facts',
        facts_sha256='facts',request_sha256='request',event_provenance=[{}],facts_reference_tokens=12)
    score={s:dict(display_scores={i:float(k) for k,i in enumerate(q['candidates'])},ranking=list(reversed(q['candidates']))) for s in ('full','masked')}
    c=make_case(q,t,score,'full_facts')
    call=dict(text='bad',status='ok',finish_reason='stop',call_id='x',request_sha256='p',request={},input_tokens=5,
        output_tokens=1,reasoning_tokens=0,usage_complete=True,unknown_cost_attempts=0,api_model_returned='m',
        system_fingerprint=None,hit_output_cap=False)
    row=prediction(c,call,0,dict(checkpoint_sha256='c',protocol_sha256='p'),'development')
    assert not row['valid'] and row['ranking']==list(reversed(q['candidates']))[:10] and row['recall_at_10']==0
    a=make_case(q,t,score,'full_summary',summary='exact bytes')
    b=make_case(q,t,score,'masked_summary',summary='exact bytes')
    assert a['messages']==b['messages']
    for method in METHODS:
        cell=make_case(q,t,score,method,summary='exact bytes')
        assert cell['messages'][0]['content'].endswith(FORMAT_SYSTEM_APPEND)
        assert cell['messages'][1]['content'].endswith(FORMAT_USER_APPEND)
        assert cell['messages'][1]['content'].count(FORMAT_USER_APPEND)==1
    assert shared.strict_ranking(json.dumps(['product title']*10),aliases)[0] is None
    print('SELF TEST PASSED: strict parser, own-tool fallback, same summary bytes, fixed candidates, alias reminder in all six cells')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['dry-run','preflight','pilot','repeats','confirmation','auxiliary','self-test'])
    for name in ('requests','text','scores','checkpoint','output'):p.add_argument('--'+name)
    p.add_argument('--protocol',default=str(ROOT/'configs/evidence_coverage_v7_protocol_v3.json'))
    p.add_argument('--auxiliary-json');p.add_argument('--phase',choices=['development','confirmation'])
    p.add_argument('--model',default='api-glm-5.3');p.add_argument('--base-url',default='$LLM_ENDPOINT')
    p.add_argument('--timeout',type=float,default=180)
    args=p.parse_args()
    if args.command=='self-test':self_test();return
    for name in ('requests','text','scores','checkpoint','output'):
        if getattr(args,name) is None:p.error('--'+name+' required')
    if args.model!='api-glm-5.3' or args.base_url.rstrip('/')!='$LLM_ENDPOINT':
        p.error('Model/endpoint frozen by v7; new protocol required for changes')
    if args.timeout!=180:p.error('HTTP timeout frozen to 180 seconds; new protocol required for changes')
    args.concurrency=6;args.requests_per_minute=90;args.http_retries=3;args.retry_transport_failures=True
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run(args)

def repeat_users(qs):
    selected=[]
    for domain in sorted({q['target_domain'] for q in qs}):
        group=[q for q in qs if q['target_domain']==domain]
        group.sort(key=lambda q:hashlib.sha256(('coverage-v7-repeat-20261107|'+q['user_id']).encode()).hexdigest())
        if len(group)<16:raise ValueError('Repeatability requires16users/domain')
        selected.extend(group[:16])
    return selected

def preflight_specs(qs):
    group=sorted(qs,key=lambda q:hashlib.sha256(('coverage-v7-preflight-20261107|'+q['user_id']).encode()).hexdigest())
    first=group[0];other=next(q for q in group if q['target_domain']!=first['target_domain'])
    return [(first,m,0) for m in METHODS]+[(other,'full_none',0),(other,'masked_facts',0)]

def merge_rows(path,rows,key_fields):
    old=[json.loads(s) for s in Path(path).read_text().splitlines()] if Path(path).exists() else []
    merged={tuple(r[k] for k in key_fields):r for r in old}
    for row in rows:
        key=tuple(row[k] for k in key_fields)
        if key in merged and merged[key]!=row:raise ValueError('Logical cached row changed')
        merged[key]=row
    result=[merged[k] for k in sorted(merged)]
    write_jsonl(path,result);return result

def run(args):
    output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    if (output/'HALTED.json').exists():raise ProtocolDeviation('Existing protocol halt; new frozen version required')
    ctx=config(args);qs,texts,scores=load_inputs(args)
    phase=args.phase or ('confirmation' if args.command in ('confirmation','auxiliary') else 'development')
    if args.command in ('preflight','pilot','repeats') and phase!='development':raise ValueError('Development phase mismatch')
    if args.command in ('confirmation','auxiliary') and phase!='confirmation':raise ValueError('Confirmation phase mismatch')
    for q in qs:q['_phase']=phase
    pdir=output/phase;pdir.mkdir(parents=True,exist_ok=True)
    freeze(output/'config.json',ctx)
    freeze(pdir/'input_manifest.json',dict(requests_sha256=sha_file(args.requests),text_sha256=sha_file(args.text),
        scores_sha256=sha_file(args.scores),request_count=len(qs),config_sha256=digest(ctx)))
    checks=[]
    for q in qs:
        t,s=texts[q['_rid']],scores[q['_rid']]
        full=make_case(q,t,s,'full_none')['messages']
        for name in ('null','restored'):
            if name not in s:raise ValueError('Missing payload control '+name)
            control=make_case(q,t,s,'full_none',override=dict(s[name],tool_state='full',memory_text=''))['messages']
            if full!=control:raise ValueError('Null/restoration reader payload mismatch')
        checks.append(dict(request_id=q['_rid'],null_exact=True,restoration_exact=True,messages_sha256=digest(full)))
    freeze(pdir/'payload_identity_checks.json',checks)
    auxiliary=read(args.auxiliary_json) if args.auxiliary_json else {}
    if args.command=='auxiliary' and not auxiliary:raise ValueError('Auxiliary overrides required')
    if auxiliary:
        freeze(pdir/'auxiliary_manifest.json',dict(sha256=sha_file(args.auxiliary_json)))
        if set(auxiliary)-{q['_rid'] for q in qs}:raise ValueError('Auxiliary IDs outside confirmation')
        for methods in auxiliary.values():
            if not set(methods)<=set(AUX):raise ValueError('Unknown auxiliary method')
    if args.command=='dry-run':
        write(pdir/'dry_run.json',dict(requests=len(qs),core_reader_calls=6*len(qs),writer_calls=len(qs),
            controls_passed=len(checks),new_api_calls=0,phase=phase,checkpoint_sha256=ctx['checkpoint_sha256']))
        print('DRY RUN PASSED',len(qs),'users;no API calls',flush=True);return
    if args.command!='preflight':
        marker=output/'PREFLIGHT.json'
        if not marker.exists() or not read(marker).get('ready') or read(marker).get('config_sha256')!=digest(ctx):
            raise ValueError('Matching successful eight-reader preflight required')
    secret=os.environ.get('TRITONAI_API_KEY')
    if not secret:
        keyfile=Path('/tmp/agent4rec_triton_api_key');secret=keyfile.read_text().strip() if keyfile.exists() else None
    if not secret:raise ValueError('Private authorized credential unavailable')
    client=MonitoredClient(args,output,secret)
    if args.command=='preflight':specs=preflight_specs(qs)
    elif args.command=='repeats':specs=[(q,m,r) for q in repeat_users(qs) for m in PRIMARY for r in (0,1,2)]
    elif args.command=='auxiliary':specs=[(q,m,0) for q in qs for m in auxiliary.get(q['_rid'],{})]
    else:specs=[(q,m,0) for q in qs for m in METHODS]
    freeze(pdir/f'{args.command}_schedule.json',dict(specs=[dict(request_id=q['_rid'],method=m,replicate_id=r) for q,m,r in specs],
        scheduling='fixed SHA256 interleaving; at most six in flight; preflight serial'))
    execute(args,client,ctx,qs,texts,scores,auxiliary,specs,checks,pdir,output,phase)

def write_jsonl(path,rows):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    shared.write_jsonl(Path(path),rows)

def freeze(path,value):
    if Path(path).exists():
        if read(path)!=value:raise ValueError(f'Frozen artifact mismatch: {path}')
    else:write(path,value)

class StoppableLimiter:
    def __init__(self,limiter,stop):self.inner,self.stop=limiter,stop
    def acquire(self):
        if self.stop.is_set():raise ProtocolDeviation('Batch halted before physical request')
        elapsed=self.inner.acquire()
        if self.stop.is_set():raise ProtocolDeviation('Batch halted at shared rate gate')
        return elapsed
    def cooldown(self,seconds):return self.inner.cooldown(seconds)

class MonitoredClient(shared.APIClient):
    def __init__(self,args,output,secret):
        super().__init__(args,output,secret)
        self.stop=threading.Event();self.guard=threading.Lock()
        self.limiter=StoppableLimiter(self.limiter,self.stop)
        self.identity_file=output/'provider_identity.json'
        self.expected=read(self.identity_file) if self.identity_file.exists() else None
    def cached_call(self,identity,messages,cap):
        if self.stop.is_set():raise ProtocolDeviation('Batch halted')
        call=super().cached_call(identity,messages,cap)
        if call['response_path'] is not None:
            returned=dict(model=call['api_model_returned'],system_fingerprint=call['system_fingerprint'])
            reason=None
            if not isinstance(returned['model'],str) or not returned['model']:reason='missing_returned_model'
            elif call['reasoning_tokens'] is None:reason='reasoning_usage_unverifiable'
            elif call['reasoning_tokens']!=0:reason='nonzero_reported_reasoning'
            with self.guard:
                if self.expected is not None and returned!=self.expected:reason='returned_model_or_fingerprint_changed'
                if reason:
                    self.stop.set()
                    write(self.output/'quarantine'/f"{call['call_id']}.json",dict(reason=reason,call_id=call['call_id'],
                        identity=identity,returned=returned,expected=self.expected,reasoning_tokens=call['reasoning_tokens']))
                    write(self.output/'HALTED.json',dict(reason=reason,call_id=call['call_id'],time=time.time()))
                    raise ProtocolDeviation(reason)
                if self.expected is None:self.expected=returned;write(self.identity_file,returned)
        return call

def config(args):
    revision=read(args.protocol).get('format_revision',{})
    if revision.get('system_suffix')!=FORMAT_SYSTEM_APPEND or revision.get('user_suffix')!=FORMAT_USER_APPEND:
        raise ValueError('Frozen format-only prompt revision mismatch')
    files=[Path(__file__),ROOT/'scripts/prepare_evidence_coverage_text.py',ROOT/'scripts/run_memory_boundary_api.py']
    return dict(schema=SCHEMA,protocol_sha256=sha_file(args.protocol),checkpoint_sha256=sha_file(args.checkpoint),
        code_sha256={p.name:sha_file(p) for p in files},endpoint=args.base_url.rstrip('/')+'/chat/completions',
        model=args.model,temperature=0,reader_max_tokens=256,writer_max_tokens=128,http_timeout_seconds=args.timeout,
        thinking_request={'chat_template_kwargs':{'enable_thinking':False}},concurrency=6,requests_per_minute=90,http_retries=3,
        reader_fallback='own_state_raw_score_top10',writer_fallback='own_state_cached_none',
        parser='exact_array10_json_or_bare_alias_array',unknown_reasoning='quarantine_and_halt',
        no_reported_fingerprint='absence recorded and monitored; server weights not verifiable')

def load_inputs(args):
    qs=read(args.requests);texts={r['request_id']:r for r in read(args.text)};scores=read(args.scores)
    if isinstance(scores,list):scores={r['request_id']:r for r in scores}
    if not qs or len({q['user_id'] for q in qs})!=len(qs):raise ValueError('Need one-user-one-request cohort')
    for q in qs:
        rid=q.get('request_id',q['id']);q['_rid']=rid;t=texts[rid]
        if t['request_sha256']!=digest({k:v for k,v in q.items() if k!='_rid'}):raise ValueError('Frozen text/request mismatch')
        if len(q['candidates'])!=50 or len(set(q['candidates']))!=50:raise ValueError('Invalid fixed50')
        if q['candidates']!=t['candidate_ids'] or t['facts_sha256']!=digest(t['facts']):raise ValueError('Evidence/candidate changed')
        if q.get('candidate_aliases',t['aliases'])!=t['aliases']:raise ValueError('Alias preparation changed')
        if not all(e['timestamp']<q['target_timestamp'] for e in q['history']):raise ValueError('History time leakage')
        for state in ('full','masked'):
            s=scores[rid][state]
            if set(s['display_scores'])!=set(q['candidates']) or set(s['ranking'])!=set(q['candidates']):raise ValueError('Tool candidate mismatch')
    return qs,texts,scores

def make_case(q,t,score,method,summary=None,override=None):
    if override is None:
        state,memory=method.split('_',1)
        if state not in ('full','masked') or memory not in ('none','facts','summary'):raise ValueError('Unknown core cell')
        source=score[state];text='' if memory=='none' else t['facts'] if memory=='facts' else summary
        if text is None:raise ValueError('Summary unavailable')
    else:
        state=override['tool_state'];source=override;text=override['memory_text'];memory='auxiliary'
        if set(source['display_scores'])!=set(q['candidates']) or set(source['ranking'])!=set(q['candidates']):raise ValueError('Auxiliary candidate mismatch')
    aliases=t['aliases']
    payload='\n'.join(f"{aliases[i]} | score={source['display_scores'][i]:.6f} | {t['candidate_text'][i]}" for i in q['candidates'])
    messages=[dict(role='system',content=SYSTEM),dict(role='user',content=q['request']+
        '\nPersonal memory:\n'+(text or 'None supplied.')+'\nCandidates:\n'+payload+FORMAT_USER_APPEND)]
    return dict(request_id=q['_rid'],user_id=q['user_id'],domain=q['target_domain'],target_id=q['target_id'],
        method=method,tool_state=state,memory_kind=memory,messages=messages,allowed_aliases=list(aliases.values()),
        alias_to_item={a:i for i,a in aliases.items()},direct_ranking=source['ranking'][:10],memory_sha256=digest(text),
        facts_sha256=t['facts_sha256'],candidates_sha256=digest(q['candidates']),candidate_payload_sha256=digest(payload),
        request_sha256=t['request_sha256'],history_length=len(q['history']),warm_unique_history_length=q.get('warm_unique_history_length'),
        b_item_count=len(q['b_item_ids']),b_event_count=len(t['event_provenance']),facts_reference_tokens=t['facts_reference_tokens'])

def identity(ctx,q,stage,method,replicate_id,messages):
    return dict(schema=SCHEMA,protocol_sha256=ctx['protocol_sha256'],config_sha256=digest(ctx),
        checkpoint_sha256=ctx['checkpoint_sha256'],phase=q['_phase'],request_id=q['_rid'],user_id=q['user_id'],
        domain=q['target_domain'],stage=stage,method=method,replicate_id=replicate_id,
        request_sha256=digest({k:v for k,v in q.items() if not k.startswith('_')}),messages_sha256=digest(messages))

def task(client,ctx,q,messages,stage,method,replicate_id,case=None):
    cap=128 if stage=='writer' else 256
    ident=identity(ctx,q,stage,method,replicate_id,messages)
    return dict(key=(q['_rid'],method,replicate_id),identity=ident,messages=messages,cap=cap,
        payload_sha256=digest(client.payload(messages,cap)),case=case)

def bounded_calls(client,tasks,output,concurrency=6):
    answers={};ordered=iter(tasks)
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        pending={}
        def submit_one():
            if client.stop.is_set():return
            try:t=next(ordered)
            except StopIteration:return
            pending[pool.submit(client.cached_call,t['identity'],t['messages'],t['cap'])]=t
        for _ in range(concurrency):submit_one()
        failure=None
        while pending:
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                t=pending.pop(future)
                try:answers[t['key']]=future.result()
                except Exception as error:client.stop.set();failure=error
                if failure is None:submit_one()
            write(output/'progress.json',dict(completed=len(answers),scheduled_tasks=len(tasks),inflight=len(pending),
                halted=client.stop.is_set(),updated_unix=time.time()))
            if len(answers)%25==0 or not pending:print('API tasks completed',len(answers),'/',len(tasks),flush=True)
        if failure is not None:raise failure
    return answers

def export_physical(output):
    calls,attempts=[],[]
    for folder in sorted((output/'call_cache').glob('*')):
        request=read(folder/'request.json');ident=request['identity']
        base={k:ident.get(k) for k in ('phase','request_id','user_id','domain','method','replicate_id','stage')}
        base.update(call_id=folder.name,payload_sha256=request['request_sha256'],
            wire_payload_sha256=hashlib.sha256(json.dumps(request['request'],ensure_ascii=False).encode()).hexdigest())
        if (folder/'call.json').exists():calls.append(dict(read(folder/'call.json'),**base))
        for path in sorted(folder.glob('attempt_*.json')):
            a=read(path);usage=shared.usage_fields({'usage':a.get('usage') or {}})
            attempts.append(dict(a,**base,input_tokens=usage['input_tokens'],output_tokens=usage['output_tokens'],
                reasoning_tokens=usage['reasoning_tokens'],usage_known=usage['usage_complete']))
    write_jsonl(output/'calls.jsonl',attempts);write_jsonl(output/'call_results.jsonl',calls)
    return calls,attempts

def memory_row(q,t,call):
    valid=call['status']=='ok' and call['finish_reason'] in ('stop','length')
    return dict(request_id=q['_rid'],user_id=q['user_id'],domain=q['target_domain'],phase=q['_phase'],
        valid=valid,text=call['text'] if valid else None,raw_text=call['text'],text_sha256=digest(call['text']) if valid else None,
        facts_sha256=t['facts_sha256'],writer_messages_sha256=t['writer_messages_sha256'],call_id=call['call_id'],
        input_tokens=call['input_tokens'],output_tokens=call['output_tokens'],reasoning_tokens=call['reasoning_tokens'],
        usage_complete=call['usage_complete'],unknown_cost_attempts=call['unknown_cost_attempts'],finish_reason=call['finish_reason'],
        truncated=call['hit_output_cap'],status=call['status'],api_model_returned=call['api_model_returned'],
        system_fingerprint=call['system_fingerprint'])

def prediction(case,call,replicate,ctx,phase,memory=None):
    aliases,error,fmt=shared.strict_ranking(call['text'],case['allowed_aliases'])
    valid=call['status']=='ok' and aliases is not None and call['finish_reason'] in ('stop','length')
    ranking=[case['alias_to_item'][a] for a in aliases] if valid else case['direct_ranking']
    row={k:v for k,v in case.items() if k not in ('messages','allowed_aliases','alias_to_item')}
    row.update(phase=phase,checkpoint_sha256=ctx['checkpoint_sha256'],protocol_sha256=ctx['protocol_sha256'],
        config_sha256=digest(ctx),replicate_id=replicate,ranking=ranking,valid=valid,valid_output=valid,
        fallback_used=not valid,fallback_policy='own_state_raw_score_top10',ranking_format=fmt if valid else None,
        parse_error=error,call_id=call['call_id'],canonical_payload_sha256=call['request_sha256'],
        payload_sha256=hashlib.sha256(json.dumps(call['request'],ensure_ascii=False).encode()).hexdigest(),
        response=call['text'],reader_call_executed=True,
        input_tokens=call['input_tokens'],output_tokens=call['output_tokens'],reasoning_tokens=call['reasoning_tokens'],
        usage_complete=call['usage_complete'],unknown_cost_attempts=call['unknown_cost_attempts'],
        api_model_returned=call['api_model_returned'],system_fingerprint=call['system_fingerprint'],
        finish_reason=call['finish_reason'],truncated=call['hit_output_cap'],writer_valid=memory['valid'] if memory else None,
        writer_call_id=memory['call_id'] if memory else None,writer_input_tokens=memory['input_tokens'] if memory else 0,
        writer_output_tokens=memory['output_tokens'] if memory else 0,writer_reasoning_tokens=memory['reasoning_tokens'] if memory else 0,
        writer_unknown_cost_attempts=memory['unknown_cost_attempts'] if memory else 0,writer_truncated=memory['truncated'] if memory else False,
        **shared.metrics(ranking,case['target_id']))
    return row

if __name__=='__main__':main()
