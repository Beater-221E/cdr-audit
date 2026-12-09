#!/usr/bin/env python3
"""Completed-run audit and paired-user report for personal-memory boundaries."""
from __future__ import annotations
import argparse, hashlib, html, json, sys
from collections import defaultdict, Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.vendor'));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np
from report_verification_v5 import summary_stats, holm, table, dump, csvwrite
from personal_rec.run import digest
from personal_rec.metrics import ranking_metrics
from personal_rec.constrained import UniqueRankingGrammar
from run_memory_boundary_api import usage_fields
METRICS=('ndcg_at_10','recall_at_10')
MCOST=('memory_build_input_tokens','memory_build_output_tokens','memory_update_input_tokens','memory_update_output_tokens')
META=('memory_kind','memory_budget','history_scope','candidate_pool','tool_kind','memory_reuse')
def read(p):return json.loads(Path(p).read_text())
def jsonl(p):
    raw=Path(p).read_bytes()
    assert not raw or raw.endswith(b'\n'),'Incomplete ledger: '+str(p)
    return [json.loads(line) for line in raw.splitlines() if line]
def rng_for(s):return np.random.default_rng(int(hashlib.sha256(s.encode()).hexdigest()[:12],16))
def interaction(short,long,label,nboot,nsign=0):
    """Short-minus-long within-user effects; history-stratified bootstrap.
    Studentized label permutation reduces unequal-variance sensitivity.
    Observed history strata do not identify a causal effect of history length.
    """
    short,long=np.asarray(short,float),np.asarray(long,float)
    assert min(len(short),len(long))>=2 and np.isfinite(short).all() and np.isfinite(long).all()
    rng=rng_for(label);est=[]
    for start in range(0,nboot,256):
        k=min(256,nboot-start)
        est.extend(short[rng.integers(len(short),size=(k,len(short)))].mean(1)-long[rng.integers(len(long),size=(k,len(long)))].mean(1))
    lo,hi=np.quantile(est,[.025,.975])
    out=dict(users=len(short)+len(long),short_users=len(short),long_users=len(long),short_mean=float(short.mean()),long_mean=float(long.mean()),mean=float(short.mean()-long.mean()),ci_low=float(lo),ci_high=float(hi),bootstrap_replicates=nboot,inference='stratified user bootstrap; studentized group-label permutation')
    if nsign:
        def stat(a,b,axis=None):
            delta=a.mean(axis=axis)-b.mean(axis=axis)
            se=np.sqrt(a.var(axis=axis,ddof=1)/a.shape[-1]+b.var(axis=axis,ddof=1)/b.shape[-1])
            fallback=np.where(delta==0,0.,np.where(delta>0,np.inf,-np.inf))
            return np.divide(delta,se,out=fallback,where=se>0)
        obs=abs(float(stat(short,long)));pooled=np.r_[short,long];extreme=0
        for start in range(0,nsign,128):
            perm=np.array([rng.permutation(pooled) for _ in range(min(128,nsign-start))])
            vals=np.abs(stat(perm[:,:len(short)],perm[:,len(short):],1))
            extreme+=int(np.count_nonzero(vals>=obs-1e-12))
        out.update(p_two_sided=(extreme+1)/(nsign+1),permutation_replicates=nsign)
    return out
def selected(cases,config):
    if config.get('schema')=='memory-boundary-api-v1':
        chosen=[c for c in cases if c['request_index']%config['shards']==config['shard']]
        if config.get('auxiliary_only'):chosen=[c for c in chosen if c.get('auxiliary_cohort') is True]
        if config.get('methods'):
            raw=config['methods'] if isinstance(config['methods'],list) else [config['methods']]
            names={m.strip() for argument in raw for m in argument.split(',') if m.strip()}
            chosen=[c for c in chosen if c['method'] in names]
        if config.get('max_requests') is not None:
            ids=list(dict.fromkeys(c['request_id'] for c in chosen))[:config['max_requests']]
            chosen=[c for c in chosen if c['request_id'] in set(ids)]
        return chosen
    a=config['args']
    return [c for c in cases if c['request_index']%a['shards']==a['shard'] and (a.get('limit_requests') is None or c['request_index']<a['limit_requests']) and (not a.get('methods') or c['method'] in a['methods'])]
def preflight(run,cases,readers):
    groups=defaultdict(list);issues=[]
    # Only formal reader directories; never recurse into smoke/archive copies.
    roots=[Path(run)/name for name in (readers or ['glm53','glm53flash'])]
    paths=[p for root in roots for p in root.glob('shard_*/config.json')]
    for path in sorted(paths):
        config=read(path)
        if config.get('schema')!='memory-boundary-api-v1' or config.get('stage')!='reader':continue
        reader=config['reader']
        if readers and reader not in readers:continue
        shard=path.parent
        for name in ('DONE.json','results.jsonl','calls.jsonl','attempts.jsonl'):
            if not (shard/name).exists():issues.append(str(shard/name))
        if config.get('max_requests') is not None:issues.append(str(shard)+': smoke run cannot enter main report')
        chosen=selected(cases,config)
        if config['selected_jobs_sha256']!=digest(chosen) or config['selected_jobs']!=len(chosen):issues.append(str(shard)+': wrong selected cases')
        groups[reader].append((shard,config))
    if readers and set(groups)!=set(readers):issues.append('Missing readers '+str(set(readers)-set(groups)))
    for reader,shards in groups.items():
        n=shards[0][1]['shards']
        if len(shards)!=n or {c['shard'] for _,c in shards}!=set(range(n)) or any(c['shards']!=n for _,c in shards):issues.append(reader+': incomplete shard indices')
        chosen=[c for _,config in shards for c in selected(cases,config)]
        keys=[(c['request_id'],c['method']) for c in chosen]
        if len(keys)!=len(set(keys)):issues.append(reader+': overlapping selections')
        ref=shards[0][1]
        if any((c['model'],c['auxiliary_only'],c['methods'],c['reader_max_tokens'])!=(ref['model'],ref['auxiliary_only'],ref['methods'],ref['reader_max_tokens']) for _,c in shards):issues.append(reader+': changed model/filter/cap across shards')
        expected=selected(cases,dict(ref,shards=1,shard=0))
        if set(keys)!={(c['request_id'],c['method']) for c in expected}:issues.append(reader+': incomplete frozen coverage')
    if not groups or issues:raise RuntimeError('Refusing partial inference report: '+str(issues))
    return groups
def api_call_audit(shard,call,expected_messages=None,max_attempts=2):
    folder=shard/'call_cache'/call['call_id']
    base=read(folder/'call.json');request=read(folder/'request.json')
    assert all(call.get(k)==v for k,v in base.items()),'Exported/cache call mismatch'
    assert request['call_id']==call['call_id'] and request['request']==call['request']
    assert request['request_sha256']==call['request_sha256']==digest(call['request'])
    assert call['call_id']==digest(['memory-boundary-api-v1',request['endpoint'],request['identity'],request['request']])
    assert request['identity']==call['identity']
    if expected_messages is not None:assert call['request']['messages']==expected_messages
    assert call['request']['temperature']==0. and call['request']['chat_template_kwargs']=={'enable_thinking':False}
    attempts=[read(path) for path in sorted(folder.glob('attempt_*.json'))]
    assert len(attempts)==call['attempts'] and 1<=len(attempts)<=max_attempts
    assert [a['attempt'] for a in attempts]==list(range(1,len(attempts)+1))
    assert sum(a.get('cost_unknown',True) for a in attempts)==call['unknown_cost_attempts']
    assert max(0,len(attempts)-1)==call['retry_count']
    assert any(a.get('cost_unknown',True) for a in attempts[:-1])==call['retry_cost_unknown']
    if call['response_path'] is not None:
        response=read(folder/'response.json');usage=usage_fields(response)
        for key in ('input_tokens','output_tokens','total_tokens','reasoning_tokens','cached_input_tokens','api_usage','usage_complete'):assert call[key]==usage[key],key
        choice=(response.get('choices') or [{}])[0];message=choice.get('message') or {};content=message.get('content')
        assert call['text']==(content if isinstance(content,str) else '')
        assert call['api_model_returned']==response.get('model') and call['finish_reason']==choice.get('finish_reason')
        if call['usage_complete']:assert call['total_tokens']==call['input_tokens']+call['output_tokens']
        if call['reasoning_tokens'] is not None:assert call['output_tokens'] is not None and call['reasoning_tokens']<=call['output_tokens']
    else:assert not call['usage_complete'] and call['input_tokens'] is None and call['output_tokens'] is None
    return attempts
def parse_ranking_independent(text,allowed):
    if not isinstance(text,str):return None,'not_array',None
    value=text.strip()
    try:
        aliases=json.loads(value);fmt='json'
    except (ValueError,TypeError):
        if not (value.startswith('[') and value.endswith(']')):return None,'not_json_or_exact_bare_alias_array',None
        aliases=[part.strip() for part in value[1:-1].split(',')]
        if len(aliases)!=10 or not all(len(a)>1 and a[0]=='C' and all(ch in '0123456789' for ch in a[1:]) for a in aliases):return None,'not_json_or_exact_bare_alias_array',None
        fmt='bare_alias_array'
    if not isinstance(aliases,list) or len(aliases)!=10:return None,'not_exactly_ten',None
    if not all(isinstance(alias,str) for alias in aliases):return None,'non_string_alias',None
    if len(set(aliases))!=10:return None,'duplicate_alias',None
    if not set(aliases)<=set(allowed):return None,'unknown_alias',None
    return aliases,None,fmt
def load_api_complete(cases,groups):
    index={(c['request_id'],c['method']):c for c in cases};assert len(index)==len(cases)
    rows=[];audits=[];physical=[]
    for reader,shards in sorted(groups.items()):
        found=set()
        for shard,config in shards:
            chosen=selected(cases,config);done=read(shard/'DONE.json');data=jsonl(shard/'results.jsonl');calls=jsonl(shard/'calls.jsonl')
            assert done['config_sha256']==digest(config) and done['results_sha256']==digest(data) and done['calls_sha256']==digest(calls)
            assert done['rows']==len(data)==len(chosen)==len(calls)
            ledger={c['call_id']:c for c in calls};assert len(ledger)==len(calls)
            shardkeys=set();attempts_checked=[]
            for r in data:
                key=r['request_id'],r['method'];assert key not in found;found.add(key);shardkeys.add(key);c=index[key]
                assert all(r.get(k)==v for k,v in c.items()),'Original case changed'
                call=ledger[r['call_id']];attempts=api_call_audit(shard,call,c['messages'],1+config.get('http_retries',1))
                attempts_checked.extend(dict(call_id=call['call_id'],**a) for a in attempts)
                assert call['identity']==dict(stage='query',request_id=c['request_id'],method=c['method'],prompt_messages_sha256=digest(c['messages']))
                aliases,error,fmt=parse_ranking_independent(call['text'],c['allowed_aliases']);valid=call['status']=='ok' and aliases is not None
                assert valid==r['valid_output']==call['valid_output'] and r['fallback_used']==(not valid)
                assert r['ranking_format']==call['ranking_format']==(fmt if valid else None)
                assert call['request']['model']==config['model'] and call['request']['max_tokens']==config['reader_max_tokens']
                expected=[c['alias_to_item'][alias] for alias in aliases] if valid else c['visible_ids'][:10]
                assert r['ranking']==expected and len(set(expected))==10
                assert r['status']==('ok' if valid else 'format_failure' if call['status']=='ok' else 'api_failure')
                assert r['output_aliases']==(aliases if valid else [])
                assert r['parse_error']==(error if call['status']=='ok' else None)
                for field in ('input_tokens','output_tokens','total_tokens','reasoning_tokens','cached_input_tokens','api_usage','usage_complete','unknown_cost_attempts','retry_count','finish_reason','hit_output_cap'):
                    assert r[field]==call[field],field
                assert r['target_visible']==(r['target_id'] in c['visible_ids'])
                metrics=ranking_metrics(expected,r['target_id'],10)
                for metric in METRICS:
                    assert abs(metrics[metric]-r[metric])<1e-12
                    if not r['target_visible']:assert r[metric]==0
                for field in MCOST:assert field in r and r[field] is not None and r[field]>=0
                assert r['memory_reuse'] in ('persistent','query_conditioned','none')
                rows.append({k:v for k,v in r.items() if k not in ('messages','memory_text','response')})
            assert shardkeys=={(c['request_id'],c['method']) for c in chosen}
            recorded_attempts=jsonl(shard/'attempts.jsonl')
            assert sorted(recorded_attempts,key=lambda a:(a['call_id'],a['attempt']))==sorted(attempts_checked,key=lambda a:(a['call_id'],a['attempt']))
            assert sum(a.get('cost_unknown',True) for a in attempts_checked)==done['unknown_cost_attempts']
            assert sum(c['input_tokens'] or 0 for c in calls)==done['actual_input_tokens']
            assert sum(c['output_tokens'] or 0 for c in calls)==done['actual_output_tokens']
            assert sum(not c['usage_complete'] for c in calls)==done['actual_usage_unknown_calls']
            assert done['ranking_format_counts']=={fmt:sum(r.get('ranking_format')==fmt for r in data) for fmt in ('json','bare_alias_array')}
            audits.append(dict(reader=reader,shard=str(shard),rows=len(data),valid_outputs=sum(r['valid_output'] for r in data),ranking_format_counts=done['ranking_format_counts'],reader_code_sha256=config['code_sha256'],results_sha256=done['results_sha256']))
            physical.append(dict(reader=reader,stage='query',shard=str(shard),calls=len(calls),input_tokens=done['actual_input_tokens'],output_tokens=done['actual_output_tokens'],reasoning_tokens=sum(c['reasoning_tokens'] or 0 for c in calls),reasoning_known_calls=sum(c['reasoning_tokens'] is not None for c in calls),cached_input_tokens=sum(c['cached_input_tokens'] or 0 for c in calls),usage_unknown_calls=done['actual_usage_unknown_calls'],unknown_cost_attempts=done['unknown_cost_attempts'],seconds=done['physical_seconds'],cost_status='sum of reported provider usage; no unmetered attempts observed' if not done['actual_usage_unknown_calls'] and not done['unknown_cost_attempts'] else 'sum of reported provider usage only; unmetered attempt charges unknown'))
    return rows,audits,physical
def direct_rows(prepared):
    p=Path(prepared)/'direct_results.json'
    if not p.exists():return []
    rows=read(p)
    for r in rows:
        metrics=ranking_metrics(r['ranking'],r['target_id'],10)
        for m in METRICS:assert abs(metrics[m]-r[m])<1e-12
        r.update(reader='direct',input_tokens=0,output_tokens=0,total_tokens=0,memory_reuse='none',valid_output=True,fallback_used=False,usage_complete=True,reasoning_tokens=0,cached_input_tokens=0,**{k:0 for k in MCOST})
    return rows
def summarize(rows):
    groups=defaultdict(list)
    for r in rows:
        cohorts=['all','history:'+('1-4' if r['target_history_length']<=4 else '5+'),'domain:'+r['target_domain']]
        cohorts+=['domain:'+r['target_domain']+'/history:'+('1-4' if r['target_history_length']<=4 else '5+')]
        if r.get('auxiliary_cohort'):cohorts+=['auxiliary']
        if r.get('previous_history_count',0)>0 and r.get('update_matches_fresh_evidence'):cohorts+=['update_eligible']
        for cohort in cohorts:groups[r['reader'],r['method'],cohort].append(r)
    summaries=[]
    for (reader,method,cohort),g in sorted(groups.items()):
        out=dict(reader=reader,method=method,cohort=cohort,users=len({r['user_id'] for r in g}),requests=len(g),valid_outputs=sum(r['valid_output'] for r in g),fallback_rate=float(np.mean([not r['valid_output'] for r in g])),bare_alias_normalized_outputs=sum(r.get('ranking_format')=='bare_alias_array' for r in g),bare_alias_normalization_rate=float(np.mean([r.get('ranking_format')=='bare_alias_array' for r in g])))
        for key in (*METRICS,'input_tokens','output_tokens','total_tokens','reasoning_tokens','cached_input_tokens',*MCOST):
            known=[r[key] for r in g if r.get(key) is not None]
            out[key]=float(np.mean(known)) if known else None
            if key in ('input_tokens','output_tokens','total_tokens','reasoning_tokens','cached_input_tokens'):out[key+'_known_requests']=len(known)
        out['target_coverage']=float(np.mean([r['target_visible'] for r in g]))
        for key in META:
            values={str(r.get(key,'')) for r in g};out[key]=values.pop() if len(values)==1 else 'mixed'
        build=out['memory_build_input_tokens']+out['memory_build_output_tokens']
        update=out['memory_update_input_tokens']+out['memory_update_output_tokens']
        initial=build+update
        out.update(build_tokens=build,update_tokens_per_observed_update=update,memory_initialization_tokens=initial)
        first_use=[r['total_tokens']+sum(r[k] for k in MCOST) for r in g if r['total_tokens'] is not None]
        out['first_use_tokens']=float(np.mean(first_use)) if first_use else None
        out['first_use_tokens_known_requests']=len(first_use)
        for q in (1,5,10,50):
            values=[r['total_tokens']+sum(r[k] for k in MCOST)/(q if r['memory_reuse']=='persistent' else 1) for r in g if r['total_tokens'] is not None]
            out[f'query_plus_memory_over_{q}_queries_no_further_updates']=float(np.mean(values)) if values else None
        summaries.append(out)
    return summaries
def vectors(rows,reader,left,right,metric,cohort='all',right_reader=None,valid_only=False,update_eligible=False):
    index={(r['reader'],r['method'],r['request_id']):r for r in rows};assert len(index)==len(rows)
    a=[r for r in rows if r['reader']==reader and r['method']==left]
    b=[r for r in rows if r['reader']==(right_reader or reader) and r['method']==right]
    common={r['request_id'] for r in a}&{r['request_id'] for r in b}
    assert common,('No common requests',reader,left,right)
    users=defaultdict(list);strata=defaultdict(set)
    for first in a:
        if first['request_id'] not in common:continue
        second=index[right_reader or reader,right,first['request_id']]
        assert first['user_id']==second['user_id'] and first['target_id']==second['target_id']
        group='1-4' if first['target_history_length']<=4 else '5+'
        if cohort!='all' and cohort!=group:continue
        if valid_only and not (first['valid_output'] and second['valid_output']):continue
        if update_eligible and not (first.get('previous_history_count',0)>0 and first.get('update_matches_fresh_evidence')):continue
        if first.get(metric) is None or second.get(metric) is None:continue
        users[first['user_id']].append(first[metric]-second[metric]);strata[first['user_id']].add(group)
    assert all(len(s)==1 for s in strata.values()),'User spans multiple history strata'
    ids=sorted(users)
    return np.array([np.mean(users[u]) for u in ids]),np.array([next(iter(strata[u])) for u in ids])
def comparisons(rows,args):
    primary=[];secondary=[];valid_paired=[];readers=sorted({r['reader'] for r in rows}-{'direct'})
    available={(r['reader'],r['method']) for r in rows}
    for reader in readers:
        if not all((reader,m) in available for m in (args.facts_method,args.compressed_method,args.summary_method,args.none_method)):continue
        for metric in METRICS:
            isprimary=reader==args.primary_reader and metric=='ndcg_at_10'
            d,_=vectors(rows,reader,args.facts_method,args.compressed_method,metric)
            out=dict(reader=reader,contrast='H1_facts_minus_compressed',metric=metric,analysis='intention_to_treat',**summary_stats(d,reader+'H1'+metric,args.bootstrap,args.randomizations if isprimary else 0))
            (primary if isprimary else secondary).append(out)
            d,strata=vectors(rows,reader,args.summary_method,args.none_method,metric)
            out=dict(reader=reader,contrast='H2_summary_benefit_short_minus_long',metric=metric,analysis='intention_to_treat',**interaction(d[strata=='1-4'],d[strata=='5+'],reader+'H2'+metric,args.bootstrap,args.randomizations if isprimary else 0))
            (primary if isprimary else secondary).append(out)
            vd,_=vectors(rows,reader,args.facts_method,args.compressed_method,metric,valid_only=True)
            if len(vd):valid_paired.append(dict(reader=reader,contrast='H1_facts_minus_compressed',metric=metric,analysis='both_outputs_valid_sensitivity',**summary_stats(vd,reader+'validH1'+metric,args.bootstrap)))
            vd,vs=vectors(rows,reader,args.summary_method,args.none_method,metric,valid_only=True)
            if min(sum(vs=='1-4'),sum(vs=='5+'))>=2:valid_paired.append(dict(reader=reader,contrast='H2_summary_benefit_short_minus_long',metric=metric,analysis='both_outputs_valid_sensitivity',**interaction(vd[vs=='1-4'],vd[vs=='5+'],reader+'validH2'+metric,args.bootstrap)))
        for domain in sorted({r['target_domain'] for r in rows if r['reader']==reader}):
            domain_rows=[r for r in rows if r['target_domain']==domain]
            d,strata=vectors(domain_rows,reader,args.summary_method,args.none_method,'ndcg_at_10')
            if min(sum(strata=='1-4'),sum(strata=='5+'))>=2:secondary.append(dict(reader=reader,contrast='H2_history_interaction_within_domain',metric='ndcg_at_10',cohort='domain:'+domain,scope='exploratory_domain_check',**interaction(d[strata=='1-4'],d[strata=='5+'],reader+'domainH2'+domain,args.bootstrap)))
            for history in ('1-4','5+'):
                for metric in METRICS:
                    cell,_=vectors(domain_rows,reader,args.summary_method,args.none_method,metric,cohort=history)
                    if len(cell):secondary.append(dict(reader=reader,contrast='summary_increment_domain_history',metric=metric,domain=domain,history_group=history,cohort='domain:'+domain+'/history:'+history,scope='exploratory_domain_history_cell',**summary_stats(cell,reader+domain+history+metric,args.bootstrap)))
        for metric in ('input_tokens','output_tokens','total_tokens'):
            d,_=vectors(rows,reader,args.facts_method,args.compressed_method,metric)
            if len(d):secondary.append(dict(reader=reader,contrast='H1_facts_minus_compressed_tokens',metric=metric,cohort='all',scope='metered_pair_cost',**summary_stats(d,reader+'H1cost'+metric,args.bootstrap)))
    assert len(primary)==2,'Primary methods/reader missing';holm(primary)
    for r in primary:r.update(scope='primary_Holm2',decision=('positive difference supported' if r['mean']>0 else 'opposite difference supported') if r['p_holm']<.05 else 'difference not established; not equivalence')
    specs=[]
    for reader in readers:
        for m in ('cf_recent64','cf_recent128','cf_recent256','cf_retrieved128','cf_compressed128','cf_summary64','cf_summary128','cf_summary256','cf_cross_summary128','cf_updated128'):
            specs.append(dict(reader=reader,left=m,right='cf_none',name=m+'_minus_none'))
        for left,right in [('cf_recent256','cf_recent64'),('cf_summary256','cf_summary64'),('cf_recent128','cf_summary128'),('cf_retrieved128','cf_summary128'),('cf_cross_summary128','cf_summary128'),('cf_updated128','cf_summary128'),('sas_recent128','sas_none'),('sas_summary128','sas_none'),('content_summary128','content_none'),('text20_summary128','text50_summary128'),('cf_none','text20_summary128'),('cf_summary128','text20_summary128'),('cf_source_none','cf_none'),('cf_source_summary128','cf_summary128'),('cf_source_cross128','cf_source_summary128')]:
            specs.append(dict(reader=reader,left=left,right=right,name=left+'_minus_'+right))
        specs.append(dict(reader=reader,left='cf_updated128',right='cf_summary128',name='updated_minus_fresh_matched_evidence',update_eligible=True))
        for left,right in [('cf_none','direct_cf20'),('cf_summary128','direct_cf20'),('sas_none','direct_sas20'),('sas_summary128','direct_sas20'),('content_none','direct_content20'),('content_summary128','direct_content20'),('cf_source_none','direct_cf_source20')]:
            specs.append(dict(reader=reader,left=left,right=right,right_reader='direct',name=left+'_minus_'+right))
    for left,right in [('direct_cf20','direct_cf50'),('direct_sas20','direct_sas50'),('direct_content20','direct_content50')]:
        specs.append(dict(reader='direct',left=left,right=right,name=left+'_minus_'+right))
    specs=[s for s in specs if (s['reader'],s['left']) in available and (s.get('right_reader',s['reader']),s['right']) in available]
    if args.comparisons:specs.extend(read(args.comparisons))
    names=set()
    for spec in specs:
        key=spec['reader'],spec['name'];assert key not in names,('Duplicate comparison name',key);names.add(key)
        for metric in METRICS:
            for cohort in spec.get('cohorts',['all','1-4','5+']):
                d,_=vectors(rows,spec['reader'],spec['left'],spec['right'],metric,cohort,spec.get('right_reader'),update_eligible=spec.get('update_eligible',False))
                if not len(d):continue
                secondary.append(dict(reader=spec['reader'],contrast=spec['name'],metric=metric,cohort=cohort,scope='secondary_unadjusted',analysis='intention_to_treat',**summary_stats(d,json.dumps(spec,sort_keys=True)+metric+cohort,args.bootstrap)))
                vd,_=vectors(rows,spec['reader'],spec['left'],spec['right'],metric,cohort,spec.get('right_reader'),valid_only=True,update_eligible=spec.get('update_eligible',False))
                if len(vd):valid_paired.append(dict(reader=spec['reader'],contrast=spec['name'],metric=metric,cohort=cohort,scope='valid_paired_sensitivity',analysis='both_outputs_valid',**summary_stats(vd,'valid'+json.dumps(spec,sort_keys=True)+metric+cohort,args.bootstrap)))
    return primary,secondary,valid_paired
def design_audit(prepared,cases):
    requests=read(prepared/'requests.json');selection=read(prepared/'selection.json');jobs=read(prepared/'writer_jobs.json')
    qs={q['id']:q for q in requests};sel={r['request_id']:r for r in selection};by={(c['request_id'],c['method']):c for c in cases}
    core={'cf_none','cf_recent128','cf_summary128','cf_retrieved128','cf_compressed128'}
    auxiliary=set()
    for domain in {q['target_domain'] for q in requests}:
        ordered=sorted((q for q in requests if q['target_domain']==domain),key=lambda q:digest([q['id'],'v6-auxiliary']))
        auxiliary.update(q['id'] for q in ordered[:128])
    assert len(qs)==800 and len(auxiliary)==256 and len(cases)==8608
    counts=Counter(c['method'] for c in cases)
    assert len(counts)==23 and all(n==(800 if name in core else 256) for name,n in counts.items())
    for c in cases:assert c['auxiliary_cohort']==(c['request_id'] in auxiliary)
    jobindex={(j['request_id'],j['name']):j for j in jobs}
    for rid,q in qs.items():
        assert all((rid,m) in by for m in core)
        assert all(e['timestamp']<q['target_timestamp'] for e in q['history']+q['source_history'])
        assert sel[rid]['history_sha256']==digest(q['history']) and sel[rid]['source_history_sha256']==digest(q['source_history'])
        facts=by[rid,'cf_retrieved128'];compressed=by[rid,'cf_compressed128'];none=by[rid,'cf_none']
        assert facts['selected_event_indices']==compressed['selected_event_indices']
        assert jobindex[rid,'compressed128']['evidence_sha256']==digest(facts['memory_text'])
        for name in core:
            c=by[rid,name];assert c['visible_ids']==none['visible_ids'] and c['alias_to_item']==none['alias_to_item']
            assert c['messages'][1]['content'].split('\nCandidates:\n',1)[1]==none['messages'][1]['content'].split('\nCandidates:\n',1)[1]
        assert jobindex[rid,'summary128']['evidence_sha256']==digest(sel[rid]['variants']['raw'])
        if rid in auxiliary:
            cross=jobindex[rid,'cross_summary128']['evidence_text'];raw=sel[rid]['variants']['raw']
            assert cross==raw or cross.startswith(raw+'\n')
            assert by[rid,'text50_retrieved128']['memory_kind']=='poolretrieved128'
    return dict(status='passed',core_users=800,auxiliary_users=256,prepared_cases=len(cases),core_methods=sorted(core),H1_exact_evidence=True,primary_candidate_payload_identical=True,auxiliary_hash_selection_exact=True,persistent_writer_uses_only_history=True,cross_preserves_all_target_evidence=True,text50_retrieval_uses_full50=True)
def writer_audit(prepared,cases,paths):
    jobs=read(prepared/'writer_jobs.json');jobindex={(j['request_id'],j['name']):j for j in jobs};allcalls={};physical=[]
    for path in paths:
        path=Path(path);shard=path.parent;config=read(shard/'config.json');done=read(shard/'DONE.json');calls=jsonl(path)
        assert config['schema']=='memory-boundary-api-v1' and config['stage']=='writer'
        assert config['source_sha256']==hashlib.sha256((prepared/'writer_jobs.json').read_bytes()).hexdigest()
        chosen=[j for j in jobs if j['request_index']%config['shards']==config['shard']]
        assert config.get('max_requests') is None
        assert config['selected_jobs_sha256']==digest(chosen) and config['selected_jobs']==len(chosen)
        assert done['config_sha256']==digest(config) and done['records_sha256']==digest(calls) and done['jobs']==len(calls)==len(chosen)
        bystage=defaultdict(list);attempts_checked=[]
        for call in calls:
            assert call['call_id'] not in allcalls
            allcalls[call['call_id']]=call;bystage[call['stage']].append(call)
            j=jobindex[call['request_id'],call['name']]
            assert call['status']=='ok' and call['usage_complete'] and call['evidence_sha256']==j['evidence_sha256']
            assert call['request']['max_tokens']==j['cap'] and call['request']['model']==config['model']
            attempts=api_call_audit(shard,call,max_attempts=1+config.get('http_retries',1));attempts_checked.extend(dict(call_id=call['call_id'],**a) for a in attempts)
        assert sum(c['input_tokens'] for c in calls)==done['input_tokens'] and sum(c['output_tokens'] for c in calls)==done['output_tokens']
        assert sorted(jsonl(shard/'attempts.jsonl'),key=lambda a:(a['call_id'],a['attempt']))==sorted(attempts_checked,key=lambda a:(a['call_id'],a['attempt']))
        assert sum(a.get('cost_unknown',True) for a in attempts_checked)==done['unknown_cost_attempts']
        for stage,g in bystage.items():
            physical.append(dict(reader='memory_writer',stage=stage,ledger=str(path),calls=len(g),input_tokens=sum(c['input_tokens'] for c in g),output_tokens=sum(c['output_tokens'] for c in g),reasoning_tokens=sum(c['reasoning_tokens'] or 0 for c in g),reasoning_known_calls=sum(c['reasoning_tokens'] is not None for c in g),cached_input_tokens=sum(c['cached_input_tokens'] or 0 for c in g),usage_unknown_calls=0,unknown_cost_attempts=sum(c['unknown_cost_attempts'] for c in g),seconds=sum(c['elapsed_seconds'] for c in g),cost_status='sum of reported provider usage; no unmetered attempts observed' if not any(c['unknown_cost_attempts'] for c in g) else 'sum of reported provider usage only; unmetered attempt charges unknown'))
    assert {(c['request_id'],c['name']) for c in allcalls.values()}==set(jobindex),'Missing/extra writer jobs'
    for call in allcalls.values():
        j=jobindex[call['request_id'],call['name']];messages=json.loads(json.dumps(j['messages']))
        if j['stage']=='update':
            if j.get('previous'):
                prior=allcalls[call['previous_call_id']];assert prior['request_id']==j['request_id'] and prior['name']==j['previous'];previous=prior['text']
            else:assert call['previous_call_id'] is None;previous='No earlier recorded interactions.'
            messages[1]['content']=messages[1]['content'].replace('{previous_summary}',previous)
        assert call['request']['messages']==messages,'Writer evidence or update predecessor mismatch'
    for c in cases:
        for stage in ('build','update'):
            cid=c.get('memory_'+stage+'_call_id')
            if cid is None:
                assert c['memory_'+stage+'_input_tokens']==c['memory_'+stage+'_output_tokens']==0
            else:
                call=allcalls[cid];assert call['request_id']==c['request_id'] and call['stage']==stage
                for direction in ('input','output'):assert c['memory_'+stage+'_'+direction+'_tokens']==call[direction+'_tokens']
        if c['memory_call_ids']:
            final=allcalls[c['memory_call_ids'][-1]]
            assert c['memory_text']==final['text'],'API memory text was clipped or altered'
    return physical,dict(status='passed',physical_writer_calls=len(allcalls),case_cost_references_verified=len(cases),writer_text_unchanged=True,writer_predecessors_and_prompts_verified=True)
def lifecycle_analysis(rows,args):
    enriched=[]
    for original in rows:
        row=dict(original);build=row['memory_build_input_tokens']+row['memory_build_output_tokens'];update=row['memory_update_input_tokens']+row['memory_update_output_tokens']
        row['memory_initialization_tokens']=build+update
        row['refresh_tokens']=update if row.get('memory_kind')=='updated128' else build
        row['first_use_tokens']=row['total_tokens']+build+update if row['total_tokens'] is not None else None
        enriched.append(row)
    available={(r['reader'],r['method']) for r in enriched}
    specifications=[
      ('cf_compressed128','cf_retrieved128','compression_minus_facts',False),
      ('text50_summary128','text50_raw','persistent_summary_minus_raw',False),
      ('text20_summary128','text50_summary128','candidate20_minus_candidate50',False),
      ('cf_updated128','cf_summary128','update_minus_fresh_matched_evidence',True),
      ('cf_cross_summary128','cf_summary128','cross_summary_minus_target_summary',False)]
    contrasts=[]
    for left,right,label,eligible in specifications:
        if not all((args.primary_reader,m) in available for m in (left,right)):continue
        for metric in ('input_tokens','output_tokens','total_tokens','memory_initialization_tokens','refresh_tokens','first_use_tokens'):
            d,_=vectors(enriched,args.primary_reader,left,right,metric,update_eligible=eligible)
            if len(d):contrasts.append(dict(reader=args.primary_reader,contrast=label,metric=metric,scope='exploratory_cost_paired_common_users',**summary_stats(d,label+metric,args.bootstrap)))
    breakeven=[]
    left,right='text50_summary128','text50_raw'
    if all((args.primary_reader,m) in available for m in (left,right)):
        index={(r['reader'],r['method'],r['request_id']):r for r in enriched}
        pairs=[]
        for r in enriched:
            key=args.primary_reader,right,r['request_id']
            if r['reader']==args.primary_reader and r['method']==left and key in index:
                other=index[key]
                if r['total_tokens'] is not None and other['total_tokens'] is not None:pairs.append((r,other))
        if pairs:
            saving=float(np.mean([b['total_tokens']-a['total_tokens'] for a,b in pairs]))
            build=float(np.mean([a['memory_initialization_tokens']-b['memory_initialization_tokens'] for a,b in pairs]))
            breakeven.append(dict(reader=args.primary_reader,comparison='text50_summary128 versus text50_raw',paired_users=len(pairs),mean_query_tokens_saved=saving,mean_initialization_tokens_extra=build,queries_to_break_even=max(1,int(np.ceil(build/saving))) if saving>0 else None,interpretation='Accounting scenario using fixed observed average query costs; same persistent memory version, no updates. Not a longitudinal quality measurement. No finite break-even when query savings <=0.'))
    return contrasts,breakeven
def plots(out,summary,primary,args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(16,4.8),constrained_layout=True)
    allrows=[r for r in summary if r['cohort']=='auxiliary' and r['reader']==args.primary_reader and r['total_tokens'] is not None]
    for family,color in [('cf_recent','#2878b5'),('cf_summary','#d67b20')]:
        g=sorted([r for r in allrows if r['method'] in [family+str(b) for b in (64,128,256)]],key=lambda r:r['total_tokens'])
        if g:axes[0].plot([r['total_tokens'] for r in g],[r['ndcg_at_10'] for r in g],'-o',label=family,color=color)
        for r in g:axes[0].annotate(r['method'].replace(family,''),(r['total_tokens'],r['ndcg_at_10']),fontsize=8,xytext=(3,4),textcoords='offset points')
    for m,marker in [(args.none_method,'s'),(args.facts_method,'^'),(args.compressed_method,'D')]:
        for r in allrows:
            if r['method']==m:axes[0].scatter(r['total_tokens'],r['ndcg_at_10'],marker=marker,label=m)
    axes[0].set(xlabel='Actual query input + output tokens',ylabel='NDCG@10',title='Quality and actual query cost (auxiliary cohort)');axes[0].legend(fontsize=7)
    for i,r in enumerate(primary):axes[1].errorbar(r['mean'],i,xerr=[[max(0,r['mean']-r['ci_low'])],[max(0,r['ci_high']-r['mean'])]],fmt='o',capsize=4)
    axes[1].axvline(0,color='gray',ls='--');axes[1].set(yticks=range(2),yticklabels=['Facts − compressed','Summary effect: short − long'],xlabel='NDCG difference (95% bootstrap CI)',title='Prespecified comparisons')
    chosen=[r for r in allrows if r['method'] in (args.none_method,args.facts_method,args.compressed_method,args.summary_method)]
    axes[2].bar(range(len(chosen)),[r['total_tokens'] for r in chosen],color='#2878b5',label='Query')
    axes[2].bar(range(len(chosen)),[r['memory_initialization_tokens'] for r in chosen],bottom=[r['total_tokens'] for r in chosen],color='#d67b20',label='Construction')
    axes[2].set(xticks=range(len(chosen)),xticklabels=[r['method'] for r in chosen],ylabel='LLM tokens',title='First use: construction + query');axes[2].tick_params(axis='x',labelrotation=55,labelsize=8);axes[2].legend(fontsize=8)
    for ax in axes:ax.grid(axis='y',alpha=.2)
    fig.savefig(out/'memory_boundary.png',dpi=180);fig.savefig(out/'memory_boundary.pdf');plt.close(fig)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='runs/memory_boundary_v6/llm');p.add_argument('--prepared',default='runs/memory_boundary_v6/llm/prepared');p.add_argument('--output',default='reports/memory_boundary_v6/results')
    p.add_argument('--primary-reader',default='glm53');p.add_argument('--readers',nargs='*',default=['glm53','glm53flash']);p.add_argument('--facts-method',default='cf_retrieved128');p.add_argument('--compressed-method',default='cf_compressed128');p.add_argument('--summary-method',default='cf_summary128');p.add_argument('--none-method',default='cf_none')
    p.add_argument('--comparisons',help='JSON list: reader,left,right,name,optional right_reader/cohorts');p.add_argument('--memory-ledger',action='append',default=[])
    p.add_argument('--bootstrap',type=int,default=20000);p.add_argument('--randomizations',type=int,default=100000);p.add_argument('--audit-only',action='store_true');p.add_argument('--no-plots',action='store_true')
    a=p.parse_args();assert a.bootstrap>=20000 and a.randomizations>=100000
    prepared=Path(a.prepared);out=Path(a.output);cases=read(prepared/'cases.json')
    manifest=read(prepared/'manifest.json');assert manifest['cases_sha256']==digest(cases)
    assert read(prepared/'DONE.json')['manifest_sha256']==digest(manifest)
    assert (prepared/'DONE.json').exists(),'Prepared cases incomplete'
    groups=preflight(a.run,cases,a.readers)
    for shards in groups.values():
        for shard,config in shards:assert config['source_sha256']==hashlib.sha256((prepared/'cases.json').read_bytes()).hexdigest()
    rows,audits,physical=load_api_complete(cases,groups);rows.extend(direct_rows(prepared))
    design=design_audit(prepared,cases)
    paths=a.memory_ledger or sorted((prepared.parent/'writer').glob('shard_*/calls.jsonl'))
    if not paths:raise ValueError('Missing physical writer ledgers')
    writer_costs,writer_checks=writer_audit(prepared,cases,paths);physical.extend(writer_costs)
    out.mkdir(parents=True,exist_ok=True)
    audit=dict(status='passed',users=len({c['user_id'] for c in cases}),requests=len({c['request_id'] for c in cases}),logical_rows=len(rows),cases_sha256=digest(cases),shards=audits,memory_physical_ledger_provided=True,design_checks=design,writer_checks=writer_checks,report_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump(out/'audit.json',audit)
    if a.audit_only:print(json.dumps(audit,indent=2));return
    primary,secondary,valid_paired=comparisons(rows,a);summary=summarize(rows)
    cost_contrasts,break_even=lifecycle_analysis(rows,a)
    limits=['Fixed target-injected candidate ranking; all requests retained, including targets removed by compression. This is not full-catalog recommendation.',
      'H1 uses exactly the same selected facts. Reference Qwen evidence caps and API output caps are different units; no equal-token-budget claim. Compare measured provider usage beside quality.',
      'H2 is observed history-group heterogeneity, not the causal effect of history length. A positive short-minus-long interaction does not establish a positive summary benefit in either group; read the separate short/long effects. Full-period filtering is not true new-user cold start.',
      'Two GLM5.3 primary NDCG tests use Holm correction; displayed 95% user-bootstrap CIs are unadjusted. GLM5.3-flash and all auxiliary comparisons are exploratory. Paired comparisons use common requests, never unequal sample means.',
      'A nonsignificant difference does not establish quality equivalence; no noninferiority margin was prespecified.',
      'Persistent summaries can amortize across queries sharing one memory version. Query-conditioned summaries are charged on every request.',
      'Physical seconds sum per-request latencies (including recorded retries); concurrent requests overlap, so this is not wall-clock runtime.',
      'Update tokens are per observed update; first-use cost includes earlier build plus measured update plus query. Reuse scenarios assume no further update. Zero LLM tokens do not mean zero backend computation.',
      'Exact full-string bare-alias arrays are deterministically normalized; this rate is reported separately from true invalid outputs. No prose extraction or LLM repair is allowed.',
      'Invalid or failed reader outputs retain the user and use frozen display-order fallback. Valid-paired sensitivity retains only requests where both compared outputs are valid; it can be selection-biased.',
      'Provider completion usage includes reported reasoning tokens; reasoning is not added twice. Cached input is shown without subtraction. Cost tables sum reported usage and list unknown_cost_attempts separately; charges for rejected, interrupted, or retried attempts without usage are unknown. These are not asserted to be a complete invoice. Archived copies and smoke runs are excluded.',
      'The content reader still uses a CF-selected shortlist: its scores and score-sorted display order replace the CF tool output, not the entire collaborative pipeline. Original50 offline content/CF plus real/empty/donor histories address collaborative-prior attribution separately.']
    for name,value in [('primary',primary),('secondary',secondary),('valid_paired',valid_paired),('cost_contrasts',cost_contrasts),('break_even',break_even),('summary',summary),('physical_costs',physical),('logical_results',rows),('interpretation',{'limitations':limits})]:
        dump(out/(name+'.json'),value)
        if name not in ('logical_results','interpretation'):csvwrite(out/(name+'.csv'),value)
    page='<!doctype html><meta charset="utf-8"><title>Personal memory boundary</title><style>body{font:16px sans-serif;max-width:1450px;margin:30px auto;padding:20px}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:6px;text-align:right}li{margin:8px}</style><h1>Personal memory: benefit and cost</h1>'
    page+='<h2>Prespecified comparisons</h2>'+table(primary,['reader','contrast','users','mean','ci_low','ci_high','p_two_sided','p_holm','decision'])
    page+='<h2>History interaction components</h2>'+table([r for r in primary if r['contrast']=='H2_summary_benefit_short_minus_long'],['reader','short_users','long_users','short_mean','long_mean','mean'])
    page+='<h2>All users</h2>'+table([r for r in summary if r['cohort']=='all'],['reader','method','users','ndcg_at_10','recall_at_10','fallback_rate','bare_alias_normalization_rate','input_tokens','output_tokens','total_tokens_known_requests','build_tokens','update_tokens_per_observed_update','first_use_tokens','target_coverage'])
    page+='<h2>History groups</h2>'+table([r for r in summary if r['cohort'].startswith('history:')],['reader','method','cohort','users','ndcg_at_10','recall_at_10','total_tokens'])
    page+='<h2>Summary increment: domain × history</h2><p>Paired summary-minus-none effects inside each observed domain/history cell. These exploratory cells check whether the pooled history interaction reflects domain composition.</p>'+table([r for r in secondary if r['contrast']=='summary_increment_domain_history'],['reader','domain','history_group','metric','users','mean','ci_low','ci_high'])
    page+='<h2>Secondary comparisons</h2>'+table(secondary,['reader','contrast','cohort','metric','users','mean','ci_low','ci_high'])
    page+='<h2>Valid-paired sensitivity</h2><p>Both outputs must be valid on the same request. These selected subsets are sensitivity analyses, not replacements for the primary all-user comparisons.</p>'+table(valid_paired,['reader','contrast','cohort','metric','users','mean','ci_low','ci_high'])
    page+='<h2>Paired lifecycle cost comparisons</h2>'+table(cost_contrasts,['contrast','metric','users','mean','ci_low','ci_high'])
    page+='<h2>Persistent-summary reuse scenario</h2>'+table(break_even,['comparison','paired_users','mean_query_tokens_saved','mean_initialization_tokens_extra','queries_to_break_even','interpretation'])
    page+='<h2>Physical costs</h2>'+table(physical,['reader','stage','calls','input_tokens','output_tokens','reasoning_tokens','usage_unknown_calls','unknown_cost_attempts','cost_status','seconds'])
    page+='<h2>Interpretation limits</h2><ul>'+''.join('<li>'+html.escape(s)+'</li>' for s in limits)+'</ul>'
    if not a.no_plots:plots(out,summary,primary,a);page+='<img src="memory_boundary.png" style="max-width:100%">'
    (out/'results.html').write_text(page);print(json.dumps(dict(primary=primary,audit=audit,physical_costs=physical),indent=2))
if __name__=='__main__':main()

