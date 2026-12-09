#!/usr/bin/env python3
"""Offline complete-family analysis; no model calls or frozen input writes."""
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/memory_independent_confirmation_v1'
OUT=ROOT/'reports/memory_independent_confirmation_v1'
QWEN='Qwen2.5-7B-Instruct'
MISTRAL='Mistral-7B-Instruct-v0.3'
SEED=20261117
N_USERS=196
N_CORE=N_USERS*7

def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)

def metric(record,target):
    if not record['valid']:return {'hr':0.,'ndcg':0.,'rank':None}
    rank=record['ranking'].index(target)+1 if target in record['ranking'] else None
    return {'hr':float(rank is not None),'ndcg':1/math.log2(rank+1) if rank else 0.,'rank':rank}

def interval(values,labels,level=.975):
    rng=np.random.default_rng(SEED); sims=np.zeros(10000); point=0.; sizes={}; counts={}
    domains=sorted({r['target_domain'] for r in labels.values()})
    for domain in domains:
        groups=defaultdict(list)
        for u,v in values.items():
            if labels[u]['target_domain']==domain:groups[labels[u]['donor_component_id']].append(float(v))
        if not groups:return {'status':'NOT_ESTIMABLE_MISSING_DOMAIN','n':len(values)}
        keys=sorted(groups);sums=np.array([sum(groups[k]) for k in keys]);ns=np.array([len(groups[k]) for k in keys])
        weight=1/len(domains)
        point+=weight*sums.sum()/ns.sum();sizes[domain]=int(ns.sum());counts[domain]=len(keys)
        ix=rng.integers(0,len(keys),size=(10000,len(keys)))
        sims+=weight*sums[ix].sum(axis=1)/ns[ix].sum(axis=1)
    lo,hi=np.quantile(sims,[(1-level)/2,1-(1-level)/2])
    return {'status':'ESTIMATED','n':len(values),'mean':float(point),'ci':[float(lo),float(hi)],
            'confidence':level,'n_by_domain':sizes,'components_by_domain':counts,'bootstrap_replicates':10000,
            'nonzero_user_contrasts':sum(float(v)!=0 for v in values.values()),
            'degenerate_bootstrap':bool(lo==hi),
            'precision_warning':'A degenerate empirical bootstrap interval is not evidence of population equivalence; rare discordances may remain unobserved.' if lo==hi else None}

def paired_case_ci(values,level=.95):
    x=np.asarray(values,dtype=float);rng=np.random.default_rng(SEED)
    sims=x[rng.integers(0,len(x),size=(10000,len(x)))].mean(axis=1)
    return {'n':len(x),'mean':float(x.mean()),'ci':[float(v) for v in np.quantile(sims,[(1-level)/2,1-(1-level)/2])],
            'confidence':level,'bootstrap_unit':'synthetic case'}

def independent_validity(r):
    body=json.loads(r['raw_response']);text=body['choices'][0]['message']['content']
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError('duplicate key')
            d[k]=v
        return d
    try:
        parsed=json.loads(text,object_pairs_hook=unique);rank=parsed['ranking']
        allowed={c['alias'] for c in json.loads(r['payload']['messages'][1]['content'])['candidates']}
        valid=(isinstance(parsed,dict) and set(parsed)=={'ranking'} and isinstance(rank,list)
            and len(rank)==10 and all(isinstance(x,str) for x in rank) and len(set(rank))==10
            and set(rank)<=allowed and body['choices'][0]['finish_reason']=='stop')
        return valid,rank if valid else None
    except Exception:return False,None

def model_analysis(model,labels,metrics,by,recs,fallbacks):
    core=[r for r in recs if r['model']==model and r['stage']=='core']
    stage=RUN/'stages'/('qwen_core.result.json' if model==QWEN else 'mistral_core.result.json')
    if len(core)!=N_CORE or not stage.exists() or not read(stage)['passed']:
        return {'status':'NOT_ESTIMABLE_INCOMPLETE_FAMILY','core_records':len(core)}
    result={'status':'COMPLETE','n':N_USERS,'policies':{},'means':{}}
    cf={u:metric({'valid':True,'ranking':r['cf_ranking']},next(c['alias'] for c in r['candidates'] if c['item_id']==r['target_item_id'])) for u,r in labels.items()}
    result['direct_cf']={m:sum(v[m] for v in cf.values())/len(cf) for m in ['hr','ndcg']}
    arms=['F','N','M1','M3','M4','D1','M1r']
    badwriters={r['user_id'] for r in fallbacks}
    for arm in arms:
        xs=[metrics[(model,u,arm)] for u in labels if (model,u,arm) in metrics]
        result['means'][arm]={'n':len(xs),'valid':sum(x['valid'] for x in xs),
            'hr':sum(x['hr'] for x in xs)/len(xs),'ndcg':sum(x['ndcg'] for x in xs)/len(xs)}
    for policy in ['strict_zero','common_valid','no_writer_fallback_common_valid']:
        users=list(labels)
        if policy!='strict_zero':users=[u for u in users if all(metrics[(model,u,a)]['valid'] for a in arms[:-1])]
        if policy.startswith('no_writer'):users=[u for u in users if u not in badwriters and labels[u]['donor_user_id'] not in badwriters]
        h1=interval({u:metrics[(model,u,'M1')]['hr']-metrics[(model,u,'D1')]['hr'] for u in users},labels)
        repeat=[u for u in users if labels[u]['repeat_selected']]
        if policy!='strict_zero':repeat=[u for u in repeat if metrics[(model,u,'M1r')]['valid']]
        ds={};noises=[];variants=[];ordered=0
        for u in repeat:
            h=[metrics[(model,u,a)]['hr'] for a in ['M1','M3','M4']]
            variant=sum(h[i]!=h[j] for i in range(3) for j in range(i+1,3))/3
            noise=float(h[0]!=metrics[(model,u,'M1r')]['hr'])
            ds[u]=variant-noise;noises.append(noise);variants.append(variant)
            a=by[(model,'core',u,'M1',1)];b=by[(model,'core',u,'M1r',1)]
            assert a['request_sha256']==b['request_sha256'],'Repeat payload mismatch'
            ordered+=int(a.get('ranking')!=b.get('ranking'))
        summary={'H1_M1_minus_D1':h1,'H2_variant_minus_repeat_disagreement':interval(ds,labels),
            'repeat_n':len(repeat),'repeat_hit_changes':int(sum(noises)),
            'repeat_ordered_top10_changes':ordered,'variant_pair_disagreement':sum(variants)/len(variants) if variants else None,'secondary':{}}
        if repeat and not sum(noises):summary['zero_repeat_binomial_upper95_descriptive']=1-.05**(1/len(repeat))
        for a,b in [('F','M1'),('M3','M1'),('M4','M1'),('M1','N')]:
            summary['secondary'][a+'-'+b]={m:interval({u:metrics[(model,u,a)][m]-metrics[(model,u,b)][m] for u in users},labels,.95) for m in ['hr','ndcg']}
        for a in ['F','N','M1']:
            summary['secondary'][a+'-C']={m:interval({u:metrics[(model,u,a)][m]-cf[u][m] for u in users},labels,.95) for m in ['hr','ndcg']}
        result['policies'][policy]=summary
    return result

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    labels={r['user_id']:r for r in read(RUN/'prepared/confirmation.json')}
    targets={u:next(c['alias'] for c in r['candidates'] if c['item_id']==r['target_item_id']) for u,r in labels.items()}
    recs=[read(p) for p in sorted((RUN/'records').glob('*.json'))]
    by={(r['model'],r['stage'],r['user_id'],r['arm'],r['repeat']):r for r in recs}
    assert len(by)==len(recs),'Duplicate analyzed cell'
    errors=[];per=[]
    for r in recs:
        if r.get('execution_unknown') or not r.get('physical_record_reconciled') or r['stage'].startswith('writer'):continue
        valid,rank=independent_validity(r)
        if valid!=r['valid'] or (valid and rank!=r['ranking']):errors.append(r['call_id'])
        if r['stage']=='core':
            m=metric(r,targets[r['user_id']]);per.append({'model':r['model'],'user_id':r['user_id'],
                'arm':r['arm'],'valid':r['valid'],**m,'target_domain':labels[r['user_id']]['target_domain']})
    attempts=[json.loads(line) for line in (RUN/'attempts.jsonl').read_text().splitlines()] if (RUN/'attempts.jsonl').exists() else []
    frozen_ok=all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in read(RUN/'FREEZE.json')['files'].items())
    integrity={'attempts':len(attempts),'records':len(recs),'unique_attempt_ids':len({r['call_id'] for r in attempts}),
        'physical_receipts_verified':sum(bool(r.get('physical_record_reconciled')) for r in recs),
        'unknown_execution':sum(bool(r.get('execution_unknown')) for r in recs),
        'independent_output_discrepancies':errors,'frozen_inputs_unchanged':frozen_ok,
        'by_model_stage':dict(Counter(r['model']+'/'+r['stage'] for r in recs)),
        'invalid_by_model_stage_arm':dict(Counter(r['model']+'/'+r['stage']+'/'+r['arm'] for r in recs if not r['valid']))}
    assert not errors and frozen_ok,'Independent validity/freeze check failed'
    metrics={(r['model'],r['user_id'],r['arm']):r for r in per}
    fallbacks=read(RUN/'writer_fallbacks.json') if (RUN/'writer_fallbacks.json').exists() else []
    analyses={model:model_analysis(model,labels,metrics,by,recs,fallbacks) for model in [QWEN,MISTRAL]}
    extras={}
    cases=read(RUN/'positive_control/cases.json')
    pos=[r for r in recs if r['stage']=='positive']
    if len(pos)==200 and (RUN/'stages/positive.result.json').exists() and read(RUN/'stages/positive.result.json')['passed']:
        rows={(r['user_id'],r['arm']):r for r in pos}
        ds=[metric(rows[(c['user_id'],'MATCH')],c['target_alias'])['hr']-metric(rows[(c['user_id'],'MISMATCH')],c['target_alias'])['hr'] for c in cases]
        extras['synthetic_positive']=paired_case_ci(ds)
        extras['synthetic_positive']['scope']='Synthetic known preference compatibility only, not natural recommendation utility'
    layout=[r for r in recs if r['stage']=='layout']
    if len(layout)==N_USERS*2 and (RUN/'stages/layout.result.json').exists() and read(RUN/'stages/layout.result.json')['passed']:
        rows={(r['user_id'],r['arm']):r for r in layout};users={r['user_id'] for r in layout}
        extras['layout']={m:interval({u:metric(rows[(u,'PARAGRAPH')],targets[u])[m]-metric(rows[(u,'LINE')],targets[u])[m] for u in users},labels,.95) for m in ['hr','ndcg']}
        extras['layout']['scope']='Whitespace layout; same normalized source text; not semantic compression'
    coverage={d:{'n':sum(r['target_domain']==d for r in labels.values()),
        'covered':sum(r['target_domain']==d and r['metadata']['natural_cf_top50_contains_target'] for r in labels.values())}
        for d in sorted({r['target_domain'] for r in labels.values()})}
    output={'schema':'memory-independent-analysis-v1','generated_utc':datetime.now(timezone.utc).isoformat(),
        'integrity':integrity,'models':analyses,'diagnostics':extras,'natural_cf_top50':coverage,
        'writer_fallbacks':fallbacks,'human_factuality_verified':False,'model_calls_by_analysis':0,
        'bootstrap_note':'Pair-component resampling within domain, fixed 50/50 weights; 97.5% two-primary family per reader; secondary95%',
        'sensitivity_note':'Common-valid/no-writer-fallback are selected subsets; incomplete donor pairs use sampled component sums divided by sampled observed-member counts. Zero-repeat binomial upper limits are descriptive and do not correct pair dependence.',
        'interpretation':'Sample-limited fresh-user replication (196, original 400-user feasibility gate failed). Conditional ranking; no equivalence or mechanism assertion from non-significance',
        'feasibility_amendment':read(RUN/'AMENDMENT.json')}
    save(OUT/'analysis.json',output);save(OUT/'integrity.json',integrity)
    if per:
        with (OUT/'per_user.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    print(json.dumps({'report':str(OUT/'analysis.json'),'models':{k:v['status'] for k,v in analyses.items()},'records':len(recs)}),flush=True)

if __name__=='__main__':main()
