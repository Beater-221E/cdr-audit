#!/usr/bin/env python3
"""Frozen v7 confirmation analysis. No development effects are reported."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import numpy as np
from plan_evidence_coverage_power import (
 ROOT,METHODS,PRIMARY,ensure,sha256,load_rows,req_id,domain,target,candidates,
 validate_requests,validate_predictions,ranking_metrics,contrast_values,file_record,write_json,
 load_terminal_ledger,validate_call_link)
P_REPLICATES=100000
CI_REPLICATES=20000
ANALYSIS_SEED=2026110711
DIRECT=('direct_full','direct_masked')
ALL_METHODS=DIRECT+METHODS


def rng_for(name):
    seed=int(hashlib.sha256(f'{ANALYSIS_SEED}|{name}'.encode()).hexdigest()[:16],16)
    return np.random.default_rng(seed)


def bootstrap(values,domains,replicates,rng,studentized=False):
    """Paired domain resampling; t*=(mean*-mean)/SE*, SE²=sum_d w_d² var_d/n_d."""
    x=np.asarray(values,dtype=np.float64)
    if x.ndim==1: x=x[:,None]
    ensure(x.ndim==2 and len(x)>0 and np.isfinite(x).all(),'Invalid bootstrap matrix')
    labels=np.asarray(domains)
    ensure(len(labels)==len(x),'Domain alignment mismatch')
    groups=[x[labels==d] for d in sorted(set(labels))]
    observed=x.mean(axis=0)
    se2=sum(((len(g)/len(x))**2*g.var(axis=0,ddof=1)/len(g) for g in groups if len(g)>1),np.zeros(x.shape[1]))
    se=np.sqrt(se2)
    estimates=np.empty((replicates,x.shape[1]),dtype=np.float64)
    tails=np.zeros(x.shape[1],dtype=np.int64)
    zeros=np.zeros(x.shape[1],dtype=np.int64)
    obs_t=np.divide(np.abs(observed),se,out=np.full_like(observed,np.inf),where=se>0)
    obs_t[(observed==0)&(se==0)]=0
    for start in range(0,replicates,128):
        size=min(128,replicates-start)
        means,s2=np.zeros((size,x.shape[1])),np.zeros((size,x.shape[1]))
        for g in groups:
            draws=g[rng.integers(0,len(g),size=(size,len(g)))]
            weight=len(g)/len(x)
            means+=weight*draws.mean(axis=1)
            if studentized and len(g)>1: s2+=weight**2*draws.var(axis=1,ddof=1)/len(g)
        estimates[start:start+size]=means
        if studentized:
            sd=np.sqrt(s2)
            num=np.abs(means-observed)
            num[:,se==0]=0
            ts=np.divide(num,sd,out=np.full_like(num,np.inf),where=sd>0)
            ts[(num==0)&(sd==0)]=0
            tails+=(ts>=obs_t).sum(axis=0)
            zeros+=(sd==0).sum(axis=0)
    result={'mean':observed,'se':se,'ci':np.quantile(estimates,[.025,.975],axis=0).T}
    if studentized:
        ensure(all(len(g)>=2 for g in groups),'Studentized test needs at least two users per domain')
        p=(tails+1)/(replicates+1)
        # A constant empirical contrast has no estimable sampling variance. Do
        # not turn that numerical degeneracy into an automatic tiny p-value.
        p[se==0]=1.0
        result.update(p=p,zero_bootstrap_se_count=zeros,observed_zero_se=se==0)
    return result


def holm(pvalues):
    order=sorted(range(len(pvalues)),key=lambda j:(pvalues[j],j))
    adjusted,previous=[None]*len(order),0.0
    for rank,j in enumerate(order):
        previous=max(previous,min(1.0,(len(order)-rank)*pvalues[j]))
        adjusted[j]=previous
    return adjusted


def valid_pipeline(row,method):
    if method in DIRECT: return True
    return row['valid'] and (row.get('writer_valid') is True if method.endswith('_summary') else True)


def contribution(values,valid):
    x,mask=np.asarray(values),np.asarray(valid,dtype=bool)
    ensure(len(x)==len(mask) and len(x)>0,'Contribution denominator mismatch')
    pos,neg=x[x>0],x[x<0]
    result={'users':len(x),'positive_users':len(pos),'negative_users':len(neg),
      'zero_users':int((x==0).sum()),'mean_delta':float(x.mean()),
      'positive_contribution_full_denominator':float(pos.sum()/len(x)),
      'negative_contribution_full_denominator':float(neg.sum()/len(x))}
    for name,subset in (('common_valid',mask),('failure_or_fallback',~mask)):
        result[name]={'users':int(subset.sum()),
          'mean_delta_within_subset':float(x[subset].mean()) if subset.any() else None,
          'contribution_full_denominator':float(x[subset].sum()/len(x))}
    ensure(abs(result['positive_contribution_full_denominator']+result['negative_contribution_full_denominator']-result['mean_delta'])<1e-12,'Signed accounting failed')
    ensure(abs(result['common_valid']['contribution_full_denominator']+result['failure_or_fallback']['contribution_full_denominator']-result['mean_delta'])<1e-12,'Failure accounting failed')
    return result


def add_direct(requests,index,scores):
    for q in requests:
        rid=req_id(q)
        for state in ('full','masked'):
            data=scores[rid][state]
            rank=data['ranking']
            ensure(len(rank)==50 and set(rank)==set(candidates(q)),'Direct candidate mismatch')
            ensure(rank==sorted(rank,key=lambda item:(-data['raw_scores'][item],item)),'Direct raw-score order mismatch')
            ndcg,recall=ranking_metrics(rank,target(q))
            index[rid,'direct_'+state]={'ranking':rank[:10],'valid':True,'ndcg_at_10':ndcg,'recall_at_10':recall,
              'input_tokens':0,'output_tokens':0,'writer_input_tokens':0,'writer_output_tokens':0}
        for method in METHODS:
            row=index[rid,method]
            if method.endswith('_summary'):
                ensure(isinstance(row.get('writer_valid'),bool),'Missing summary writer validity')
            if method.endswith('_summary') and not row['writer_valid']:
                ensure(row['ranking']==index[rid,method.replace('_summary','_none')]['ranking'],'Wrong writer-failure fallback')
            elif not row['valid']:
                ensure(row['ranking']==index[rid,'direct_'+method.split('_')[0]]['ranking'],'Wrong reader-failure fallback')


def analyze_contrast(name,coefficients,requests,index,metric='ndcg_at_10',primary=False):
    values=contrast_values(requests,index,coefficients,metric)
    domains=[domain(q) for q in requests]
    valid=np.asarray([all(valid_pipeline(index[req_id(q),m],m) for m in coefficients) for q in requests])
    ci=bootstrap(values,domains,CI_REPLICATES,rng_for(name+'|'+metric+'|ci'))
    result={'id':name,'metric':metric,'coefficients':coefficients,'estimate':float(values.mean()),
      'ci95_marginal':ci['ci'][0].tolist(),'users':len(values),'confirmatory':primary,
      'decomposition':contribution(values,valid)}
    if valid.any():
        sensitivity=bootstrap(values[valid],np.asarray(domains)[valid],CI_REPLICATES,rng_for(name+'|'+metric+'|valid'))
        result['common_valid_sensitivity']={'users':int(valid.sum()),'estimate':float(values[valid].mean()),
          'ci95_marginal':sensitivity['ci'][0].tolist(),'selected_subset_not_replacement':True}
    else: result['common_valid_sensitivity']={'users':0,'estimate':None,'ci95_marginal':None}
    if primary:
        p=bootstrap(values,domains,P_REPLICATES,rng_for(name+'|p'),studentized=True)
        result.update(p_two_sided=float(p['p'][0]),p_replicates=P_REPLICATES,
          standard_error=float(p['se'][0]),observed_zero_se=bool(p['observed_zero_se'][0]),
          zero_bootstrap_se_count=int(p['zero_bootstrap_se_count'][0]))
    return result


def transition(name,treatment,baseline,requests,index):
    ndcg=contrast_values(requests,index,{treatment:1,baseline:-1})
    valid=[valid_pipeline(index[req_id(q),treatment],treatment) and valid_pipeline(index[req_id(q),baseline],baseline) for q in requests]
    cells=Counter()
    identical_rank=identical_set=0
    for q in requests:
        t,b=index[req_id(q),treatment],index[req_id(q),baseline]
        hit_t,hit_b=t['recall_at_10']>0,b['recall_at_10']>0
        cells['joint_hit' if hit_t and hit_b else 'rescue' if hit_t else 'harm' if hit_b else 'joint_miss']+=1
        identical_rank+=t['ranking']==b['ranking']
        identical_set+=set(t['ranking'])==set(b['ranking'])
    dr=float(contrast_values(requests,index,{treatment:1,baseline:-1},'recall_at_10').mean())
    ensure(abs(dr-(cells['rescue']-cells['harm'])/len(requests))<1e-12,'Recall accounting failed')
    return {'id':name,'treatment':treatment,'baseline':baseline,
      **{k:cells[k] for k in ('joint_hit','rescue','harm','joint_miss')},
      'recall_delta':dr,'identical_ordered_top10':identical_rank,'identical_top10_set':identical_set,
      **contribution(ndcg,valid)}


def token_fields(rows,keys):
    result={}
    for key in keys:
        known=[float(r[key]) for r in rows if isinstance(r.get(key),(int,float)) and r[key]>=0]
        result[key+'_known_total']=math.fsum(known)
        result[key+'_unknown_rows']=len(rows)-len(known)
        result[key+'_mean_when_known']=math.fsum(known)/len(known) if known else None
        result[key+'_mean_all_requests']=math.fsum(known)/len(rows) if rows and len(known)==len(rows) else None
    return result


def method_summary(requests,index,method):
    rows=[index[req_id(q),method] for q in requests]
    costs=token_fields(rows,('input_tokens','output_tokens'))
    if method.endswith('_summary'):
        costs.update(token_fields(rows,('writer_input_tokens','writer_output_tokens')))
    else:
        costs.update(token_fields([{'writer_input_tokens':0,'writer_output_tokens':0} for _ in rows],('writer_input_tokens','writer_output_tokens')))
    keys=('input_tokens','output_tokens','writer_input_tokens','writer_output_tokens')
    first=[costs[k+'_mean_all_requests'] for k in keys]
    result={'method':method,'users':len(rows),'ndcg_at_10':math.fsum(r['ndcg_at_10'] for r in rows)/len(rows),
      'recall_at_10':math.fsum(r['recall_at_10'] for r in rows)/len(rows),
      'invalid_reader_outputs':sum(not r['valid'] for r in rows),
      'unavailable_writers':sum(r.get('writer_valid') is False for r in rows) if method.endswith('_summary') else 0,
      'first_use_build_plus_query_tokens':math.fsum(first) if all(v is not None for v in first) else None,**costs}
    result['cost_scope']='Adopted-response query usage plus once-per-request writer usage; physical retry ledger separate. Tool return is inside reader input.'
    return result


def physical_cost(path,terminals=None):
    if path is None: return {'available':False,'complete_invoice_claim':False}
    rows=[r for r in load_rows(path) if r.get('phase')=='confirmation']
    keys=[(r.get('call_id'),r.get('attempt')) for r in rows]
    ensure(len(keys)==len(set(keys)),'Duplicate physical attempt identity')
    ensure(all(r.get('reasoning_tokens') in (None,0) for r in rows),'Nonzero physical reasoning; quarantine required')
    if terminals is not None:
        adopted={k:r for k,r in terminals.items() if r.get('phase')=='confirmation'}
        ensure({r['call_id'] for r in rows}==set(adopted),'Physical/terminal call cohort mismatch')
        for call_id,call in adopted.items():
            attempts=[r for r in rows if r['call_id']==call_id]
            ensure(sorted(r['attempt'] for r in attempts)==list(range(1,call['attempts']+1)),
                   'Physical attempts missing or duplicate')
            for attempt in attempts:
                for key in ('phase','request_id','user_id','domain','stage','method','replicate_id','payload_sha256','wire_payload_sha256'):
                    ensure(attempt.get(key)==call.get(key),'Physical/terminal identity drift: '+key)
            if call['response_path'] is not None:
                last=max(attempts,key=lambda r:r['attempt'])
                for key in ('input_tokens','output_tokens','reasoning_tokens'):
                    ensure(last.get(key)==call.get(key),'Physical/adopted usage mismatch: '+key)
    output={'available':True,'physical_attempts':len(rows),'complete_invoice_claim':False,
      'unknown_usage_attempts':sum(not r.get('usage_known',False) for r in rows),
      **token_fields(rows,('input_tokens','output_tokens','reasoning_tokens'))}
    output['by_stage']={stage:{'attempts':len(sub),**token_fields(sub,('input_tokens','output_tokens','reasoning_tokens'))}
      for stage in sorted(set(str(r.get('stage','unknown')) for r in rows))
      for sub in [[r for r in rows if str(r.get('stage','unknown'))==stage]]}
    auxiliary_methods={'full_donor','masked_donor','noisy_full_none','noisy_full_facts'}
    output['by_experiment']={name:{'attempts':len(sub),**token_fields(sub,('input_tokens','output_tokens','reasoning_tokens'))}
      for name in ('six_cell_core','auxiliary')
      for sub in [[r for r in rows if (r.get('method') in auxiliary_methods)==(name=='auxiliary')]]}
    output['note']='Writer charged once physically; shared/cached logical deployment results must not be summed as experimental spending.'
    return output


def auxiliary_report(path,rows,requests,index,checkpoint_hash,terminals=None):
    if path is None: return {'status':'not_supplied','confirmatory':False}
    provenance=load_rows(path)
    pindex={r['request_id']:r for r in provenance}
    ensure(len(pindex)==len(provenance),'Duplicate auxiliary provenance')
    qindex={req_id(q):q for q in requests}
    ensure(set(pindex)<=set(qindex),'Auxiliary users outside frozen confirmation')
    methods=('full_donor','masked_donor','noisy_full_none','noisy_full_facts')
    selected=[qindex[rid] for rid in sorted(pindex)]
    ensure(selected,'Empty auxiliary provenance')
    for rid,p in pindex.items():
        ensure(p.get('user_id')==qindex[rid]['user_id'] and p.get('domain')==domain(qindex[rid]),
               'Auxiliary provenance identity mismatch')
        ensure(isinstance(p.get('donor',{}).get('available'),bool),'Missing donor availability flag')
    donor_selected=[q for q in selected if pindex[req_id(q)]['donor']['available']]
    expected={(req_id(q),m) for q in selected for m in methods
              if not m.endswith('_donor') or pindex[req_id(q)]['donor']['available']}
    ai=dict(index)
    found=set()
    for row in rows:
        if row.get('method') not in methods: continue
        key=(row['request_id'],row['method'])
        ensure(key not in found and key in expected,'Duplicate/unplanned auxiliary row')
        ensure(row.get('phase')=='confirmation' and row.get('replicate_id')==0,'Auxiliary phase/replicate mismatch')
        ensure(row.get('checkpoint_sha256')==checkpoint_hash,'Auxiliary checkpoint mismatch')
        ensure(not row.get('quarantined') and not row.get('configuration_deviation'),'Auxiliary protocol deviation')
        q=qindex[key[0]]
        ensure(row.get('user_id')==q['user_id'] and domain(row)==domain(q) and target(row)==target(q),'Auxiliary identity mismatch')
        ranking=row['ranking']
        ensure(len(ranking)==10 and len(set(ranking))==10 and set(ranking)<=set(candidates(q)),'Invalid auxiliary ranking')
        ensure(isinstance(row.get('valid'),bool),'Missing auxiliary validity')
        validate_call_link(row,terminals,checkpoint_hash)
        n,r=ranking_metrics(ranking,target(q))
        for metric,value in (('ndcg_at_10',n),('recall_at_10',r)):
            if row.get(metric) is not None:ensure(abs(row[metric]-value)<1e-12,'Auxiliary cached metric mismatch')
        if not row['valid']:
            if row['method'].endswith('_donor'):
                fallback=index[key[0],'direct_'+row['method'].split('_')[0]]['ranking']
            else:
                raw=pindex[key[0]]['noise_raw_scores']
                ensure(set(raw)==set(candidates(q)) and all(math.isfinite(v) for v in raw.values()),
                       'Invalid frozen noise scores')
                fallback=sorted(raw,key=lambda item:(-raw[item],item))[:10]
            ensure(ranking==fallback,'Wrong auxiliary reader-failure fallback')
        ai[key]=dict(row,ndcg_at_10=n,recall_at_10=r)
        found.add(key)
    if not found: return {'status':'prepared_not_executed','users':len(selected),'confirmatory':False}
    ensure(found==expected,'Incomplete planned auxiliary cells; do not silently drop requests')
    contrasts={
      'full_donor_increment':{'full_donor':1,'full_none':-1},
      'masked_donor_increment':{'masked_donor':1,'masked_none':-1},
      'noisy_facts_increment':{'noisy_full_facts':1,'noisy_full_none':-1},
      'masked_facts_minus_donor':{'masked_facts':1,'masked_donor':-1},
      'masked_minus_noisy_facts_increment':{'masked_facts':1,'masked_none':-1,'noisy_full_facts':-1,'noisy_full_none':1}}
    results=[]
    for name,co in contrasts.items():
        group=donor_selected if any(m.endswith('_donor') for m in co) else selected
        if group:
            result=analyze_contrast(name,co,group,ai)
            result['cohort']='donor_available_subset' if group is donor_selected else 'all_auxiliary_users'
            results.append(result)
        else:
            results.append(dict(id=name,status='no_eligible_donors',users=0,confirmatory=False))
    return {'status':'executed_exploratory','confirmatory':False,'users':len(selected),
      'donor_available':sum(bool(p['donor']['available']) for p in provenance),
      'donor_unavailable':len(selected)-len(donor_selected),'expected_reader_cells':len(expected),
      'donor_missingness_does_not_remove_primary_or_noise_cases':True,
      'full_direct_ndcg':math.fsum(p['full_direct_ndcg'] for p in provenance)/len(provenance),
      'masked_direct_ndcg':math.fsum(p['masked_direct_ndcg'] for p in provenance)/len(provenance),
      'noisy_direct_ndcg':math.fsum(p['noisy_direct_ndcg'] for p in provenance)/len(provenance),
      'contrasts':results,'source':file_record(path),
      'limitation':'Matched average direct-tool quality does not remove all strength/confidence confounds; nonsignificance is not equivalence.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('requests','predictions','scores','plan','checkpoint'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--protocol',type=Path,default=ROOT/'configs/evidence_coverage_v7_protocol.json')
    parser.add_argument('--calls',type=Path)
    parser.add_argument('--call-results',type=Path,required=True,help='Adopted terminal call ledger, including transport failures')
    parser.add_argument('--auxiliary-provenance',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/evidence_coverage_v7/confirmation')
    args=parser.parse_args()
    plan=json.loads(args.plan.read_text())
    ensure(plan['status']=='confirmation_size_and_users_frozen_from_variance_only','Missing frozen sample-size decision')
    ensure(sha256(args.requests)==plan['confirmation_requests']['sha256'],'Confirmation request selection changed')
    ensure(sha256(args.protocol)==plan['sources']['protocol']['sha256'],'Protocol changed after confirmation freeze')
    checkpoint_hash=sha256(args.checkpoint)
    ensure(checkpoint_hash==plan['checkpoint_sha256'],'Final checkpoint changed')
    for name,record in plan['analysis_code_frozen_before_confirmation'].items():
        ensure(sha256(ROOT/'scripts'/name)==record['sha256'],'Analysis code changed after selection: '+name)
    requests=load_rows(args.requests)
    validate_requests(requests)
    ensure(len(requests)==plan['selected_n'],'Final user count mismatch')
    ensure(dict(Counter(domain(q) for q in requests))==plan['domain_allocation'],'Domain allocation mismatch')
    ensure(all(q.get('phase')=='confirmation' and q.get('cohort_split')=='v7_confirmation' for q in requests),'Development/confirmation contamination')
    rows=load_rows(args.predictions)
    terminals=load_terminal_ledger(args.call_results)
    index,_=validate_predictions(requests,rows,'confirmation',checkpoint_hash,terminals,sha256(args.protocol))
    scores=json.loads(args.scores.read_text())
    add_direct(requests,index,scores)
    primary=[analyze_contrast(name,co,requests,index,primary=True) for name,co in PRIMARY.items()]
    for row,adjusted in zip(primary,holm([r['p_two_sided'] for r in primary])):
        row['p_holm']=adjusted
        row['positive_and_holm_significant']=row['estimate']>0 and adjusted<.05
    print(json.dumps({'stage':'primary_bootstrap_complete','users':len(requests)}),flush=True)
    pairs=[('full_facts','full_none'),('masked_facts','masked_none'),
      ('full_facts','full_summary'),('masked_facts','masked_summary'),
      *((m,'direct_'+m.split('_')[0]) for m in METHODS),('masked_facts','direct_full')]
    secondary={t+'_minus_'+b:{t:1,b:-1} for t,b in pairs}
    secondary['facts_minus_summary_interaction']={'masked_facts':1,'masked_summary':-1,'full_facts':-1,'full_summary':1}
    exploratory=[analyze_contrast(name,co,requests,index) for name,co in secondary.items()]
    exploratory.extend(analyze_contrast(name+'_Recall',co,requests,index,'recall_at_10') for name,co in PRIMARY.items())
    transitions=[transition(t+'_minus_'+b,t,b,requests,index) for t,b in pairs]
    summaries=[method_summary(requests,index,m) for m in ALL_METHODS]
    auxiliary=auxiliary_report(args.auxiliary_provenance,rows,requests,index,checkpoint_hash,terminals)
    result={'status':'complete_frozen_confirmation_analysis','created_utc':datetime.now(timezone.utc).isoformat(),
      'users':len(requests),'checkpoint_sha256':checkpoint_hash,'domain_counts':plan['domain_allocation'],
      'precision_limited_plan':plan['precision_limited'],'primary_tests':primary,'exploratory_contrasts':exploratory,
      'method_summary':summaries,'transitions':transitions,'auxiliary':auxiliary,
      'physical_confirmation_cost':physical_cost(args.calls,terminals),
      'bootstrap':{'p_replicates':P_REPLICATES,'ci_replicates':CI_REPLICATES,'seed':ANALYSIS_SEED,
        'unit':'native user','strata':'target domain','ci':'marginal percentile, not simultaneous',
        'p':'two-sided centered studentized paired bootstrap with plus-one correction; observed zero-SE degeneracy conservatively assigned p=1',
        'primary_family':'P1 and P2 Holm'},
      'claim_gates':claim_gates(primary),
      'scope':'Conditional ranking of one observed positive in target-injected sampled50; not end-to-end retrieval or natural deployment.',
      'cost_note':'Reference text budgets are not provider tokens. No exact equal-token claim; no measured update cost in v7.',
      'sources':{name:file_record(getattr(args,name)) for name in ('requests','predictions','scores','plan','checkpoint','protocol')}}
    for name in ('calls','call_results'):
        if getattr(args,name) is not None:result['sources'][name]=file_record(getattr(args,name))
    result['slices']=slice_report(requests,index)
    save_report(args,result,requests,index)


def claim_gates(primary):
    supported=all(r['positive_and_holm_significant'] for r in primary)
    common=all(r['common_valid_sensitivity']['estimate'] is not None and r['common_valid_sensitivity']['estimate']>0 for r in primary)
    return {'both_primary_positive_and_holm_significant':supported,'both_common_valid_directions_positive':common,
      'failure_contributions_require_inspection':True,'mechanism_automatically_established':False,
      'interpretation':('Two operational hypotheses supported; inspect failure contributions and auxiliary specificity before a coverage-mechanism claim.'
          if supported else 'Prespecified beneficial coverage-dependent text-increment claim is not established; nonsignificance is not equivalence.'),
      'deployment_superiority_established_by_primary_tests':False}


def csv_write(path,rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k,v in r.items() if not isinstance(v,(dict,list))))
    with path.open('w',newline='',encoding='utf-8') as handle:
        writer=csv.DictWriter(handle,fieldnames=keys,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def slice_report(requests,index):
    groups={d:[q for q in requests if domain(q)==d] for d in sorted({domain(q) for q in requests})}
    for label,low,high in (('history_events_2_to_4',2,4),('history_events_5_to_9',5,9),
                           ('history_events_10_to_19',10,19),('history_events_20_plus',20,10**12)):
        groups[label]=[q for q in requests if low<=len(q['history'])<=high]
    return [{'slice':name,'users':len(qs),'exploratory':True,
      'methods':[{k:v for k,v in method_summary(qs,index,m).items() if k in ('method','users','ndcg_at_10','recall_at_10')} for m in ALL_METHODS],
      'contrasts':{p:float(contrast_values(qs,index,c).mean()) for p,c in PRIMARY.items()}}
      for name,qs in groups.items() if qs]


def table(rows,columns):
    def cell(value):
        if isinstance(value,float): return f'{value:.6f}'
        if value is None: return 'unknown'
        return html.escape(str(value))
    return '<table><tr>'+''.join('<th>'+html.escape(c)+'</th>' for c in columns)+'</tr>'+''.join(
      '<tr>'+''.join('<td>'+cell(r.get(c))+'</td>' for c in columns)+'</tr>' for r in rows)+'</table>'


def save_report(args,result,requests,index):
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/'results.json',result)
    csv_write(args.output/'summary.csv',result['method_summary'])
    csv_write(args.output/'primary_tests.csv',[dict(r,ci_low=r['ci95_marginal'][0],ci_high=r['ci95_marginal'][1]) for r in result['primary_tests']])
    csv_write(args.output/'transitions.csv',result['transitions'])
    csv_write(args.output/'per_user_metrics.csv',[{'request_id':req_id(q),'user_id':q['user_id'],
      'domain':domain(q),'method':m,'ndcg_at_10':index[req_id(q),m]['ndcg_at_10'],
      'recall_at_10':index[req_id(q),m]['recall_at_10'],'valid_pipeline':valid_pipeline(index[req_id(q),m],m)} for q in requests for m in ALL_METHODS])
    (args.output/'index.html').write_text(html_report(result),encoding='utf-8')
    names=('results.json','summary.csv','primary_tests.csv','transitions.csv','per_user_metrics.csv','index.html')
    outputs={name:file_record(args.output/name) for name in names}
    write_json(args.output/'manifest.json',{'status':result['status'],'sources':result['sources'],'outputs':outputs,
      'code':file_record(__file__),'calls':file_record(args.calls) if args.calls else None,
      'call_results':file_record(args.call_results) if args.call_results else None})
    print(json.dumps({'status':result['status'],'users':result['users'],'output':str(args.output.resolve())}))


def html_report(result):
    columns=('method','users','ndcg_at_10','recall_at_10','input_tokens_mean_all_requests',
      'output_tokens_mean_all_requests','first_use_build_plus_query_tokens','invalid_reader_outputs','unavailable_writers')
    tests=[dict(r,ci95=str(r['ci95_marginal'])) for r in result['primary_tests']]
    doc='''<!doctype html><meta charset="utf-8"><title>V7 confirmation results</title>
    <style>body{font:16px system-ui;max-width:1400px;margin:3em auto;padding:1em}table{border-collapse:collapse;font-size:14px}td,th{border:1px solid #ccc;padding:.5em}h1{font-size:26px}</style>
    <h1>V7 正式确认实验</h1>'''
    doc+=f"<p>独立用户 {result['users']}；每用户固定 50 候选。包含全部用户和失败回退。CF 直接排序消耗 0 个 LLM token；后端计算成本不为零。</p>"
    doc+=table(result['method_summary'],columns)
    doc+='<h2>两项预先指定的主要检验</h2>'+table(tests,('id','estimate','ci95','p_two_sided','p_holm','positive_and_holm_significant'))
    doc+='<p>'+html.escape(result['claim_gates']['interpretation'])+'</p>'
    doc+='<p>区间为边际 95% 区间。P1 检验文字增量是否随行为覆盖变化；P2 检验缺失状态中文字是否真的改善排序。仅 P1 阳性可能代表伤害程度不同。</p>'
    doc+='<h2>改善与损害</h2>'+table(result['transitions'],('id','rescue','harm','recall_delta','positive_users','negative_users','mean_delta'))
    doc+='<p>首次使用含摘要构建与查询；工具返回计入 reader input。未知 usage 保留 unknown。物理重试和共享摘要支出单列，未将实验共享解释为生产摊销。</p>'
    doc+='<p>共同有效样本、失败贡献、探索性对照、分层统计和物理成本见 <a href="results.json">完整 JSON</a>；<a href="summary.csv">结果表</a>；<a href="primary_tests.csv">主检验</a>；<a href="per_user_metrics.csv">逐用户指标</a>。</p>'
    return doc


if __name__=='__main__':
    main()
