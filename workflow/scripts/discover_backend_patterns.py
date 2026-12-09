#!/usr/bin/env python3
"""Finite, registered-before-scan development diagnostics of personal state.

No training or parameter selection. All 782 targets were previously inspected.
Run --phase register before --phase run. Outputs include every grid cell.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse
from collections import defaultdict
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
from scipy.stats import norm,spearmanr
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.cf import RankingTool


def dump(path,obj):path.write_text(json.dumps(obj,indent=2)+'\n')
def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grid():
    cells=[]
    for window in ['1','3','5','all']:
        for feedback in ['rating','ignore','positive_only','signed']:
            cells.append(dict(name=f'cf_recent{window}_{feedback}',backend='cf',module='state',
                window=window,feedback=feedback,source_alpha=0,source_balance='sum',stale_groups=0))
    for backend in ['cf','content']:
        for alpha in [0,.25,.5,1,2]:
            if backend=='cf' and alpha==0:continue
            cells.append(dict(name=f'{backend}_source_a{alpha:g}',backend=backend,module='source',
                window='all',feedback='rating',source_alpha=alpha,source_balance='sum',stale_groups=0))
        cells.append(dict(name=f'{backend}_source_mean_a1',backend=backend,module='source_balance',
            window='all',feedback='rating',source_alpha=1,source_balance='mean',stale_groups=0))
    for setting in ['target_only','cross_domain']:
        for window in ['1','3','5','all']:
            cells.append(dict(name=f'sasrec_{setting}_recent{window}',backend='sasrec',module='sequence',
                setting=setting,window=window,stale_groups=0))
    for backend in ['cf','sasrec']:
        for stale in [1,3]:
            cells.append(dict(name=f'{backend}_stale{stale}_timestamp_groups',backend=backend,module='stale',
                setting='target_only',window='all',feedback='rating',source_alpha=0,
                source_balance='sum',stale_groups=stale))
    for parts in [('cf','sasrec'),('cf','content'),('sasrec','content'),('cf','sasrec','content')]:
        cells.append(dict(name='rrf60_'+'_'.join(parts),backend='fusion',module='fusion',parts=parts))
    return cells


BASE={'cf':'cf_recentall_rating','content':'content_source_a0','sasrec':'sasrec_target_only_recentall'}


def contrasts(cells):
    pairs=[]
    for c in cells:
        if c['backend']=='fusion':
            pairs.extend((c['name'],BASE[b],'fusion_vs_component') for b in c['parts'])
        elif c['name']!=BASE[c['backend']]:
            baseline=BASE[c['backend']]
            if c['module']=='source_balance':baseline=c['backend']+'_source_a1'
            if c['backend']=='sasrec' and c.get('setting')=='cross_domain':
                baseline='sasrec_target_only_recent'+c['window']
            pairs.append((c['name'],baseline,c['module']))
    return pairs


def register(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'registered_grid.json').exists():raise FileExistsError('Grid already registered; use run or a fresh output.')
    cells=grid();protocol=dict(status='registered_before_this_scan_not_formal_preregistration',
        registered_utc=datetime.now(timezone.utc).isoformat(),cells=cells,
        comparisons=[dict(left=l,right=r,module=m) for l,r,m in contrasts(cells)],
        seed=20261106,bootstrap_draws=2000,all_782_are_old_development=True,
        window_rule='Last nominal1/3/5 events retaining every event tied at boundary timestamp; all retains all. SASRec then applies frozen max_len50.',
        stale_rule='Drop newest1 or3 distinct timestamp groups from state; candidate exclusions still use full original history.',
        feedback={'rating':'rating/5, exactly original pooled state','ignore':'all events weight1',
                  'positive_only':'weight1 for rating>=4, else0','signed':'(rating-3)/2;3neutral'},
        source_rule='Default state uses sum(target weighted vectors)+alpha*sum(source weighted vectors). Mean variant independently divides target and source by original event counts.',
        cohort_groups=['all782','old_validation169','old_test613'],
        strata=['all','natural_target_history1-4/5+','target_domain','has_rating<=2',
            'source/target_history_ratio>=2','median_full_catalog_top_gap_z',
            'SVD/SASRec sampled50_rank_correlation<0','median_target_source_content_cosine'],
        strata_thresholds='All fixed rules or medians of pre-query features, frozen before scoring outcomes in this scan.',
        statistical_protocol='2000 whole-user bootstrap draws; target-weighted means. All782 paired cluster robust normal p-values receive Holm across all primary comparisons x2pools x2metrics. Subgroups are unadjusted exploratory.',
        ranking_protocol='Shared original sampled50 and warm target-domain full catalog minus all pre-query seen items; lexicographic tie-breaking; no positive repair.',
        constraints=['No model retraining; existing frozen SVD/content/SASRec.',
            'All conditions reported; no best alpha/window/feedback selected from targets.',
            'SASRec ignores ratings and uses deterministic(item_id) within timestamp order.',
            'Next review target may have low rating; satisfaction/dislike interpretation is limited.',
            'Item metadata has no observation timestamps; inherited full-period5-core selection remains.',
            'Rank-correlation features within sampled50 inherit injected-target candidate construction; full-catalog scoregap is separately reported.',
            'Illustrative help/hurt examples may use outcomes and are never proposed as independent test selections.'],
        adapter_sha256=sha(__file__),source_prepared=a.prepared,source_backend=a.backend,
        source_sha256={name:sha(Path(a.prepared)/name) for name in ['requests_all.json','cf.npz','content.npz','items.json','train_events.json']},
        checkpoint_sha256=sha(Path(a.backend)/'checkpoint.pt'))
    dump(out/'registered_grid.json',protocol)
    print(json.dumps({'registered_cells':len(cells),'comparisons':len(protocol['comparisons']),'path':str(out/'registered_grid.json')},indent=2))


def history_window(events,window='all',stale=0):
    events=sorted(events,key=lambda e:(e['timestamp'],e['item_id']))
    if stale:
        remove=set(sorted({e['timestamp'] for e in events})[-stale:])
        events=[e for e in events if e['timestamp'] not in remove]
    if window!='all' and len(events)>int(window):
        boundary=events[-int(window)]['timestamp'];events=[e for e in events if e['timestamp']>=boundary]
    return events


def state(tool,events,feedback):
    if feedback=='rating':return tool.user_state(events)*len(events)
    result=np.zeros(tool.embeddings.shape[1],dtype=np.float32)
    for e in events:
        if e['item_id'] not in tool.index:continue
        rating=float(e['rating'])
        weight=1. if feedback=='ignore' else float(rating>=4) if feedback=='positive_only' else (rating-3.)/2.
        result+=tool.embeddings[tool.index[e['item_id']]]*weight
    return result


def ranks(scores,pool):
    order=pool[np.lexsort((pool,-scores[pool]))]
    rank=np.empty(len(scores),dtype=np.int32);rank.fill(-1);rank[order]=np.arange(1,len(order)+1)
    return order,rank


def cosine(a,b):
    den=float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(a@b/den) if den else 0.


def metric(rank):
    return (float(1/np.log2(rank+1)) if rank<=10 else 0.,float(rank<=10),float(rank<=20),float(rank<=50))


def infer_sasrec(a,cells,qs,pairs,index,ids,out):
    import torch
    sys.path.insert(0,str(Path(a.sibling_src).resolve()))
    from llm4rec.cf.sasrec import SASRec,encode_sequences
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    saved=torch.load(Path(a.backend)/'checkpoint.pt',map_location='cpu',weights_only=True)
    assert saved['item_ids']==ids
    device=torch.device(a.device);model=SASRec(len(ids),**saved['config']).to(device)
    model.load_state_dict(saved['state_dict']);model.eval()
    result={};stats={}
    with torch.no_grad():
        for cell in [c for c in cells if c['backend']=='sasrec']:
            histories=[history_window(pairs[q['pair_id']][cell.get('setting','target_only')]['history'],cell['window'],cell.get('stale_groups',0)) for q in qs]
            values=[];empty=0;oov=0
            for start in range(0,len(qs),256):
                batch=histories[start:start+256]
                seq,length=encode_sequences([[e['item_id'] for e in h] for h in batch],index,max_len=50,device=device)
                scores=model.forward_eval(seq,length)[:,1:].cpu().numpy()
                zero=length.cpu().numpy()==0;scores[zero]=0.;empty+=int(zero.sum())
                oov+=sum(e['item_id'] not in index for h in batch for e in h)
                values.append(scores)
            result[cell['name']]=np.concatenate(values)
            stats[cell['name']]=dict(empty_state_requests=empty,oov_events_dropped=oov,
                mean_available_state_events=float(np.mean([len(h) for h in histories])))
            print('SASRec query states:',cell['name'],stats[cell['name']],flush=True)
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    dump(out/'sasrec_query_diagnostics.json',stats)
    return result


def summarize(data,queries,features,cells,protocol,out):
    # data[C,Q,P,4]; bootstrap multiplicity weights avoid large sample-index cubes.
    names=[c['name'] for c in cells];ci={v:i for i,v in enumerate(names)}
    qs=queries;groups=[]
    cohorts={'all782':np.ones(len(qs),dtype=bool),'old_validation169':np.array([q['cohort_split']=='validation' for q in qs]),
             'old_test613':np.array([q['cohort_split']=='test' for q in qs])}
    strata={'all':np.ones(len(qs),dtype=bool),
            'history1-4':np.array([q['target_history_length']<=4 for q in qs]),
            'history5+':np.array([q['target_history_length']>4 for q in qs])}
    for domain in sorted({q['target_domain'] for q in qs}):strata['domain:'+domain]=np.array([q['target_domain']==domain for q in qs])
    for key in ['has_low_rating','source_dominates_count','svd_gap_above_median','sasrec_gap_above_median','rankers_negative_correlation','source_content_cosine_above_median']:
        for flag in [False,True]:strata[key+':'+str(flag)]=np.array([f[key]==flag for f in features])
    summary=[];contrasts_out=[];rng=np.random.default_rng(protocol['seed'])
    for cohort,cmask in cohorts.items():
        # Old split summaries stay compact; detailed feature strata on all782 only.
        for stratum,smask in strata.items():
            if cohort!='all782' and stratum not in ['all','history1-4','history5+'] and not stratum.startswith('domain:'):continue
            use=np.flatnonzero(cmask&smask)
            if not len(use):continue
            users=sorted({qs[i]['user_id'] for i in use});ui={u:i for i,u in enumerate(users)}
            counts=np.zeros(len(users));sums=np.zeros((len(users),len(cells),2,4))
            for i in use:
                u=ui[qs[i]['user_id']];counts[u]+=1;sums[u]+=data[:,i,:,:]
            weights=rng.multinomial(len(users),np.full(len(users),1/len(users)),size=protocol['bootstrap_draws'])
            den=weights@counts;boot=(weights@sums.reshape(len(users),-1))/den[:,None]
            boot=boot.reshape(len(weights),len(cells),2,4)
            means=sums.sum(0)/counts.sum()
            for cidx,cell in enumerate(cells):
                for pool in range(2):
                    row=dict(cohort=cohort,stratum=stratum,condition=cell['name'],module=cell['module'],
                        pool=['sampled50','full_catalog'][pool],targets=len(use),users=len(users))
                    for m,key in enumerate(['ndcg_at_10','recall_at_10','coverage_at_20','coverage_at_50']):
                        row[key]=float(means[cidx,pool,m]);row[key+'_ci95']=np.quantile(boot[:,cidx,pool,m],[.025,.975]).tolist()
                    summary.append(row)
            for con in protocol['comparisons']:
                left,right=ci[con['left']],ci[con['right']]
                for pool in range(2):
                    row=dict(cohort=cohort,stratum=stratum,pool=['sampled50','full_catalog'][pool],
                        targets=len(use),users=len(users),**con)
                    for m,key in enumerate(['ndcg_at_10','recall_at_10']):
                        delta=float(means[left,pool,m]-means[right,pool,m])
                        db=boot[:,left,pool,m]-boot[:,right,pool,m]
                        residual=sums[:,left,pool,m]-sums[:,right,pool,m]-delta*counts
                        se=float(np.sqrt(len(users)/max(1,len(users)-1)*np.sum(residual**2))/counts.sum())
                        row[key+'_delta']=delta;row[key+'_ci95']=np.quantile(db,[.025,.975]).tolist()
                        row[key+'_cluster_se']=se
                        row[key+'_p_unadjusted']=float(2*norm.sf(abs(delta/se))) if se else float(delta==0)
                    contrasts_out.append(row)
    family=[]
    for r in contrasts_out:
        if r['cohort']=='all782' and r['stratum']=='all':
            for m in ['ndcg_at_10','recall_at_10']:family.append((r,m,r[m+'_p_unadjusted']))
    current=0.
    for rank,(r,m,p) in enumerate(sorted(family,key=lambda t:t[2])):
        current=max(current,min(1.,p*(len(family)-rank)));r[m+'_p_holm_all_primary']=current
    dump(out/'summary.json',summary);dump(out/'contrasts.json',contrasts_out)
    for filename,rows in [('summary.csv',summary),('contrasts.csv',contrasts_out)]:
        fields=sorted(set().union(*(set(r) for r in rows)))
        with (out/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    return summary,contrasts_out,len(family)


def run(a):
    start=time.perf_counter();src=Path(a.prepared);out=Path(a.output)
    protocol=read(out/'registered_grid.json')
    assert protocol['adapter_sha256']==sha(__file__),'Code changed after grid registration; use a fresh output.'
    if (out/'manifest.json').exists():raise FileExistsError('Completed run already exists.')
    for name,value in protocol['source_sha256'].items():assert sha(src/name)==value
    assert sha(Path(a.backend)/'checkpoint.pt')==protocol['checkpoint_sha256']
    requests=read(src/'requests_all.json');items=read(src/'items.json');events=read(src/'train_events.json')
    pairs=defaultdict(dict)
    for q in requests:pairs[q['pair_id']][q['setting']]=q
    qs=[pairs[p]['target_only'] for p in sorted(pairs)]
    assert len(qs)==782 and not {q['user_id'] for q in qs}&{e['user_id'] for e in events}
    assert all(e['timestamp']<1391212800 for e in events)
    assert all(e['timestamp']<q['target_timestamp'] for q in requests for e in q['history'])
    tools={name:RankingTool.load(src/(name+'.npz')) for name in ['cf','content']}
    ids=tools['cf'].item_ids;index=tools['cf'].index;assert ids==tools['content'].item_ids==sorted(ids)
    domains={d:np.array([i for i,item in enumerate(ids) if items[item]['domain']==d]) for d in {q['target_domain'] for q in qs}}
    cells=protocol['cells'];names=[c['name'] for c in cells];ci={name:i for i,name in enumerate(names)}
    sas=infer_sasrec(a,cells,qs,pairs,{item:i+1 for i,item in enumerate(ids)},ids,out)
    # Compute pre-query features and freeze thresholds before any target rank is inspected.
    features=[];base_scores=[];candidate_indices=[];full_indices=[]
    for qi,q in enumerate(qs):
        target=q['history'];source=[e for e in pairs[q['pair_id']]['cross_domain']['history'] if e['domain']!=q['target_domain']]
        seen={index[e['item_id']] for e in target if e['item_id'] in index}
        full=np.array([i for i in domains[q['target_domain']] if i not in seen]);candidate=np.array([index[i] for i in q['candidates']])
        full_indices.append(full);candidate_indices.append(candidate)
        base={name:tool.embeddings@state(tool,target,'rating') for name,tool in tools.items()}
        base['sasrec']=sas[BASE['sasrec']][qi];base_scores.append(base)
        orders={b:ranks(v,full)[0] for b,v in base.items()};sample_ranks={b:ranks(v,candidate)[1][candidate] for b,v in base.items()}
        gap={b:float((v[orders[b][0]]-v[orders[b][1]])/max(1e-12,np.std(v[full]))) for b,v in base.items()}
        feature=dict(pair_id=q['pair_id'],user_id=q['user_id'],target_domain=q['target_domain'],split=q['cohort_split'],
            target_history_length=len(target),source_history_length=len(source),has_low_rating=any(e['rating']<=2 for e in target),
            low_rating_fraction=sum(e['rating']<=2 for e in target)/max(1,len(target)),source_dominates_count=len(source)>=2*len(target),
            source_target_history_ratio=len(source)/max(1,len(target)),svd_full_top_gap_z=gap['cf'],sasrec_full_top_gap_z=gap['sasrec'],
            svd_sasrec_full_top10_overlap=len(set(orders['cf'][:10])&set(orders['sasrec'][:10]))/10.,
            svd_content_full_top10_overlap=len(set(orders['cf'][:10])&set(orders['content'][:10]))/10.,
            svd_sasrec_sampled_rank_correlation=float(spearmanr(sample_ranks['cf'],sample_ranks['sasrec']).statistic),
            source_target_content_cosine=cosine(state(tools['content'],target,'rating'),state(tools['content'],source,'rating')),
            source_target_cf_cosine=cosine(state(tools['cf'],target,'rating'),state(tools['cf'],source,'rating')),
            days_since_latest_target=(q['target_timestamp']-max(e['timestamp'] for e in target))/86400,
            days_since_latest_source=(q['target_timestamp']-max(e['timestamp'] for e in source))/86400 if source else None)
        features.append(feature)
    thresholds={key:float(np.median([f[key] for f in features])) for key in
        ['svd_full_top_gap_z','sasrec_full_top_gap_z','source_target_content_cosine']}
    for f in features:
        f['svd_gap_above_median']=f['svd_full_top_gap_z']>=thresholds['svd_full_top_gap_z']
        f['sasrec_gap_above_median']=f['sasrec_full_top_gap_z']>=thresholds['sasrec_full_top_gap_z']
        f['source_content_cosine_above_median']=f['source_target_content_cosine']>=thresholds['source_target_content_cosine']
        f['rankers_negative_correlation']=f['svd_sasrec_sampled_rank_correlation']<0
    dump(out/'prequery_features.json',features);dump(out/'feature_thresholds_frozen_before_scoring.json',thresholds)
    data=np.zeros((len(cells),len(qs),2,4));sample_scores=np.zeros((len(cells),len(qs),50),dtype=np.float32)
    old={(r['pair_id'],r['method'],r['source_weight']):r for r in read(src/'offline_results.json')}
    checks=0;raw=[];base_top=[];state_counts=defaultdict(list)
    for qi,q in enumerate(qs):
        target=q['history'];source=[e for e in pairs[q['pair_id']]['cross_domain']['history'] if e['domain']!=q['target_domain']]
        values={};extra={name:tool.embeddings@state(tool,source,'rating') for name,tool in tools.items()}
        for cell in cells:
            name=cell['name'];backend=cell['backend']
            if backend=='fusion':continue
            if backend=='sasrec':scores=sas[name][qi];count=None
            else:
                tool=tools[backend];hist=history_window(target,cell['window'],cell['stale_groups']);count=len(hist)
                scores=tool.embeddings@state(tool,hist,cell['feedback'])
                if cell['source_alpha']:
                    if cell['source_balance']=='mean':scores=scores/max(1,len(hist))+extra[backend]/max(1,len(source))
                    else:scores=scores+cell['source_alpha']*extra[backend]
            assert np.all(np.isfinite(scores));values[name]=scores
            if count is not None:state_counts[name].append(count)
        for pool,pool_ids in enumerate([candidate_indices[qi],full_indices[qi]]):
            baseline_orders={b:ranks(base_scores[qi][b],pool_ids) for b in ['cf','content','sasrec']}
            for cell in cells:
                name=cell['name']
                if cell['backend']=='fusion':
                    scores=np.zeros(len(ids),dtype=np.float32)
                    for b in cell['parts']:scores[pool_ids]+=1./(60+baseline_orders[b][1][pool_ids])
                else:scores=values[name]
                order,rr=ranks(scores,pool_ids);rank=int(rr[index[q['target_id']]])
                assert rank>=1 and set(candidate_indices[qi]).issubset(set(full_indices[qi]))
                data[ci[name],qi,pool,:]=metric(rank)
                if pool==0:sample_scores[ci[name],qi,:]=scores[candidate_indices[qi]]
                raw.append(dict(condition=name,module=cell['module'],pair_id=q['pair_id'],user_id=q['user_id'],
                    split=q['cohort_split'],target_domain=q['target_domain'],target_history_length=len(target),
                    source_history_length=len(source),pool=['sampled50','full_catalog'][pool],target_rank=rank,
                    ndcg_at_10=data[ci[name],qi,pool,0],recall_at_10=data[ci[name],qi,pool,1],
                    coverage_at_20=data[ci[name],qi,pool,2],coverage_at_50=data[ci[name],qi,pool,3]))
                if name in [BASE['cf'],BASE['content'],'cf_source_a1','content_source_a1']:
                    backend=cell['backend'];alpha=cell['source_alpha']
                    expected=old[(q['pair_id'],backend,alpha)]['sampled_rank' if pool==0 else 'full_rank']
                    assert rank==expected,(name,q['pair_id'],pool,rank,expected);checks+=1
                if name in [BASE['cf'],BASE['content'],BASE['sasrec'],'rrf60_cf_sasrec']:
                    base_top.append(dict(pair_id=q['pair_id'],condition=name,pool=['sampled50','full_catalog'][pool],top20=[ids[i] for i in order[:20]]))
        if (qi+1)%100==0:print('Evaluated',qi+1,'/',len(qs),'targets',flush=True)
    np.savez_compressed(out/'sampled_candidate_scores.npz',conditions=np.array(names),pair_ids=np.array([q['pair_id'] for q in qs]),
        candidate_ids=np.array([q['candidates'] for q in qs]),scores=sample_scores)
    np.savez_compressed(out/'metric_tensor.npz',conditions=np.array(names),pair_ids=np.array([q['pair_id'] for q in qs]),metrics=data)
    with (out/'per_request.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(raw[0]));writer.writeheader();writer.writerows(raw)
    dump(out/'baseline_top20.json',base_top)
    summary,paired,family=summarize(data,qs,features,cells,protocol,out)
    examples=[]
    for name,baseline in [('cf_source_a1',BASE['cf']),('content_source_a1',BASE['content']),
                          ('cf_recent3_rating',BASE['cf']),('cf_recentall_signed',BASE['cf']),
                          ('sasrec_stale1_timestamp_groups',BASE['sasrec'])]:
        diff=data[ci[name],:,0,0]-data[ci[baseline],:,0,0]
        for direction,order in [('help',np.argsort(-diff)),('hurt',np.argsort(diff))]:
            for i in order[:5]:
                examples.append(dict(condition=name,baseline=baseline,direction=direction,delta_ndcg=float(diff[i]),
                    pair_id=qs[i]['pair_id'],target_id=qs[i]['target_id'],features=features[i],
                    caution='Outcome-selected illustration; not independent validation or a query-selection rule.'))
    dump(out/'illustrative_counterexamples.json',examples)
    manifest=dict(status='completed_exploratory_development_scan',seconds=time.perf_counter()-start,
        conditions=len(cells),targets=len(qs),users=len({q['user_id'] for q in qs}),raw_rows=len(raw),
        old_svd_content_rank_checks=checks,primary_holm_family_size=family,
        source_protocol_sha256=sha(out/'registered_grid.json'),adapter_sha256=sha(__file__),
        actual_llm_calls=0,llm_input_tokens=0,llm_output_tokens=0,training_performed=False,
        state_event_counts={name:dict(mean=float(np.mean(v)),empty=sum(x==0 for x in v)) for name,v in state_counts.items()},
        limitations=protocol['constraints'])
    dump(out/'manifest.json',manifest);(out/'DONE').write_text('complete\n')
    print(json.dumps(manifest,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['register','run'],required=True)
    p.add_argument('--prepared',default='runs/study/prepared');p.add_argument('--backend',default='runs/mechanism_v2/backend')
    p.add_argument('--output',default='reports/discovery_v3/backend');p.add_argument('--device',default='cpu')
    p.add_argument('--sibling-src',default='../llm4rec-bias-Integrated/src')
    a=p.parse_args();register(a) if a.phase=='register' else run(a)


if __name__=='__main__':main()
