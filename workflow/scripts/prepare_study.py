#!/usr/bin/env python3
"""Frozen follow-up cohort, direct-ranker evidence, and label-independent LLM sample."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import random
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from personal_rec.cf import fit_cf,fit_content
from personal_rec.run import dump,digest
from personal_rec.metrics import ranking_metrics,history_bin,write_results_csv,aggregate_results


def metrics_from_rank(rank,prefix=''):
    return {prefix+'ndcg_at_10':float(1/np.log2(rank+1)) if rank<=10 else 0.,prefix+'recall_at_10':float(rank<=10)}


def rank_target(scores,indices,target,item_ids):
    value=scores[target]
    # item_ids are lexicographically sorted by fit_cf; ties match RankingTool.
    return 1+int(np.sum(scores[indices]>value))+int(np.sum((scores[indices]==value) & (indices<target)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--cohort',default='reports/cohort_patterns/frozen');p.add_argument('--output',default='runs/study/prepared');p.add_argument('--per-stratum',type=int,default=16);a=p.parse_args()
    source=Path(a.cohort);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():raise FileExistsError('Use a new output directory')
    requests=json.loads((source/'requests.json').read_text());events=json.loads((source/'train_events.json').read_text());items=json.loads((source/'items.json').read_text());base_manifest=json.loads((source/'manifest.json').read_text())
    pairs=defaultdict(dict)
    for q in requests:pairs[q['pair_id']][q['setting']]=q
    # Sampling depends only on split/domain/history length/user identity, never target labels.
    pools=defaultdict(list)
    for pair in pairs.values():
        q=pair['target_only']
        if q['cohort_split']=='test':pools[(q['target_domain'],'short' if q['target_history_length']<=4 else 'long')].append(q)
    rng=random.Random(1105);chosen=[];used=set();selection={}
    for key,pool in sorted(pools.items(),key=lambda kv:(len(kv[1]),kv[0])):
        pool=sorted(pool,key=lambda q:q['user_id']);rng.shuffle(pool)
        selected=[]
        for q in pool:
            if q['user_id'] not in used:
                selected.append(q);used.add(q['user_id'])
            if len(selected)==a.per_stratum:break
        if len(selected)!=a.per_stratum:raise ValueError(('Insufficient user-disjoint stratum',key,len(selected)))
        chosen+=selected;selection['|'.join(key)]=len(selected)
    chosen.sort(key=lambda q:q['pair_id']);llm_requests=[pairs[q['pair_id']][setting] for q in chosen for setting in ('target_only','cross_domain')]
    started=time.perf_counter();cf=fit_cf(events,32,2026);cf.save(out/'cf.npz');content=fit_content(cf.item_ids,items,64,2026);content.save(out/'content.npz')
    dump(out/'requests_all.json',requests);dump(out/'requests_llm.json',llm_requests);dump(out/'items.json',items);dump(out/'train_events.json',events)
    pop=Counter(e['item_id'] for e in events);np.save(out/'popularity.npy',np.array([pop[i] for i in cf.item_ids],dtype=float))
    manifest={'cohort_manifest':base_manifest,'cohort_input_sha256':digest(requests),'llm_requests_sha256':digest(llm_requests),'llm_selection_counts':selection,'llm_targets':len(chosen),'llm_distinct_users':len(used),'training':cf.training_info,'training_seconds':time.perf_counter()-started,'source_weight_grid':[0,.1,.25,.5,1,2],'selection_seed':1105,'frozen_models_seed':2026}
    dump(out/'manifest.json',manifest)
    print('Models and LLM sample saved:',selection,flush=True)
    allids=cf.item_ids;index=cf.index;domain_indices={d:np.array([i for i,v in enumerate(allids) if items[v]['domain']==d]) for d in {q['target_domain'] for q in requests}}
    rows=[]
    for n,pair in enumerate(pairs.values()):
        q=pair['target_only'];source_history=[e for e in pair['cross_domain']['history'] if e['domain']!=q['target_domain']]
        ci=np.array([index[v] for v in q['candidates']]);ti=index[q['target_id']];seen={index[e['item_id']] for e in q['history'] if e['item_id'] in index};full=np.array([i for i in domain_indices[q['target_domain']] if i not in seen])
        base=dict(pair_id=q['pair_id'],user_id=q['user_id'],target_domain=q['target_domain'],split=q['cohort_split'],history_length=len(q['history']),source_history_length=len(source_history),history_bin=history_bin(len(q['history'])),full_candidate_count=len(full))
        for name,tool in [('cf',cf),('content',content)]:
            st=tool.embeddings @ (tool.user_state(q['history'])*len(q['history']));ss=tool.embeddings @ (tool.user_state(source_history)*len(source_history))
            for weight in manifest['source_weight_grid']:
                scores=st+weight*ss;rank=rank_target(scores,ci,ti,allids);fullrank=rank_target(scores,full,ti,allids)
                rows.append(dict(base,method=name,source_weight=weight,sampled_rank=rank,full_rank=fullrank,**metrics_from_rank(rank),**metrics_from_rank(fullrank,'full_')))
        scores=np.array([pop[v] for v in allids],dtype=float);rank=rank_target(scores,ci,ti,allids);fullrank=rank_target(scores,full,ti,allids)
        rows.append(dict(base,method='popularity',source_weight=0,sampled_rank=rank,full_rank=fullrank,**metrics_from_rank(rank),**metrics_from_rank(fullrank,'full_')))
        if (n+1)%100==0:print('Offline targets',n+1,flush=True)
    dump(out/'offline_results.json',rows);write_results_csv(out/'offline_results.csv',rows)
    values=('ndcg_at_10','recall_at_10','full_ndcg_at_10','full_recall_at_10')
    for name,groups in [('offline_summary',('split','method','source_weight')),('offline_by_history',('split','method','source_weight','history_bin')),('offline_by_domain',('split','method','source_weight','target_domain'))]:
        summary=aggregate_results(rows,groups,values);dump(out/f'{name}.json',summary);write_results_csv(out/f'{name}.csv',summary)
    selection={}
    for method in ('cf','content'):
        candidates=[]
        for w in manifest['source_weight_grid']:
            subset=[r for r in rows if r['split']=='validation' and r['method']==method and r['source_weight']==w]
            candidates.append((sum(r['ndcg_at_10'] for r in subset)/len(subset),-w,w))
        score,_,weight=max(candidates);test=[r for r in rows if r['split']=='test' and r['method']==method and r['source_weight']==weight]
        selection[method]={'weight':weight,'validation_ndcg':score,'test':aggregate_results(test,('method',),values)[0]}
    dump(out/'validation_selected_weights.json',selection);print('Validation-selected source weights',selection,flush=True)

if __name__=='__main__':main()
