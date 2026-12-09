#!/usr/bin/env python3
"""Audit frozen direct-ranker outputs and user-clustered paired uncertainty."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np

METRICS=['ndcg_at_10','recall_at_10','full_ndcg_at_10','full_recall_at_10']


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',default='runs/study/prepared')
    p.add_argument('--output',default='reports/study')
    p.add_argument('--draws',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1105)
    args=p.parse_args();source=Path(args.prepared);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    rows=json.loads((source/'offline_results.json').read_text())
    selection=json.loads((source/'validation_selected_weights.json').read_text())
    manifest=json.loads((source/'manifest.json').read_text())
    requests=json.loads((source/'requests_all.json').read_text())
    train=json.loads((source/'train_events.json').read_text())
    llm=json.loads((source/'requests_llm.json').read_text())
    lookup={(r['pair_id'],r['method'],float(r['source_weight'])):r for r in rows}
    assert len(lookup)==len(rows),'Duplicate metric rows'
    catalog={e['item_id'] for e in train}
    splits={k:{q['user_id'] for q in requests if q['cohort_split']==k} for k in ['validation','test']}
    checks={
        'validation_test_users_disjoint':not(splits['validation']&splits['test']),
        'training_evaluation_users_disjoint':not({e['user_id'] for e in train}&(splits['validation']|splits['test'])),
        'training_strictly_before_cutoff':all(e['timestamp']<1391212800 for e in train),
        'personal_history_strictly_before_query':all(e['timestamp']<q['target_timestamp'] for q in requests for e in q['history']),
        'all_targets_in_training_catalog':all(q['target_id'] in catalog for q in requests),
        'unique_llm_sample_users':len({q['user_id'] for q in llm})==len(llm)//2,
        'llm_sample_only_test':all(q['cohort_split']=='test' for q in llm),
        'all_full_ranks_in_catalog_range':all(1<=r['full_rank']<=r['full_candidate_count'] for r in rows),
        'all_sampled_ranks_in_range':all(1<=r['sampled_rank']<=50 for r in rows)}
    pilot=set(manifest['cohort_manifest']['cohort_protocol']['previous_pilot_users_forced_to_validation'])
    checks['previous_pilot_users_not_in_test']=not(pilot & splits['test'])
    expected_per_target=2*len(manifest['source_weight_grid'])+1
    counts=defaultdict(int)
    for r in rows:counts[r['pair_id']]+=1
    checks['all_targets_complete']=all(n==expected_per_target for n in counts.values()) and len(counts)==len(requests)//2
    for m in ['cf','content']:
        choices=[]
        for w in manifest['source_weight_grid']:
            vals=[r['ndcg_at_10'] for r in rows if r['split']=='validation' and r['method']==m and r['source_weight']==w]
            choices.append((float(np.mean(vals)),-w,w))
        checks[f'{m}_weight_selected_on_validation_only']=max(choices)[2]==selection[m]['weight']
    for r in rows:
        for prefix,rank_name in [('', 'sampled_rank'),('full_','full_rank')]:
            rank=r[rank_name];ndcg=1/np.log2(rank+1) if rank<=10 else 0.
            assert abs(r[prefix+'ndcg_at_10']-ndcg)<1e-12
            assert r[prefix+'recall_at_10']==float(rank<=10)
    checks['metrics_recomputed_from_saved_ranks']=True
    assert all(checks.values()),checks
    variants={'cf_target':('cf',0.),'cf_all_source':('cf',1.),'cf_selected':('cf',float(selection['cf']['weight'])),
              'content_target':('content',0.),'content_all_source':('content',1.),'content_selected':('content',float(selection['content']['weight'])),
              'popularity':('popularity',0.)}
    contrasts=[('cf_all_source','cf_target'),('cf_selected','cf_target'),('cf_selected','cf_all_source'),
               ('content_all_source','content_target'),('content_selected','content_target'),('content_selected','content_all_source'),
               ('cf_target','popularity'),('content_target','popularity'),('content_target','cf_target'),('content_selected','cf_selected')]
    anchors=[r for r in rows if r['method']=='cf' and r['source_weight']==0]
    groups=[]
    for split in ['validation','test']:
        groups.append((split,'all','all',lambda r:True))
        for domain in sorted({r['target_domain'] for r in anchors}):
            groups.append((split,'domain',domain,lambda r,d=domain:r['target_domain']==d))
        for h in sorted({r['history_bin'] for r in anchors}):
            groups.append((split,'history',h,lambda r,h=h:r['history_bin']==h))
        groups.append((split,'sparsity','1-4',lambda r:r['history_length']<=4))
        groups.append((split,'sparsity','5+',lambda r:r['history_length']>=5))
    rng=np.random.default_rng(args.seed);absolute=[];paired=[]
    for split,group,value,predicate in groups:
        sub=[r for r in anchors if r['split']==split and predicate(r)]
        if not sub:continue
        uids=sorted({r['user_id'] for r in sub});ui={u:i for i,u in enumerate(uids)}
        inds=rng.integers(0,len(uids),size=(args.draws,len(uids)))
        n=np.zeros(len(uids));sums={v:np.zeros((len(uids),len(METRICS))) for v in variants}
        values={v:[] for v in variants}
        for a in sub:
            u=ui[a['user_id']];n[u]+=1
            for variant,(method,weight) in variants.items():
                r=lookup[(a['pair_id'],method,weight)];vals=np.array([r[k] for k in METRICS])
                sums[variant][u]+=vals;values[variant].append(vals)
        denom=n[inds].sum(axis=1)[:,None]
        context={'split':split,'group':group,'value':value,'targets':len(sub),'users':len(uids)}
        for variant,ss in sums.items():
            samples=ss[inds].sum(axis=1)/denom
            for j,metric in enumerate(METRICS):
                absolute.append(dict(context,method=variant,source_weight=variants[variant][1],metric=metric,
                                     mean=float(ss[:,j].sum()/n.sum()),ci_low=float(np.quantile(samples[:,j],.025)),ci_high=float(np.quantile(samples[:,j],.975))))
        for left,right in contrasts:
            ds=sums[left]-sums[right];samples=ds[inds].sum(axis=1)/denom
            diffs=np.asarray(values[left])-np.asarray(values[right])
            for j,metric in enumerate(METRICS):
                paired.append(dict(context,left=left,right=right,metric=metric,
                                   mean_difference=float(ds[:,j].sum()/n.sum()),
                                   ci_low=float(np.quantile(samples[:,j],.025)),ci_high=float(np.quantile(samples[:,j],.975)),
                                   improved_targets=int((diffs[:,j]>0).sum()),worsened_targets=int((diffs[:,j]<0).sum()),tied_targets=int((diffs[:,j]==0).sum())))
    output={'checks':checks,'selected_weights':selection,'bootstrap':{'unit':'user','draws':args.draws,'seed':args.seed,'aggregation':'target-weighted mean, resampling whole users with all paired domain requests','multiplicity_adjustment':'none; exploratory intervals'},
            'full_candidate_count':{'mean':float(np.mean([r['full_candidate_count'] for r in anchors])),'min':min(r['full_candidate_count'] for r in anchors),'max':max(r['full_candidate_count'] for r in anchors)},
            'absolute':absolute,'paired':paired}
    (out/'offline_analysis.json').write_text(json.dumps(output,indent=2)+'\n')
    for filename,records in [('offline_absolute.csv',absolute),('offline_paired.csv',paired)]:
        with (out/filename).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    lines=['# Expanded direct-ranker experiment','',
           f"Test results use {len(splits['test'])} held-out users; confidence intervals resample users {args.draws} times. The source weight was selected exclusively on validation sampled NDCG@10. These are exploratory, unadjusted intervals.",'',
           '| Method | α | Sampled NDCG@10 | Sampled Recall@10 | Full NDCG@10 | Full Recall@10 |',
           '| --- | ---: | ---: | ---: | ---: | ---: |']
    for variant in variants:
        rs={r['metric']:r for r in absolute if r['split']=='test' and r['group']=='all' and r['method']==variant}
        lines.append('| '+variant+' | '+str(variants[variant][1])+' | '+' | '.join(f"{rs[k]['mean']:.4f}" for k in METRICS)+' |')
    lines+=['','Paired test differences (left minus right):','','| Contrast | Metric | Difference | User-bootstrap 95% CI |','| --- | --- | ---: | --- |']
    for r in paired:
        if r['split']=='test' and r['group']=='all' and r['metric'] in ['ndcg_at_10','full_ndcg_at_10']:
            lines.append(f"| {r['left']} − {r['right']} | {r['metric']} | {r['mean_difference']:.4f} | [{r['ci_low']:.4f}, {r['ci_high']:.4f}] |")
    lines+=['','All saved ranks and temporal/user/catalog invariants passed independent checks. Domain, history-length, and natural sparse-prefix results are in the accompanying CSV/JSON files. Full-catalog results concern warm training-catalog items; undated metadata and full-period 5-core selection remain limitations. Offline rankers incur zero LLM tokens, but this does not mean zero computation cost.','']
    (out/'OFFLINE_FINDINGS.md').write_text('\n'.join(lines))
    print(json.dumps({'checks':checks,'selected_weights':{m:s['weight'] for m,s in selection.items()},'test_main':[r for r in absolute if r['split']=='test' and r['group']=='all']},indent=2))


if __name__=='__main__':main()
