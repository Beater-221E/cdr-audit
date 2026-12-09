#!/usr/bin/env python3
"""E0 fixed-seed sensitivity for label-independent sampled-pool random selectors."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze_attribution_candidates import random_scores,dump,csvwrite

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',default='runs/study/prepared')
    p.add_argument('--output',default='reports/attribution_v1/e0/random_seed_sensitivity')
    p.add_argument('--seeds',type=int,default=20)
    a=p.parse_args();src=Path(a.prepared);out=Path(a.output)
    if (out/'manifest.json').exists():raise FileExistsError('Use a new output directory')
    requests=[q for q in json.loads((src/'requests_all.json').read_text()) if q['setting']=='target_only']
    llm={q['pair_id'] for q in json.loads((src/'requests_llm.json').read_text())}
    rows=[]
    for seed in range(a.seeds):
        for q in requests:
            scores=random_scores(q,q['candidates'],seed)
            order=np.lexsort((np.array(q['candidates']),scores))
            rank=int(np.flatnonzero(np.array(q['candidates'])[order]==q['target_id'])[0])+1
            rows.append(dict(seed=seed,pair_id=q['pair_id'],user_id=q['user_id'],split=q['cohort_split'],
                llm64=q['pair_id'] in llm,rank=rank,coverage10=float(rank<=10),
                coverage20=float(rank<=20),coverage50=1.,
                ndcg10=float(1/np.log2(rank+1)) if rank<=10 else 0.))
    summary=[]
    for cohort in ['validation','test','llm64']:
        for seed in range(a.seeds):
            subset=[r for r in rows if r['seed']==seed and (r['llm64'] if cohort=='llm64' else r['split']==cohort)]
            summary.append(dict(cohort=cohort,seed=seed,targets=len(subset),
                **{k:float(np.mean([r[k] for r in subset])) for k in ['coverage10','coverage20','coverage50','ndcg10']}))
    across=[]
    for cohort in ['validation','test','llm64']:
        subset=[r for r in summary if r['cohort']==cohort]
        for metric in ['coverage10','coverage20','coverage50','ndcg10']:
            vals=[r[metric] for r in subset]
            across.append(dict(cohort=cohort,metric=metric,seeds=a.seeds,mean=float(np.mean(vals)),
                minimum=float(np.min(vals)),maximum=float(np.max(vals)),sd_across_policy_seeds=float(np.std(vals,ddof=1))))
    out.mkdir(parents=True,exist_ok=True)
    csvwrite(out/'per_request.csv',rows);csvwrite(out/'per_seed.csv',summary);dump(out/'across_seeds.json',across)
    dump(out/'manifest.json',dict(status='executed_development_sensitivity',command=' '.join(sys.argv),
        seeds=list(range(a.seeds)),existing_primary_seed_1105_unchanged=True,
        labels_not_used_for_seed_selection=True,scope='sampled50 only; same nested target-independent hash selector',
        theoretical_uniform_expectations=dict(coverage10=.2,coverage20=.4,coverage50=1.,
            ndcg10=float(sum(1/np.log2(np.arange(1,11)+1))/50)),
        interpretation='Across-seed SD describes random-policy Monte Carlo variation, not a user-sampling confidence interval.',
        llm_tokens=0))
    print(json.dumps(across,indent=2))
if __name__=='__main__':main()

