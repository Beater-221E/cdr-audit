#!/usr/bin/env python3
"""Independent score/rank/metric and main-contrast audit of the backend scan."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='reports/discovery_v3/backend');args=p.parse_args()
    out=Path(args.output);read=lambda p:json.loads(p.read_text())
    protocol=read(out/'registered_grid.json');manifest=read(out/'manifest.json')
    src=Path(protocol['source_prepared']);requests=read(src/'requests_all.json')
    qs=sorted([q for q in requests if q['setting']=='target_only'],key=lambda q:q['pair_id'])
    saved=np.load(out/'metric_tensor.npz');scores=np.load(out/'sampled_candidate_scores.npz')
    names=saved['conditions'].tolist();matrix=saved['metrics'];checked=0
    all_scores=scores['scores'];all_candidate_ids=scores['candidate_ids']
    def check(ok,message):
        nonlocal checked
        assert ok,message
        checked+=1
    check(hashlib.sha256(Path('scripts/discover_backend_patterns.py').read_bytes()).hexdigest()==protocol['adapter_sha256'],'registered code')
    for name,value in protocol['source_sha256'].items():
        check(hashlib.sha256((src/name).read_bytes()).hexdigest()==value,'source hash')
    check(matrix.shape==(43,782,2,4),'grid shape')
    check(names==[c['name'] for c in protocol['cells']]==scores['conditions'].tolist(),'all cells reported')
    check(saved['pair_ids'].tolist()==[q['pair_id'] for q in qs],'pair order')
    for qi,q in enumerate(qs):
        ids=all_candidate_ids[qi].tolist();target=ids.index(q['target_id'])
        check(ids==q['candidates'] and len(set(ids))==50,'candidate pool')
        lexical=np.array([i<q['target_id'] for i in ids])
        for ci in range(43):
            values=all_scores[ci,qi]
            rank=1+int(np.sum(values>values[target]))+int(np.sum((values==values[target])&lexical))
            metric=[float(1/np.log2(rank+1)) if rank<=10 else 0.,float(rank<=10),float(rank<=20),float(rank<=50)]
            check(np.allclose(matrix[ci,qi,0],metric,atol=1e-14,rtol=0),'sampled rank metric')
    ci={n:i for i,n in enumerate(names)};qi={q['pair_id']:i for i,q in enumerate(qs)}
    rows=list(csv.DictReader((out/'per_request.csv').open()))
    check(len(rows)==67252,'raw grid rows')
    fields=['ndcg_at_10','recall_at_10','coverage_at_20','coverage_at_50']
    for r in rows:
        rank=int(r['target_rank']);pool=int(r['pool']=='full_catalog')
        check(np.allclose(matrix[ci[r['condition']],qi[r['pair_id']],pool],[float(r[f]) for f in fields],atol=1e-14,rtol=0),'raw/tensor')
        check(float(r['ndcg_at_10'])==(float(1/np.log2(rank+1)) if rank<=10 else 0.),'raw NDCG')
    primary=[]
    for r in read(out/'contrasts.json'):
        if r['cohort']=='all782' and r['stratum']=='all':
            pool=int(r['pool']=='full_catalog')
            for j,f in enumerate(fields[:2]):
                delta=(matrix[ci[r['left']],:,pool,j]-matrix[ci[r['right']],:,pool,j]).mean()
                check(abs(delta-r[f+'_delta'])<1e-12,'paired mean')
                primary.append((r,f,r[f+'_p_unadjusted']))
    adjusted=0.
    for k,(r,f,p) in enumerate(sorted(primary,key=lambda x:x[2])):
        adjusted=max(adjusted,min(1.,p*(len(primary)-k)))
        check(r[f+'_p_holm_all_primary']==adjusted,'Holm family')
    result=dict(status='passed',assertions=checked,raw_rows=len(rows),sampled_score_rank_checks=43*782,
        primary_family=len(primary),scope='Source hashes, complete grid, all sampled ranks from scores, all raw/full rank metrics, primary paired means and Holm.',
        limitations='Does not independently rerun every full-catalog scoring or SASRec inference; intervals remain exploratory.')
    (out/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
