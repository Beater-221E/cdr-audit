#!/usr/bin/env python3
"""Post-hoc explanation of completed runs; no model calls or primary edits."""
import json,hashlib,sys,statistics,html
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.report_verification_v5 import summary_stats,table

def read(p):return json.loads(Path(p).read_text())
def main():
    base=ROOT/'reports/verification_v5/results';assert read(base/'audit.json')['status']=='passed'
    rows=read(base/'logical_results.json');requests={q['id']:q for q in read(ROOT/'runs/verification_v5/prepared/requests.json')}
    ids=sorted(requests);assert len(ids)==800
    by={(r['reader'],r['method'],r['request_id']):r for r in rows};primary=read(base/'primary.json')
    effects=[]
    for i in ids:
        d={p:by['qwen7b','v5_'+p+'_aligned',i]['ndcg_at_10']-statistics.mean(by['qwen7b','v5_'+p+'_permuted_'+str(s),i]['ndcg_at_10'] for s in (1701,1702,1703)) for p in ('AA','AB','BA','BB')}
        effects.append((d['AB'],(d['AB']+d['BA']-d['AA']-d['BB'])/2))
    for j,r in enumerate(primary):assert abs(statistics.mean(e[j] for e in effects)-r['mean'])<1e-14
    previous=0.
    for rank,r in enumerate(sorted(primary,key=lambda r:r['p_two_sided'])):
        previous=max(previous,min(1,r['p_two_sided']*(2-rank)));assert abs(previous-r['p_holm'])<1e-14
    aggregates=[];counts=[];per_user=[]
    for reader in ('qwen7b','vicuna7b'):
        records=[]
        for i in ids:
            a=by[reader,'v5_AB_aligned',i];target=requests[i]['target_id'];order=a['ranking'];aset=set(order)
            assert len(order)==len(aset)==10
            rank=lambda ranking:ranking.index(target)+1 if target in ranking else 11
            arank=rank(order);values=[]
            for seed in (1701,1702,1703):
                p=by[reader,'v5_AB_permuted_'+str(seed),i];porder=p['ranking'];pset=set(porder);prank=rank(porder)
                assert len(porder)==len(pset)==10
                values.append({'order_changed':float(order!=porder),'set_changed':float(aset!=pset),'jaccard':len(aset&pset)/len(aset|pset),'censored_target_rank_changed':float(arank!=prank),'aligned_minus_permuted_censored_rank':arank-prank,'absolute_censored_rank_change':abs(arank-prank),'aligned_minus_permuted_ndcg':a['ndcg_at_10']-p['ndcg_at_10']})
            record=dict(reader=reader,request_id=i,target_visible=a['target_visible'],**{k:statistics.mean(v[k] for v in values) for k in values[0]})
            records.append(record);per_user.append(record)
        for cohort,group in [('all',records),('cf20_target_visible',[r for r in records if r['target_visible']])]:
            assert len(group)==(800 if cohort=='all' else 469)
            for metric in ('order_changed','set_changed','jaccard','censored_target_rank_changed','aligned_minus_permuted_censored_rank','absolute_censored_rank_change'):
                aggregates.append(dict(reader=reader,cohort=cohort,metric=metric,**summary_stats([r[metric] for r in group],reader+cohort+metric+'posthoc',20000)))
            delta=[r['aligned_minus_permuted_ndcg'] for r in group]
            counts.append(dict(reader=reader,cohort=cohort,users=len(group),positive=sum(d>1e-12 for d in delta),zero=sum(abs(d)<=1e-12 for d in delta),negative=sum(d< -1e-12 for d in delta)))
    compression=[]
    for metric in ('ndcg_at_10','recall_at_10'):
        delta=[by['direct','sasrec_full50',i][metric]-by['direct','sasrec_visible20',i][metric] for i in ids]
        compression.append(dict(contrast='SAS_full50_minus_sameSAS_CF20',metric=metric,**summary_stats(delta,'compression'+metric+'posthoc',20000)))
    result={'status':'Post-hoc explanatory diagnostics specified after seeing complete primary results; not a new confirmed claim. No model calls.','sampling_unit':'Each user first averages all three predefined derangements; bootstrap resamples800 or469 user means, never2400 permutations.','rank_definition':'Censored top10 rank: target rank1..10 if returned, else11. This is not a full-ranking position. Negative aligned-minus-permuted rank means aligned is better.','counts_definition':'Signs of per-user aligned-minus-three-permutation-mean NDCG, numerical zero tolerance1e-12.','quality_boundary':'Changed output establishes behavioral sensitivity; it does not prove useful semantics or recover a failed primary hypothesis.','compression_boundary':'Net loss from filtering the same50 SAS scores toCF20; retained targets can move upward when higher-scored negatives are removed. Conditional sampled ranking, not full-catalog retrieval.','source_logical_results_sha256':hashlib.sha256((base/'logical_results.json').read_bytes()).hexdigest(),'source_code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'perturbations':aggregates,'ndcg_user_signs':counts,'compression':compression}
    (base/'diagnostics.json').write_text(json.dumps(result,indent=2)+'\n')
    (base/'diagnostics_per_user.json').write_text(json.dumps(per_user,indent=2)+'\n')
    audit={'status':'passed','scope':'Independent standard-library replay of completed-report contrasts and Holm arithmetic','users':len(ids),'H1':statistics.mean(e[0] for e in effects),'H2':statistics.mean(e[1] for e in effects),'holm_family':2}
    (base/'independent_statistics_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    page='<!doctype html><meta charset="utf-8"><title>Post-hoc verification diagnostics</title><style>body{font:16px sans-serif;max-width:1400px;margin:30px auto}table{border-collapse:collapse}td,th{padding:6px;border:1px solid #ccc}</style><h1>Post-hoc explanatory diagnostics</h1>'
    for k in ('status','sampling_unit','rank_definition','quality_boundary','compression_boundary'):page+='<p>'+html.escape(result[k])+'</p>'
    page+=table(aggregates,['reader','cohort','metric','mean','ci_low','ci_high','users'])+'<h2>Paired user signs</h2>'+table(counts,list(counts[0]))+'<h2>Candidate compression</h2>'+table(compression,['contrast','metric','mean','ci_low','ci_high','users'])
    (base/'diagnostics.html').write_text(page);print(json.dumps({'signs':counts,'compression':compression,'perturbations':aggregates},indent=2))
if __name__=='__main__':main()
