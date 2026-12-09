#!/usr/bin/env python3
"""E0 candidate compression audit; CPU only, frozen source artifacts untouched."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import argparse
from collections import defaultdict
import csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from scipy import sparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.cf import RankingTool

def dump(path,data):
    path.write_text(json.dumps(data,indent=2)+'\n')

def csvwrite(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def filehash(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def fit_knn(events,ids,k=100):
    users=sorted({e['user_id'] for e in events})
    ui={u:i for i,u in enumerate(users)};ii={v:i for i,v in enumerate(ids)}
    x=sparse.coo_matrix((np.ones(len(events)),
        ([ui[e['user_id']] for e in events],[ii[e['item_id']] for e in events])),
        shape=(len(users),len(ids))).tocsr()
    x.data[:]=1.
    norm=np.sqrt(np.asarray(x.sum(axis=0)).ravel())
    x=x@sparse.diags(1/np.maximum(norm,1))
    c=(x.T@x).tocsr();c.setdiag(0);c.eliminate_zeros()
    before=int(c.nnz);indices=[];data=[];indptr=[0]
    for i in range(len(ids)):
        a,b=c.indptr[i:i+2];js=c.indices[a:b];vs=c.data[a:b]
        keep=np.lexsort((js,-vs))[:k]
        indices.extend(js[keep].tolist());data.extend(vs[keep].tolist());indptr.append(len(indices))
    result=sparse.csr_matrix((data,indices,indptr),shape=c.shape);result.sort_indices()
    assert not np.any(result.diagonal())
    assert int(np.diff(result.indptr).max())<=k
    return result,dict(neighbors=k,training_users=len(users),training_events=len(events),
        training_items=len(ids),unpruned_nonzero_similarities=before,retained_nonzero_similarities=int(result.nnz),
        training_signal='binary user-item co-review cosine',query_signal='rating/5 weighted outgoing item neighbors',
        tuning='none; fixed k=100 diagnostic, not a stronger-backend claim')

def knn_scores(model,history,index):
    x=np.zeros(model.shape[0])
    for e in history:
        j=index.get(e['item_id'])
        if j is not None:x[j]+=float(e['rating'])/5.
    return np.asarray(x@model).ravel()

def random_scores(q,ids,seed):
    # No target_id, pair_id, candidate membership or saved outcome enters this hash.
    prefix=json.dumps([seed,q['user_id'],q['target_domain'],q['target_timestamp']],separators=(',',':'))+'|'
    return np.array([int.from_bytes(hashlib.blake2b((prefix+i).encode(),digest_size=8).digest(),'big')
                     for i in ids],dtype=np.uint64)

def summarize(rows,draws,seed):
    groups=defaultdict(list)
    for r in rows:
        cohorts=[r['split']]+(['llm64'] if r['llm_development_sample'] else [])
        strata=[('all','all'),('history','1-4' if r['target_history_length']<=4 else '5+'),('domain',r['target_domain'])]
        for cohort in cohorts:
            for group,value in strata:
                groups[(cohort,group,value,r['setting'],r['pool'],r['selector'],r['k'])].append(r)
    output=[]
    for key,data in sorted(groups.items()):
        result=dict(zip(('cohort','group','value','setting','pool','selector','k'),key))
        users=sorted({r['user_id'] for r in data});ui={u:i for i,u in enumerate(users)}
        counts=np.zeros(len(users));sums=np.zeros((len(users),3))
        fields=['coverage_at_k','ndcg_at_10','recall_at_10']
        for r in data:
            j=ui[r['user_id']];counts[j]+=1;sums[j]+=[r[f] for f in fields]
        result.update(targets=len(data),users=len(users))
        local=int.from_bytes(hashlib.blake2b(json.dumps([seed,key[:3]]).encode(),digest_size=8).digest(),'big')
        rng=np.random.default_rng(local);sample=rng.integers(0,len(users),size=(draws,len(users)))
        boot=sums[sample].sum(axis=1)/counts[sample].sum(axis=1)[:,None]
        for j,f in enumerate(fields):
            result[f]=float(sums[:,j].sum()/counts.sum())
            result[f+'_ci_low'],result[f+'_ci_high']=np.quantile(boot[:,j],[.025,.975]).tolist()
        c=result['coverage_at_k']
        result['conditional_ndcg_at_10_given_coverage']=result['ndcg_at_10']/c if c else None
        result['oracle_ndcg_at_10_ceiling']=c
        result['mean_pool_size']=float(np.mean([r['pool_size'] for r in data]))
        result['mean_positive_score_count']=float(np.mean([r['positive_score_count'] for r in data]))
        output.append(result)
    return output

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--prepared',default='runs/study/prepared')
    p.add_argument('--output',default='reports/attribution_v1/e0')
    p.add_argument('--seed',type=int,default=1105)
    p.add_argument('--bootstrap-draws',type=int,default=1000)
    p.add_argument('--skip-item-knn',action='store_true')
    a=p.parse_args();started=time.perf_counter();src=Path(a.prepared);out=Path(a.output)
    if (out/'manifest.json').exists():raise FileExistsError('Use a new output directory.')
    requests=json.loads((src/'requests_all.json').read_text())
    llm=json.loads((src/'requests_llm.json').read_text())
    events=json.loads((src/'train_events.json').read_text())
    metadata=json.loads((src/'items.json').read_text())
    previous=json.loads((src/'offline_results.json').read_text())
    oldmanifest=json.loads((src/'manifest.json').read_text())
    cf,content=[RankingTool.load(src/(m+'.npz')) for m in ('cf','content')]
    ids,index=cf.item_ids,cf.index
    assert ids==sorted(ids)==content.item_ids
    popularity=np.load(src/'popularity.npy')
    pairs=defaultdict(dict)
    for q in requests:pairs[q['pair_id']][q['setting']]=q
    llmpairs={q['pair_id'] for q in llm};evalusers={q['user_id'] for q in requests}
    assert not ({e['user_id'] for e in events}&evalusers)
    cutoff=oldmanifest['cohort_manifest']['global_cutoff_timestamp']
    assert all(e['timestamp']<cutoff for e in events)
    assert all(e['timestamp']<q['target_timestamp'] for q in requests for e in q['history'])
    domains={d:np.array([i for i,v in enumerate(ids) if metadata[v]['domain']==d])
             for d in {q['target_domain'] for q in requests}}
    old={(r['pair_id'],r['method'],r['source_weight']):r for r in previous}
    knn,knninfo=None,None
    if not a.skip_item_knn:
        t=time.perf_counter();knn,knninfo=fit_knn(events,ids);knninfo['fit_seconds']=time.perf_counter()-t
        print('Fitted item-kNN:',json.dumps(knninfo),flush=True)
    rows=[];rankings=[];checks=0
    for n,(pairid,pair) in enumerate(sorted(pairs.items())):
        q=pair['target_only'];cross=pair['cross_domain']
        assert q['candidates']==cross['candidates'] and q['target_id']==cross['target_id']
        ci=np.array([index[v] for v in q['candidates']]);ti=index[q['target_id']]
        assert len(set(ci.tolist()))==50
        seen={index[e['item_id']] for e in q['history'] if e['item_id'] in index}
        full=np.array([i for i in domains[q['target_domain']] if i not in seen])
        assert ti in ci and ti in full and set(ci).issubset(set(full))
        sh=[e for e in cross['history'] if e['domain']!=q['target_domain']]
        rand=random_scores(q,ids,a.seed)
        # Explicit label-substitution test of random policy.
        if n==0:
            changed=dict(q,target_id='FAKE_LABEL',pair_id='FAKE_PAIR',candidates=[])
            assert np.array_equal(rand,random_scores(changed,ids,a.seed))
        scoremap={s:{'popularity':popularity,'random':rand} for s in pair}
        for name,tool in [('cf',cf),('content',content)]:
            base=tool.embeddings@(tool.user_state(q['history'])*len(q['history']))
            extra=tool.embeddings@(tool.user_state(sh)*len(sh))
            scoremap['target_only'][name]=base;scoremap['cross_domain'][name]=base+extra
        if knn is not None:
            for setting,request in pair.items():
                scoremap[setting]['item_knn100']=knn_scores(knn,request['history'],index)
        for setting,methods in scoremap.items():
            context=dict(pair_id=pairid,user_id=q['user_id'],split=q['cohort_split'],
                llm_development_sample=pairid in llmpairs,setting=setting,target_domain=q['target_domain'],
                target_history_length=q['target_history_length'],source_history_length=len(sh) if setting=='cross_domain' else 0)
            for method,scores in sorted(methods.items()):
                assert np.all(np.isfinite(scores))
                for pool,indices in [('sampled50',ci),('full_catalog',full)]:
                    values=scores[indices] if method=='random' else -scores[indices]
                    order=indices[np.lexsort((indices,values))]
                    rank=int(np.flatnonzero(order==ti)[0])+1
                    if method in ('cf','content','popularity'):
                        weight=int(setting=='cross_domain') if method!='popularity' else 0
                        saved=old[(pairid,method,weight)]
                        field='sampled_rank' if pool=='sampled50' else 'full_rank'
                        assert rank==saved[field],(pairid,setting,method,pool,rank,saved[field])
                        checks+=1
                    rankings.append(dict(context,selector=method,pool=pool,target_rank=rank,
                        top50=[ids[i] for i in order[:50]],target_id=q['target_id']))
                    positive=int(np.sum(scores[indices]>0))
                    for k in (10,20,50):
                        covered=ti in order[:k]
                        assert covered==(rank<=k)
                        ndcg=float(1/np.log2(rank+1)) if covered and rank<=10 else 0.
                        recall=float(covered and rank<=10)
                        rows.append(dict(context,selector=method,pool=pool,pool_size=len(indices),k=k,
                            target_rank=rank,coverage_at_k=float(covered),ndcg_at_10=ndcg,
                            recall_at_10=recall,positive_score_count=positive))
        if (n+1)%100==0:print('Evaluated',n+1,'/',len(pairs),'paired targets',flush=True)
    summary=summarize(rows,a.bootstrap_draws,a.seed);out.mkdir(parents=True,exist_ok=True)
    csvwrite(out/'per_request.csv',rows);dump(out/'summary.json',summary);csvwrite(out/'summary.csv',summary)
    with (out/'rankings.jsonl').open('w') as f:
        for row in rankings:f.write(json.dumps(row)+'\n')
    if knn is not None:
        sparse.save_npz(out/'item_knn100.npz',knn);dump(out/'item_knn100_items.json',ids)
    manifest=dict(status='executed_development_audit_not_confirmatory',command=' '.join(sys.argv),
        seconds=time.perf_counter()-started,input_sha256={name:filehash(src/name) for name in
            ['requests_all.json','requests_llm.json','train_events.json','items.json','cf.npz',
             'content.npz','popularity.npy','offline_results.json','manifest.json']},
        source_manifest=oldmanifest,pairs=len(pairs),requests=len(requests),output_rows=len(rows),
        previous_rank_checks_passed=checks,item_knn=knninfo,llm_input_tokens=0,llm_output_tokens=0,
        settings={'target_only':'target history only','cross_domain':'all source history; alpha=1, no new tuning'},
        bootstrap={'unit':'user','draws':a.bootstrap_draws,'seed':a.seed,
            'aggregation':'target-weighted whole-user resampling','multiplicity':'none; exploratory'},
        selector_protocol='deterministic full ordering with nested prefixes K=10/20/50; no label-dependent repair',
        random_protocol='ascending BLAKE2b(seed,user_id,target_domain,target_timestamp,item_id); target_id/pair_id excluded',
        checks={'strict_temporal_prefix':True,'training_eval_user_disjoint':True,'sampled_subset_full':True,
            'unique_candidates_single_target':True,'missing_target_zero':True,'saved_ranks_exact':True,
            'random_policy_label_substitution_invariant':True},
        limitations=['All 782 outcomes were previously inspected; original test split is development evidence.',
            'Sampled50 injects the target alongside 49 uniform negatives; full catalog does not inject or repair.',
            'Full catalog is warm pre-cutoff training items in the target domain, excluding prior consumed items.',
            'Next observed review includes low ratings; unobserved items are not verified dislikes.',
            'Full-period 5-core preprocessing and undated metadata remain limitations.',
            'Coverage-conditioned quality is descriptive, not a causal selector effect.',
            'For K>=10, direct backend top-10 metrics stay constant; coverage and oracle ceiling can change.',
            'Fixed cosine item-kNN100 is untuned and is not presumed stronger.',
            'Zero LLM tokens does not imply zero CPU or training cost.',
            'One fixed random-policy seed; user intervals do not measure random-policy Monte Carlo variation.'])
    dump(out/'manifest.json',manifest)
    lines=['# E0 candidate selection and backend audit','',
        'Executed on frozen, already-inspected development data. No LLM/GPU calls; existing source artifacts unchanged.','',
        'Reproduce from repository root with a new destination:','',
        '    $PROJECT_HOME/.conda/envs/bias/bin/python scripts/analyze_attribution_candidates.py --output reports/attribution_v1/e0_reproduction','',
        'Item-kNN uses fixed binary cosine k=100 and rating/5 query weights. No hyperparameter search.','',
        f'All {checks:,} saved SVD/content/popularity sampled/full ranks were reproduced exactly.','',
        '| Cohort | Setting | Pool | Selector | N | Coverage@10 | Coverage@20 | Coverage@50 | Direct NDCG@10 | Direct Recall@10 |',
        '| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    indexed={(r['cohort'],r['setting'],r['pool'],r['selector'],r['k']):r for r in summary if r['group']=='all'}
    for cohort in ('llm64','test'):
        for setting in ('target_only','cross_domain'):
            for pool in ('sampled50','full_catalog'):
                for method in sorted(scoremap['target_only']):
                    aa,bb,cc=[indexed[(cohort,setting,pool,method,k)] for k in (10,20,50)]
                    lines.append(f"| {cohort} | {setting} | {pool} | {method} | {aa['targets']} | {aa['coverage_at_k']:.4f} | {bb['coverage_at_k']:.4f} | {cc['coverage_at_k']:.4f} | {aa['ndcg_at_10']:.4f} | {aa['recall_at_10']:.4f} |")
    lines+=['','## Interpretation and scope','',
        'Coverage@K is the oracle single-positive Recall@10 and NDCG@10 ceiling after selection. Misses score zero. Direct metrics use selector order and are identical for all K>=10. This isolates candidate availability/backend order, not LLM utilization.','',
        'Both settings share the same sampled candidate pool and target; cross_domain adds all pre-query source history with alpha=1. Random selection is label-independent, nested in K and shared across history settings.','',
        'Summary JSON/CSV provides natural history-length/domain groups and exploratory user-bootstrap 95% intervals. Validation/test denote the old split, not a new confirmation set. Conditional quality describes different covered request subsets and does not isolate a causal effect.','',
        'per_request.csv and rankings.jsonl retain metrics and selected IDs. All rankers consume zero LLM tokens.','',
        'Limitations:','']+['- '+v for v in manifest['limitations']]
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(output=str(out.resolve()),rows=len(rows),previous_rank_checks_passed=checks,
                         seconds=manifest['seconds']),indent=2))
if __name__=='__main__':main()

