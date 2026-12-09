#!/usr/bin/env python3
"""Independent checks of exported audit tables; CPU only, no inference."""
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/memory_mechanism_v1'


def main():
    process=pd.read_csv(OUT/'process_table.csv').set_index('user_id')
    assert len(process)==1212 and process.cohort.value_counts().to_dict()=={'IO':840,'CV':372}
    pools={}
    for cohort,name,pool in [('IO','runs/cross_domain_memory_use_v1/prepared/confirmation.json','original'),
                              ('IO','runs/memory_revision_v1/prepared/hard5.json','hard5'),
                              ('CV','runs/memory_order_mechanism_v1/prepared/episodes.json','original')]:
        for ep in json.loads((ROOT/name).read_text()):
            if cohort=='CV' and ep['cohort']!='CV':continue
            pools[(ep['user_id'],pool)]={'candidates':{c['alias']:c for c in ep['candidates']},'target':ep['target_item_id']}
    groups=defaultdict(lambda:{'n':0,'selected':0,'targets':0,'aliases':set()})
    diagnostic_rows=[];nchecks=0;maxerr=0.;cv_observed=0;io_missing=0
    with (OUT/'candidate_table.csv').open() as f:
        for row in csv.DictReader(f):
            user,arm,pool=row['user_id'],row['condition'],row['candidate_pool']
            p=pools[(user,pool)];c=p['candidates'][row['alias']]
            assert c['item_id']==row['item_id'] and c['text']==row['candidate_text']
            assert c['cf_rank']==int(row['cf_rank']) and c['cf_score']==float(row['cf_score'])
            is_target=row['item_id']==p['target'];assert int(row['target_flag'])==int(is_target)
            group=groups[(user,arm)];group['n']+=1;group['selected']+=int(row['included_top10']);group['targets']+=int(is_target)
            assert row['alias'] not in group['aliases'];group['aliases'].add(row['alias'])
            assert (row['reader_rank']!='NA')==bool(int(row['included_top10']))
            if is_target:
                ndcg=0. if row['reader_rank']=='NA' else math.log(2)/math.log(float(row['reader_rank'])+1)
                err=abs(ndcg-float(process.loc[user,arm+'_ndcg']));assert err<1e-12
                maxerr=max(maxerr,err);nchecks+=1
                assert int(row['included_top10'])==int(process.loc[user,arm+'_hit'])
                if row['cohort']=='CV':cv_observed+=int(row['sim_to_F']!='NA' or row['sim_to_M']!='NA')
                if row['cohort']=='IO' and pool=='original':io_missing+=int(row['sim_to_F']=='NA' or row['sim_to_M']=='NA')
            if row['cohort']=='IO' and pool=='original' and arm in ['LF','LM']:
                diagnostic_rows.append({k:row[k] for k in ['user_id','item_id','condition','included_top10','cf_rank','sim_to_F','sim_to_M','source_brand_overlap']})
    for key,g in groups.items():assert (g['n'],g['selected'],g['targets'],len(g['aliases']))==(50,10,1,50),key
    assert nchecks==9048 and cv_observed==0 and io_missing==0
    d=pd.DataFrame(diagnostic_rows)
    f=d[d.condition=='LF'].copy();m=d[d.condition=='LM'].copy()
    joined=f.merge(m,on=['user_id','item_id'],suffixes=('_F','_M'),validate='one_to_one')
    x=pd.DataFrame({'logrank':np.log(joined.cf_rank_F.astype(float)),
                    'simdelta':joined.sim_to_M_F.astype(float)-joined.sim_to_F_F.astype(float),
                    'brand':pd.to_numeric(joined.source_brand_overlap_F,errors='coerce')})
    keep=x.notna().all(axis=1).groupby(joined.user_id).transform('all')
    x=x[keep];u=joined.loc[keep,'user_id'];x=x-x.groupby(u).transform('mean')
    y=joined.loc[keep,'included_top10_M'].astype(float)-joined.loc[keep,'included_top10_F'].astype(float)
    y=y-y.groupby(u).transform('mean')
    independent=np.linalg.lstsq(x.to_numpy(),y.to_numpy(),rcond=None)[0]
    reported=pd.read_csv(OUT/'inclusion_model_summary.csv').query("population=='ALL'").coefficient.to_numpy()
    coefficient_error=float(np.max(np.abs(independent-reported)));assert coefficient_error<1e-10
    from model_memory_mechanism import bootstrap_coefficients
    rng=np.random.default_rng(71);blocks=[rng.normal(size=(12,3)) for _ in range(5)];ys=[rng.normal(size=12) for _ in range(5)]
    xx=np.array([a.T@a for a in blocks]);xy=np.array([a.T@b for a,b in zip(blocks,ys)])
    result,diagnostic=bootstrap_coefficients(xx,xy,[np.arange(5)],25,20261111,25)
    weights=np.random.default_rng(20261111).multinomial(5,np.full(5,.2),size=25)
    direct=[]
    for counts in weights:
        X=np.concatenate([np.tile(a,(int(n),1)) for a,n in zip(blocks,counts) if n]);Y=np.concatenate([np.tile(b,int(n)) for b,n in zip(ys,counts) if n])
        direct.append(np.linalg.lstsq(X,Y,rcond=None)[0])
    bootstrap_error=float(np.max(np.abs(result-np.array(direct))));assert bootstrap_error<1e-10
    manifest=json.loads((OUT/'read_manifest.json').read_text());changed=[]
    for i,(rel,expected) in enumerate(manifest.items()):
        actual=hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()
        if actual!=expected:changed.append(rel)
        if (i+1)%2000==0:print('Input immutability checked',i+1,flush=True)
    assert not changed,changed
    dic=list(csv.DictReader((OUT/'variable_dictionary.csv').open()));assert len(dic)>=60 and all(None not in row for row in dic)
    result={'status':'passed','model_calls':0,'candidate_condition_groups':len(groups),'candidate_rows':sum(g['n'] for g in groups.values()),
            'independent_target_metric_checks':nchecks,'independent_target_metric_max_error':maxerr,
            'input_hashes_rechecked':len(manifest),'changed_inputs':changed,'independent_OLS_coefficient_max_error':coefficient_error,
            'bootstrap_sufficient_statistics_vs_literal_resampling_max_error':bootstrap_error,'synthetic_bootstrap_checks':25,
            'CV_target_similarity_observed':cv_observed,'IO_original_target_similarity_missing':io_missing,
            'variable_dictionary_rows':len(dic),
            'scope':'Exported candidate mappings, selected sets, scalar metrics, OLS algebra and synthetic clustered resampling; no model replay or original global server-log reconciliation.'}
    (OUT/'VALIDATION.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
