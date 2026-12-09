#!/usr/bin/env python3
"""Describe a fixed Amazon cross-domain cohort without target-dependent routing.

The split is assigned at user level using only domain and prefix length. All
eligible users are excluded together before freezing the shared training catalog.
Retrospective target diagnostics are explicitly marked and never define splits.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal_rec.data import load_dataset, prepare_requests


def history_bin(n):
    return '1-4' if n <= 4 else '5-19' if n <= 19 else '20+'


def norm(value):
    return re.sub(r'\s+', ' ', str(value).strip().casefold())


def category(value, leaf=False):
    parts = [norm(x) for x in str(value).split('>') if norm(x)]
    return parts[-1] if leaf and len(parts)>1 else parts[1] if len(parts)>1 else ''


def distribution(values):
    a=np.asarray(values, dtype=float)
    return {'n': len(a), 'mean': float(a.mean()), 'median':float(np.median(a)),
            'p10':float(np.quantile(a,.1)), 'p25':float(np.quantile(a,.25)),
            'p75':float(np.quantile(a,.75)), 'p90':float(np.quantile(a,.9)),
            'min':float(a.min()),'max':float(a.max())} if len(a) else {'n':0}


def correlation(xs,ys):
    if len(xs)<3 or len(set(xs))<2 or len(set(ys))<2:
        return {'rho':None,'n':len(xs)}
    r=spearmanr(xs,ys)
    return {'rho':float(r.statistic),'n':len(xs), 'interpretation':'descriptive; no independent-target p-value because users repeat'}


def diagnostic_intervals(rows, seed, draws=2000):
    """Clustered paired intervals for fixed, retrospective metadata diagnostics."""
    def num(x):
        return float(x) if str(x) not in ['True','False'] else float(str(x)=='True')
    pairs={
        'target_brand_repeat_minus_negative':('retrospective_target_brand_seen_in_target','retrospective_negative_brand_seen_fraction'),
        'target_leaf_repeat_minus_negative':('retrospective_target_leaf_seen_in_target','retrospective_negative_leaf_seen_fraction'),
        'target_prefix_cosine_advantage':('retrospective_target_to_target_prefix_cosine','retrospective_negative_to_target_prefix_cosine'),
        'source_prefix_cosine_advantage':('retrospective_target_to_source_prefix_cosine','retrospective_negative_to_source_prefix_cosine')}
    output=[]
    rng=np.random.default_rng(seed)
    for split_name in ['all','validation','test']:
        sub=[r for r in rows if split_name=='all' or r['split']==split_name]
        uids=sorted({r['user_id'] for r in sub}); ui={u:i for i,u in enumerate(uids)}
        indices=rng.integers(0,len(uids),size=(draws,len(uids)))
        count=np.zeros(len(uids))
        for r in sub:count[ui[r['user_id']]]+=1
        for name,(a,b) in pairs.items():
            sums=np.zeros(len(uids))
            for r in sub:sums[ui[r['user_id']]]+=num(r[a])-num(r[b])
            samples=sums[indices].sum(axis=1)/count[indices].sum(axis=1)
            output.append({'split':split_name,'diagnostic':name,'targets':len(sub),'users':len(uids),
                           'mean_difference':float(sums.sum()/count.sum()),
                           'ci_low':float(np.quantile(samples,.025)),'ci_high':float(np.quantile(samples,.975)),
                           'bootstrap_unit':'user','draws':draws})
    return output


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data-root',default='../llm4rec-bias-Integrated/data/processed/amazon14')
    ap.add_argument('--output',default='reports/cohort_patterns')
    ap.add_argument('--seed',type=int,default=2026)
    ap.add_argument('--pilot-requests',default='runs/prepared/requests.json')
    ap.add_argument('--refresh-diagnostics',action='store_true')
    args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    if args.refresh_diagnostics:
        summary=json.loads((out/'summary.json').read_text())
        with (out/'cohort.csv').open() as f:rows=list(csv.DictReader(f))
        summary['diagnostic_intervals']=diagnostic_intervals(rows,args.seed)
        for r in summary['prefix_correlations'].values():
            r.pop('p_value',None)
            r['interpretation']='descriptive; no independent-target p-value because users repeat'
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        requests=json.loads((out/'requests.json').read_text())
        (out/'user_split.json').write_text(json.dumps({q['user_id']:q['cohort_split'] for q in requests},indent=2)+'\n')
        print(json.dumps(summary['diagnostic_intervals'],indent=2))
        return
    if (out/'summary.json').exists():
        raise ValueError('Refusing to overwrite an existing completed cohort; use a new --output')
    events,items=load_dataset(args.data_root,['Beauty','Toys_and_Games'])
    train,requests,manifest=prepare_requests(events,items,args.seed,n_users_per_domain=100000,
                                           candidate_size=50,train_quantile=.8,min_history=1)
    assert manifest['global_cutoff_timestamp']==1391212800, 'Expected fixed 2014-02-01 UTC cutoff'
    catalog={e['item_id'] for e in train}
    by_user=defaultdict(list)
    paired={q['pair_id']:q for q in requests if q['setting']=='cross_domain'}
    for q in paired.values(): by_user[q['user_id']].append(q)
    # Stratification uses one deterministic anchor target per user and only
    # observable prefix length. Both target domains stay in the same split.
    strata=defaultdict(list)
    for uid, qs in sorted(by_user.items()):
        anchor=min(qs,key=lambda q:(q['target_domain'],q['target_timestamp']))
        strata[(anchor['target_domain'],history_bin(anchor['target_history_length']))].append(uid)
    split={}
    pilot_path=Path(args.pilot_requests)
    pilot_users={q['user_id'] for q in json.loads(pilot_path.read_text())} if pilot_path.exists() else set()
    for key,uids in sorted(strata.items()):
        uids.sort(key=lambda u:hashlib.sha256(f'{args.seed}|split|{u}'.encode()).hexdigest())
        # Previously inspected pilot identities belong only to validation;
        # fill remaining slots without inspecting held-out target labels.
        uids.sort(key=lambda u: u not in pilot_users)
        nval=max(1,round(len(uids)*.2))
        nval=max(nval,sum(u in pilot_users for u in uids))
        for i,u in enumerate(uids):split[u]='validation' if i<nval else 'test'
    for q in requests:q['cohort_split']=split[q['user_id']]
    (out/'user_split.json').write_text(json.dumps(split,indent=2)+'\n')
    manifest['cohort_protocol']={
        'all_eligible_users_excluded_once':True,'validation_fraction':.2,
        'split_unit':'user; both target-domain requests stay together',
        'stratification':'anchor target domain then observed target history length 1-4/5-19/20+',
        'target_independent_split':True,'seed':args.seed,
        'previous_pilot_users_forced_to_validation':sorted(pilot_users & set(by_user)),
        'scope':'Natural sparse observed prefixes within full-period 5-core data, not population cold-start',
        'explicit_cutoff_utc':'2014-02-01T00:00:00Z',
        'requests_sha256_with_split':hashlib.sha256(json.dumps(requests,sort_keys=True).encode()).hexdigest()}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (out/'requests.json').write_text(json.dumps(requests)+'\n')
    (out/'train_events.json').write_text(json.dumps(train)+'\n')
    (out/'items.json').write_text(json.dumps(items)+'\n')
    # Fit a descriptive lexical vocabulary on static training-catalog metadata,
    # using no interaction matrix, evaluation target selection, or response label.
    itemids=sorted(items)
    ids={item:i for i,item in enumerate(itemids)}
    docs=[' '.join(str(items[i].get(k,'')) for k in ('title','categories','brand')) for i in itemids]
    vec=TfidfVectorizer(stop_words='english',max_features=12000,sublinear_tf=True)
    vec.fit([docs[ids[i]] for i in sorted(catalog)])
    matrix=vec.transform(docs)
    brands={i:norm(m.get('brand','')) for i,m in items.items()}
    cats={i:category(m.get('categories','')) for i,m in items.items()}
    leaves={i:category(m.get('categories',''),True) for i,m in items.items()}
    event_lookup={(e['user_id'],e['item_id'],e['timestamp']):e for e in events}
    rows=[]
    for q in paired.values():
        t=[e for e in q['history'] if e['domain']==q['target_domain']]
        s=[e for e in q['history'] if e['domain']!=q['target_domain']]
        tv=normalize(np.asarray(matrix[[ids[e['item_id']] for e in t]].mean(axis=0)))
        sv=normalize(np.asarray(matrix[[ids[e['item_id']] for e in s]].mean(axis=0)))
        tb={brands[e['item_id']] for e in t}-{''};sb={brands[e['item_id']] for e in s}-{''}
        tc={cats[e['item_id']] for e in t}-{''};sc={cats[e['item_id']] for e in s}-{''}
        tl={leaves[e['item_id']] for e in t}-{''};sl={leaves[e['item_id']] for e in s}-{''}
        target_event=event_lookup[(q['user_id'],q['target_id'],q['target_timestamp'])]
        negative=[i for i in q['candidates'] if i!=q['target_id']]
        sim_t=matrix[[ids[i] for i in q['candidates']]]@tv.ravel()
        sim_s=matrix[[ids[i] for i in q['candidates']]]@sv.ravel()
        ti=q['candidates'].index(q['target_id'])
        row={'pair_id':q['pair_id'],'user_id':q['user_id'],'split':split[q['user_id']],
             'target_domain':q['target_domain'],'target_timestamp':q['target_timestamp'],
             'target_history_length':len(t),'source_history_length':len(s),
             'history_bin':history_bin(len(t)),'target_known_history':sum(e['item_id'] in catalog for e in t),
             'source_known_history':sum(e['item_id'] in catalog for e in s),
             'target_mean_rating':float(np.mean([e['rating'] for e in t])),
             'source_mean_rating':float(np.mean([e['rating'] for e in s])),
             'target_low_rating_fraction':float(np.mean([e['rating']<=2 for e in t])),
             'source_low_rating_fraction':float(np.mean([e['rating']<=2 for e in s])),
             'target_recency_days':(q['target_timestamp']-max(e['timestamp'] for e in t))/86400,
             'source_recency_days':(q['target_timestamp']-max(e['timestamp'] for e in s))/86400,
             'source_more_recent':max(e['timestamp'] for e in s)>max(e['timestamp'] for e in t),
             'source_history_share':len(s)/(len(t)+len(s)),
             'prefix_lexical_cosine':float(tv.ravel()@sv.ravel()),
             'prefix_shared_brand_count':len(tb&sb),'prefix_shared_category_count':len(tc&sc),
             'prefix_shared_leaf_count':len(tl&sl),
             'retrospective_target_rating':target_event['rating'],
             'retrospective_target_brand_seen_in_target':bool(brands[q['target_id']] and brands[q['target_id']] in tb),
             'retrospective_target_brand_seen_in_source':bool(brands[q['target_id']] and brands[q['target_id']] in sb),
             'retrospective_target_leaf_seen_in_target':bool(leaves[q['target_id']] and leaves[q['target_id']] in tl),
             'retrospective_target_leaf_seen_in_source':bool(leaves[q['target_id']] and leaves[q['target_id']] in sl),
             'retrospective_negative_brand_seen_fraction':float(np.mean([bool(brands[i] and brands[i] in tb) for i in negative])),
             'retrospective_negative_leaf_seen_fraction':float(np.mean([bool(leaves[i] and leaves[i] in tl) for i in negative])),
             'retrospective_target_to_target_prefix_cosine':float(sim_t[ti]),
             'retrospective_target_to_source_prefix_cosine':float(sim_s[ti]),
             'retrospective_negative_to_target_prefix_cosine':float(np.delete(sim_t,ti).mean()),
             'retrospective_negative_to_source_prefix_cosine':float(np.delete(sim_s,ti).mean())}
        rows.append(row)
    with (out/'cohort.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    grouped=[]
    for domain in ['all','Beauty','Toys_and_Games']:
      for bin_ in ['all','1-4','5-19','20+']:
       for split_ in ['all','validation','test']:
        sub=[r for r in rows if (domain=='all' or r['target_domain']==domain) and (bin_=='all' or r['history_bin']==bin_) and (split_=='all' or r['split']==split_)]
        if not sub:continue
        rec={'domain':domain,'history_bin':bin_,'split':split_,'targets':len(sub),'users':len({r['user_id'] for r in sub})}
        for k,v in rows[0].items():
            if isinstance(v,(int,float,bool)) and k!='target_timestamp':rec[k]=float(np.mean([r[k] for r in sub]))
        grouped.append(rec)
    with (out/'grouped.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(grouped[0]));w.writeheader();w.writerows(grouped)
    users_by_domain={d:{e['user_id'] for e in events if e['domain']==d} for d in manifest['domains']}
    pre_users_by_domain={d:{e['user_id'] for e in events if e['domain']==d and e['timestamp']<1391212800} for d in manifest['domains']}
    itemsets={d:{m['original_item_id'] for m in items.values() if m['domain']==d} for d in manifest['domains']}
    brandsets={d:{brands[i] for i,m in items.items() if m['domain']==d}-{''} for d in manifest['domains']}
    categories={d:Counter(cats[i] for i,m in items.items() if m['domain']==d) for d in manifest['domains']}
    d1,d2=manifest['domains']
    summary={'events':len(events),'items':len(items),'users':manifest['n_users'],
             'genuine_shared_users':len(users_by_domain[d1]&users_by_domain[d2]),
             'shared_users_with_pre_cutoff_events_in_both':len(pre_users_by_domain[d1]&pre_users_by_domain[d2]),
             'shared_user_fraction_of_union':len(users_by_domain[d1]&users_by_domain[d2])/len(users_by_domain[d1]|users_by_domain[d2]),
             'shared_original_items':len(itemsets[d1]&itemsets[d2]),
             'distinct_brands_per_domain':{d:len(brandsets[d]) for d in manifest['domains']},
             'shared_brand_count':len(brandsets[d1]&brandsets[d2]),
             'shared_brands':sorted(brandsets[d1]&brandsets[d2]),
             'categories':{d:dict(c) for d,c in categories.items()},
             'preliminary_eligible_targets':sum(manifest['eligible_users_per_domain'].values()),
             'cohort_targets':len(rows),'cohort_users':len(by_user),'training_events':len(train),
             'training_cross_domain_users':len({e['user_id'] for e in train if e['domain']==d1}&{e['user_id'] for e in train if e['domain']==d2}),
             'split_target_counts':dict(Counter(r['split'] for r in rows)),
             'split_user_counts':dict(Counter(split.values())),
             'history_bin_counts':dict(Counter(r['history_bin'] for r in rows)),
             'by_domain_history_counts':{d:dict(Counter(r['history_bin'] for r in rows if r['target_domain']==d)) for d in manifest['domains']},
             'prefix_statistics':{k:distribution([r[k] for r in rows]) for k in ['target_history_length','source_history_length','prefix_lexical_cosine','target_recency_days','source_recency_days','source_history_share']},
             'prefix_correlations':{
                 'target_vs_source_history_length':correlation([r['target_history_length'] for r in rows],[r['source_history_length'] for r in rows]),
                 'target_vs_source_mean_rating':correlation([r['target_mean_rating'] for r in rows],[r['source_mean_rating'] for r in rows]),
                 'target_vs_source_recency':correlation([r['target_recency_days'] for r in rows],[r['source_recency_days'] for r in rows])},
             'all_grouped':grouped[0],
             'checks':{'strict_cutoff':all(e['timestamp']<1391212800 for e in train),
                       'disjoint_validation_test_users':not({u for u,s in split.items() if s=='validation'}&{u for u,s in split.items() if s=='test'}),
                       'train_excludes_cohort_users':not({e['user_id'] for e in train}&set(by_user)),
                       'all_requests_labeled':all(q['cohort_split'] in ['validation','test'] for q in requests)},
             'caveats':['The original data used full-period 5-core filtering.',
                        'Paired domain requests are not independent; inferential intervals must cluster by user.',
                        'Lexical overlap is a descriptive proxy, not proof of relevance or irrelevance.',
                        'Retrospective target fields are diagnostics only, never routing features or split criteria.',
                        'Held-out target is next observed review including low ratings; no preference endorsement label.',
                        '50 candidates use uniform negatives; not full-catalog retrieval.']}
    assert all(summary['checks'].values())
    summary['diagnostic_intervals']=diagnostic_intervals(rows,args.seed)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ['cohort_targets','cohort_users','training_events','training_cross_domain_users','split_target_counts','split_user_counts','history_bin_counts','by_domain_history_counts','prefix_statistics','prefix_correlations','all_grouped','checks']},indent=2))

if __name__=='__main__':main()
