#!/usr/bin/env python3
"""Freeze fresh users, dev-only source weight, and six-cell reader fixtures.

Reuses the audited single jointly fitted SVD. No LLM calls. The selection and
protocol are published before calibration or confirmation outcomes are scored.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_cross_domain_transfer_users_v1 import DOMAINS, CUTOFF, SEED, audit, digest, read, sha
from personal_rec.cf import RankingTool
import numpy as np

ALPHAS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0)
METADATA_CAPS = {'title':160, 'categories':100, 'brand':60}
FACT_EVENTS = 6


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,ensure_ascii=False,allow_nan=False,indent=2)
        stream.write('\n')


def write_rows(path, rows):
    with Path(path).open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')


def safe_text(value, limit):
    if not isinstance(value,str):
        value=json.dumps(value,ensure_ascii=False,separators=(',',':'))
    return ' '.join(value.split())[:limit]


def metadata_fields(item):
    return {field:safe_text(item.get(field,''),limit) for field,limit in METADATA_CAPS.items()}


def item_text(item):
    m=metadata_fields(item)
    return ' | '.join(field+': '+m[field] for field in METADATA_CAPS)


def factual_memory(history, domain, items, prefix):
    ratings=Counter(str(e['rating']) for e in history)
    facts=[]
    for e in history[-FACT_EVENTS:]:
        stamp=datetime.fromtimestamp(e['timestamp'],timezone.utc).isoformat().replace('+00:00','Z')
        metadata=metadata_fields(items[e['item_id']])
        facts.append({'fact_id':'fact-'+digest([domain,e])[:20],
            'item_id':e['item_id'],'timestamp':e['timestamp'],
            'date_utc':stamp,'rating':e['rating'],'domain':domain,
            **metadata,'metadata':metadata,'event_sha256':digest(e),
            'metadata_sha256':digest(items[e['item_id']])})
    text=(f'{prefix} domain: {domain.replace("_"," ")}. Observed reviews: {len(history)}. '
          +'Rating counts: '+', '.join(f'{k}/5={ratings[k]}' for k in sorted(ratings))+'.\n'
          +f'Most recent {len(facts)} observed reviews (oldest to newest):\n')
    text+='\n'.join(f'{f["date_utc"]} | rating: {f["rating"]}/5 | '
        +' | '.join(k+': '+f['metadata'][k] for k in METADATA_CAPS) for f in facts)
    return text, facts


def choose_cohort(rows, dev_n, confirm_n):
    selected=[]
    counts={}
    for domain in DOMAINS:
        pool=sorted((q for q in rows if q['domain']==domain),
            key=lambda q:(digest([SEED,'selection',q['user_id']]),q['user_id']))
        if len(pool)<=dev_n:
            raise ValueError('Insufficient fresh users for disjoint dev and confirmation: '+domain)
        n_confirm=min(confirm_n,len(pool)-dev_n)
        for phase, subset in [('dev',pool[:dev_n]),('confirm',pool[dev_n:dev_n+n_confirm])]:
            for row in subset:
                selected.append(dict(row,phase=phase))
        counts[domain]={'eligible':len(pool),'dev':dev_n,'confirm':n_confirm,
                        'unused_reserve':len(pool)-dev_n-n_confirm}
    return sorted(selected,key=lambda q:(q['phase'],q['request_id'])), counts


def ranking(ids, scores):
    return sorted(ids,key=lambda item:(-float(scores[item]),item))


def target_metrics(order, target):
    rank=order.index(target)+1 if target in order else None
    hit=rank is not None and rank<=10
    return {'target_rank':rank,'recall_at_10':float(hit),
            'ndcg_at_10':1/math.log2(rank+1) if hit else 0.0}


def full_scores(tool, q, catalog):
    target=tool.user_state(q['history'])
    source=tool.user_state(q['source_history'])
    seen={e['item_id'] for e in q['history']}
    ids=[i for i in catalog[q['domain']] if i not in seen]
    matrix=tool.embeddings[[tool.index[i] for i in ids]]
    a,b=matrix @ target, matrix @ source
    return ids,a,b


def verify_backend(backend, prepared, availability):
    done=read(backend/'DONE.json')
    for name,expected in done['output_sha256'].items():
        if sha(backend/name)!=expected:
            raise ValueError('Frozen joint CF asset changed: '+name)
    manifest=read(backend/'manifest.json')
    checkpoint=sha(backend/'cf.npz')
    if manifest.get('checkpoint_sha256')!=checkpoint:
        raise ValueError('Joint CF checkpoint not bound to training manifest')
    inherited=read(prepared/'manifest.json')
    if inherited['training_query_user_overlap']!=0:
        raise ValueError('Inherited training exclusion audit is not clean')
    for domain in DOMAINS:
        raw_path=str((Path(availability['dataset_root'])/domain/'interactions.jsonl').resolve())
        matches=[v for k,v in inherited['input_sha256'].items() if k.endswith('/'+domain+'/interactions.jsonl')]
        if matches != [availability['input_sha256'][raw_path]]:
            raise ValueError('Raw input changed since backend preparation')
    train_hash=sha(prepared/'train_events.json')
    if manifest['input_sha256'].get('runs/evidence_coverage_v7/prepared/train_events.json')!=train_hash:
        raise ValueError('Joint CF is not bound to the inherited training events')
    if manifest['input_sha256'].get('runs/evidence_coverage_v7/prepared/heldout_users.json',sha(prepared/'heldout_users.json'))!=sha(prepared/'heldout_users.json'):
        raise ValueError('Inherited heldout bank changed')
    return {'checkpoint_sha256':checkpoint,'backend_manifest_sha256':sha(backend/'manifest.json'),
        'backend_done_sha256':sha(backend/'DONE.json'),
        'train_events_sha256':train_hash,
        'prepared_manifest_sha256':sha(prepared/'manifest.json')}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',default=str(ROOT.parent/'llm4rec-bias-Integrated/data/processed/amazon23'))
    parser.add_argument('--output',default=str(ROOT/'runs/cross_domain_transfer_v1/fixture'))
    parser.add_argument('--dev-per-domain',type=int,default=64)
    parser.add_argument('--confirm-per-domain',type=int,default=199)
    parser.add_argument('--history-file',action='append',default=[])
    args=parser.parse_args()
    out=Path(args.output).resolve()
    if out.exists(): raise FileExistsError('Never overwrite an existing frozen/incomplete fixture')
    if not out.is_relative_to(ROOT/'runs/cross_domain_transfer_v1'):
        raise ValueError('Output must be under runs/cross_domain_transfer_v1')
    start=time.perf_counter()
    availability, eligible, used=audit(args.data,args.history_file)
    selected, counts=choose_cohort(eligible,args.dev_per_domain,args.confirm_per_domain)
    ids={q['user_id'] for q in selected}
    if len(ids)!=len(selected) or ids&used:
        raise ValueError('Duplicate or previously evaluated identity in new cohort')
    prepared=ROOT/'runs/evidence_coverage_v7/prepared'
    backend=ROOT/'runs/evidence_coverage_v7/backend'
    inputs=verify_backend(backend,prepared,availability)
    tool=RankingTool.load(backend/'cf.npz')
    catalog=read(prepared/'catalog_by_domain.json')
    if set(tool.item_ids)!=set(i for values in catalog.values() for i in values):
        raise ValueError('Joint catalog and checkpoint disagree')
    bank=set(read(prepared/'heldout_users.json'))
    if not ids<=bank: raise ValueError('Selected users are not all excluded from CF training')
    # Persist selection BEFORE fitting alpha or computing any confirmation metric.
    out.mkdir(parents=True)
    protocol={'schema':'cross-domain-transfer-v1','seed':SEED,'cutoff':CUTOFF,
        'status':'selection_frozen_before_dev_calibration_and_confirm_outcomes',
        'created_utc':datetime.now(timezone.utc).isoformat(),
        'population':counts,'domain_assignment':availability['domain_assignment'],
        'eligibility':availability['eligibility'],
        'selection':f'Per assigned domain, sort SHA256([seed,selection,native_user]); first{args.dev_per_domain} dev, next{args.confirm_per_domain} confirm. No score/coverage filter. One native user per request. Remaining users stay reserved; no automatic expansion.',
        'joint_cf':'Reuse audited single joint user-by-union-item SVD32, seed2026, n_iter7; 9408 bank users excluded.',
        'profile':'Per-domain sum(rating/5 * known item embedding) divided by all prefix event count; absent embedding contributes zero.',
        'cross_state':'target_profile + alpha*source_profile',
        'alpha_grid':list(ALPHAS),'alpha_selection':'One global alpha maximizing equally weighted dev-user full-catalog NDCG@10; ties choose smallest alpha. Zero is permitted.',
        'candidate_pool':'C0 natural full-catalog top50 unseen target-domain items, same for every arm; target never injected; users never filtered by coverage.',
        'orders':'cf=C0 common candidate order; shuffled=fixed hash(seed,shuffle,user,item), identical across four reader conditions.',
        'six_conditions':{'C0':'direct target-only CF','C1':'direct source+target CF',
            'A':'target CF + target facts','B':'target CF + target and source facts',
            'C':'cross CF + target facts','D':'cross CF + target and source facts'},
        'text':{'recent_event_count_each_domain':FACT_EVENTS,'metadata_caps_characters':METADATA_CAPS,
            'full_history_statistics':'event count and exact rating histogram',
            'target_invariance':'combined = target + two newlines + source; target bytes never change',
            'build_llm_calls':0},
        'primary_contrasts':['D-C','D-C1_native'],
        'primary_definitions':{'D-C':'Source factual memory increment with source-aware CF; user-paired NDCG@10 averaged across two candidate orders',
            'D-C1_native':'Net deployment quality against source-aware full-catalog native CF'},
        'primary_intervals':'Two two-sided97.5% user-bootstrap confidence intervals (Bonferroni family coverage95%).',
        'supporting_contrasts':['C1_native-C0_native','B-A','(D-C)-(B-A)','D-C1_fixed_pool'],
        'practical_margin_absolute_ndcg':0.01,
        'uncertainty':'Bootstrap native users; repeated orders are not independent users. Interval details fixed by analysis protocol; subgroup/multiple-comparison findings exploratory unless specified separately.',
        'strata':'Natural target-prefix event length1-4 versus5+; no artificial history truncation for cohort selection.',
        'scope':'Processed positive-rating full-period 5-core Amazon23; target-only refers to user state, not joint training data.',
        'inputs':inputs,'audit_code_sha256':sha(ROOT/'scripts/audit_cross_domain_transfer_users_v1.py'),
        'builder_code_sha256':sha(__file__),'new_llm_calls':0}
    selection=[{k:q[k] for k in ('request_id','user_id','domain','source_domain','stratum','phase','target_timestamp')} for q in selected]
    smoke=[]
    for domain in DOMAINS:
        pool=sorted((q for q in selected if q['phase']=='confirm' and q['domain']==domain),
            key=lambda q:(digest([SEED,'smoke',q['user_id']]),q['user_id']))
        for stratum in ('1-4','5+'):
            match=next((q for q in pool if q['stratum']==stratum and q['request_id'] not in smoke),None)
            if match is None:
                match=next(q for q in pool if q['request_id'] not in smoke)
            smoke.append(match['request_id'])
    write_new(out/'protocol.json',protocol)
    write_new(out/'selection.json',{'requests':selection,'smoke_request_ids':smoke,
        'smoke_selection':'Fixed hash among confirmation users, one per domain x natural-history stratum when available; protocol gate only; no quality or coverage used. Completed smoke calls reused in full run.'})
    write_new(out/'user_availability_audit.json',availability)
    write_new(out/'PRE_SCORE_FREEZE.json',{'protocol_sha256':sha(out/'protocol.json'),
        'selection_sha256':sha(out/'selection.json'),'created_utc':datetime.now(timezone.utc).isoformat(),
        'confirmation_metrics_computed':False,'dev_metrics_computed':False})
    dev=[q for q in selected if q['phase']=='dev']
    dev_values={str(alpha):[] for alpha in ALPHAS}
    for q in dev:
        item_ids,a,b=full_scores(tool,q,catalog)
        for alpha in ALPHAS:
            scores=dict(zip(item_ids,a+alpha*b))
            metrics=target_metrics(ranking(item_ids,scores),q['target_id'])
            dev_values[str(alpha)].append({'request_id':q['request_id'],'user_id':q['user_id'],**metrics})
    means={str(alpha):float(np.mean([r['ndcg_at_10'] for r in dev_values[str(alpha)]])) for alpha in ALPHAS}
    alpha=max(ALPHAS,key=lambda x:(means[str(x)],-x))
    write_new(out/'dev_alpha_calibration.json',{'grid':list(ALPHAS),'selected_alpha':alpha,
        'mean_fullcatalog_ndcg_at_10':means,'per_user':dev_values,
        'confirm_users_used':0,'source_cf_abandoned_if_alpha_zero':alpha==0})
    # Every metadata lookup is independent of targets and ranking outcomes.
    needed=set(i for values in catalog.values() for i in values)
    needed.update(e['item_id'] for q in selected for e in q['history']+q['source_history'])
    items={}; metadata_hashes={}
    for domain in DOMAINS:
        path=Path(args.data)/domain/'item_meta.json'
        metadata_hashes[str(path.resolve())]=sha(path)
        metadata=read(path)
        for item,value in metadata.items():
            if item in needed:
                if item in items and items[item]['domain']!=domain:
                    raise ValueError('Item identity occurs in both domains')
                items[item]={k:value.get(k,'') for k in METADATA_CAPS}
                items[item]['domain']=domain
    if not needed<=set(items): raise ValueError('Missing metadata for observed/candidate item')
    rows=[]; native=[]; labels={}
    confirmation=[q for q in selected if q['phase']=='confirm']
    for q in confirmation:
        item_ids,a,b=full_scores(tool,q,catalog)
        score0=dict(zip(item_ids,a));score1=dict(zip(item_ids,a+alpha*b))
        order0=ranking(item_ids,score0);order1=ranking(item_ids,score1)
        candidates=order0[:50]
        if len(candidates)!=50: raise ValueError('Candidate count below frozen50')
        target_text,target_facts=factual_memory(q['history'],q['domain'],items,'Target')
        source_text,source_facts=factual_memory(q['source_history'],q['source_domain'],items,'Source')
        memories={'target':target_text,'source':source_text,'combined':target_text+'\n\n'+source_text}
        aliases={i:'C%02d'%(j+1) for j,i in enumerate(sorted(candidates,key=lambda i:(digest([SEED,'alias',q['user_id'],i]),i)))}
        row={k:q[k] for k in ('request_id','user_id','domain','source_domain','stratum','phase')}
        row.update(prediction_timestamp=q['target_timestamp'],
            request='Recommend 10 '+q['domain'].replace('_',' ').lower()+' items, ranked from most to least relevant.',
            candidates=candidates,candidate_aliases=aliases,
            candidate_orders={'cf':candidates,'shuffled':sorted(candidates,key=lambda i:(digest([SEED,'shuffle',q['user_id'],i]),i))},
            candidate_text={i:item_text(items[i]) for i in candidates},
            candidate_metadata={i:metadata_fields(items[i]) for i in candidates},
            tool_states={'target':{'ranking':candidates,'raw_scores':{i:float(score0[i]) for i in candidates}},
                'cross':{'ranking':ranking(candidates,score1),'raw_scores':{i:float(score1[i]) for i in candidates}}},
            memories=memories,history_facts=target_facts,source_history_facts=source_facts,
            history=q['history'],source_history=q['source_history'],
            history_count=len(q['history']),source_history_count=len(q['source_history']),
            history_sha256=digest(q['history']),source_history_sha256=digest(q['source_history']),
            candidate_sha256=digest(candidates),candidate_pool_sha256=digest(candidates),
            history_facts_sha256=digest(target_facts),source_history_facts_sha256=digest(source_facts),
            memory_sha256={k:digest(v) for k,v in memories.items()},
            alpha=alpha)
        if any(e['timestamp']>=q['target_timestamp'] or e['user_id']!=q['user_id'] for e in q['history']+q['source_history']):
            raise ValueError('History identity/strict-time invariant failed')
        if set(candidates)&{e['item_id'] for e in q['history']}:
            raise ValueError('Observed target-domain item leaked into candidate pool')
        row['fixture_sha256']=digest(row)
        rows.append(row)
        labels[q['request_id']]={'target_item_id':q['target_id'],'target_timestamp':q['target_timestamp'],'target_rating':q['target_rating']}
        native0=target_metrics(order0,q['target_id']);native1=target_metrics(order1,q['target_id'])
        native.append({'request_id':q['request_id'],'user_id':q['user_id'],'phase':q['phase'],'domain':q['domain'],
            'stratum':q['stratum'],'candidate_pool_contains_target':q['target_id'] in candidates,
            'target_item_id':q['target_id'],'target_rank_C0':native0['target_rank'],'target_rank_C1':native1['target_rank'],
            'C0_ndcg10':native0['ndcg_at_10'],'C1_ndcg10':native1['ndcg_at_10'],
            'C0_recall10':native0['recall_at_10'],'C1_recall10':native1['recall_at_10'],
            'full_catalog_size':len(item_ids),'C0':native0,'C1':native1,
            'fixed_pool_C0':target_metrics(candidates,q['target_id']),
            'fixed_pool_C1':target_metrics(row['tool_states']['cross']['ranking'],q['target_id']),
            'C0_top10':order0[:10],'C1_top10':order1[:10]})
    write_rows(out/'requests.jsonl',rows)
    write_rows(out/'backend_native.jsonl',native)
    write_new(out/'labels.json',labels)
    write_new(out/'manifest.json',{'schema':protocol['schema'],'status':'frozen_offline_fixture',
        'requests':len(rows),'users':len(rows),'phase_counts':{'confirm':len(rows)},
        'cohort_users':len(ids),'cohort_phase_counts':dict(Counter(q['phase'] for q in selected)),
        'domain_phase_strata':dict(Counter('|'.join((q['phase'],q['domain'],q['stratum'])) for q in selected)),
        'source_alpha':alpha,'source_cf_abandoned_if_alpha_zero':alpha==0,
        'metadata_input_sha256':metadata_hashes,'historical_user_overlap':0,
        'training_user_overlap':0,'candidate_pool_size':50,'target_injection':False,
        'target_coverage_selection':False,'reader_has_target_labels':False,
        'new_llm_calls':0,'elapsed_seconds':time.perf_counter()-start,
        'confirm_metrics_used_for_design':False})
    write_new(out/'DONE.json',{'status':'frozen_no_llm_calls',
        'output_sha256':{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}})
    print(json.dumps({'output':str(out),'population':counts,'selected_alpha':alpha,
        'requests':len(rows),'new_llm_calls':0},indent=2))


if __name__=='__main__': main()
