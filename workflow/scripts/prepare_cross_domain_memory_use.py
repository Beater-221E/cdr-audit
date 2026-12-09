#!/usr/bin/env python3
"""Freeze label-blind cohorts, fit domain-only CF, and materialize shared inputs."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from personal_rec.cf import fit_cf
from audit_cross_domain_transfer_users_v1 import DOMAINS, CUTOFF, digest, sha, historical_users, eligible_request

SEED = 'cross-domain-memory-use-v1-20261111'

def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')

def compact(value, limit):
    if isinstance(value, list): value = ' > '.join(map(str, value))
    return ' '.join(str(value or '').split())[:limit]

def item_text(meta):
    return 'Title: ' + compact(meta.get('title'),160) + '; Category: ' + compact(meta.get('categories'),100) + '; Brand: ' + compact(meta.get('brand'),60)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=ROOT.parent/'llm4rec-bias-Integrated/data/processed/amazon23')
    p.add_argument('--output',type=Path,default=ROOT/'runs/cross_domain_memory_use_v1')
    a=p.parse_args(); out=a.output
    if (out/'prepared/DONE.json').exists(): raise FileExistsError('Already prepared; never overwrite frozen inputs')
    protocol={
        'schema':SEED,'created_utc':datetime.now(timezone.utc).isoformat(),
        'question':'Does the incremental value of the same source-domain summary depend on its use by an LLM reader versus a fixed text/CF fusion?',
        'domains':list(DOMAINS),'cutoff':CUTOFF,'seed':SEED,
        'population':'Fresh native shared users; all previously prepared identities excluded. New CF excludes ALL shared users from training, including those outside the inherited v7 bank.',
        'eligibility':'One first eligible post-cutoff event per user, assigned domain by hash before eligibility. >=1 warm prior target event and source event, unseen warm target, singleton timestamp. No alternate-domain rescue.',
        'sample':{'development_per_domain':48,'confirmation_max_per_domain':500,'rule':'Fixed label-blind hash order, all remaining eligible users up to cap. No outcome-based sample-size changes; dev variance used only to disclose precision.'},
        'source':'Latest up to 6 source events strictly before target. Same capped metadata/date/rating bytes for raw reader, summary writer and raw encoder. No full-history statistics.',
        'target_information':'Full strict-before target history used only by frozen target-only CF; no raw target history exposed to either text route.',
        'candidate_protocol':'One positive plus 49 uniform-hash sampled warm unobserved target items, without replacement. Negative pool excludes all observed target-domain items (offline label construction). This estimates conditional ranking, not retrieval or end-to-end utility.',
        'candidate_display':'CF descending order, pseudorandom aliases independent of relevance; identical for every reader condition.',
        'methods':['C','L0','LF','LM','BF','BM','LD','BD'],
        'summary':{'model':'Qwen2.5-7B-Instruct','max_tokens':192,'max_words':120,'retries':0,'invalid_fallback':'original source text; report validity and valid-only sensitivity'},
        'reader':{'model':'Qwen2.5-7B-Instruct','max_tokens':256,'temperature':0,'retries':0,'invalid_fallback':'CF top10; strict-zero and common-valid sensitivity'},
        'encoder':{'model':'Qwen3-Embedding-4B-pinned','revision':'5cf2132abc99cad020ac570b19d031efec650f2b','input':'full source text or exact generated summary; candidate uses exact title/category/brand text also provided to reader','chunk_tokens':384,'pooling':'L2 normalize each last-token chunk embedding; token-count-weighted mean then L2 normalize; include every input token once, no truncation','instruction_prefix':None},
        'fusion':{'rule':'weighted reciprocal rank fusion, k=60; ties item_id ascending','attribution_lambda':0.5,'competitive_dev_grid':[0,0.25,0.5,0.75,1],'tuning':'separate F and M mean dev NDCG10; ties choose smaller lambda; freeze before confirmation scoring'},
        'donor':'Within phase and source domain, sort by source event count, source text length and user hash; adjacent pairs swap, final odd triple cycles. Same donor at both readers. Cluster inference by donor component.',
        'statistics':{'primary':'J=(LM-L0)-(BM-C)','secondary':'I=(LM-LF)-(BM-BF), plus raw/summary/donor and net-CF contrasts','metric':'NDCG@10 primary, HR@10 secondary','ci':0.95,'bootstrap':10000,'bootstrap_seed':20261111,'meaningful_delta':0.01,'unit':'native user; source-domain-stratified donor-component bootstrap','null_interpretation':'p>0.05 is not no effect; report upper bound versus 0.01','stopping':'Completion of fixed schedule; technical failure only, never outcome direction'},
        'limitations':['Two directions between related Amazon domains, one LLM, one encoder and one CF family.','Positive-only processed 5-core data and full-period metadata; no population-cold-start claim.','Sampled candidates do not quantify full-catalog retrieval.','Summary vs raw changes both compression and representation; no pure abstraction claim.'],
        'code_sha256':{str(Path(__file__).relative_to(ROOT)):sha(__file__)}
    }
    save(out/'protocol.json',protocol)
    used, history_files=historical_users([ROOT/'runs/cross_domain_transfer_v1/fixture/selection.json',ROOT/'runs/history_budget_v1/feasibility/selection.json'])
    raw={}; metas={}; hashes={}
    for d in DOMAINS:
        path=a.data/d/'interactions.jsonl'; hashes[str(path.resolve())]=sha(path)
        raw[d]=[json.loads(line) for line in path.open() if line.strip()]
        mp=a.data/d/'item_meta.json';hashes[str(mp.resolve())]=sha(mp);metas[d]=json.loads(mp.read_text())
        print('LOADED',d,len(raw[d]),flush=True)
    shared=set.intersection(*[{e['user_id'] for e in raw[d]} for d in DOMAINS])
    histories=defaultdict(dict); train={};warm={};pop={}
    for d in DOMAINS:
        train_d={}
        for e in raw[d]:
            event={k:e[k] for k in ('user_id','item_id','timestamp','rating')};event['domain']=d
            key=(e['item_id'],e['timestamp'])
            if e['user_id'] in shared:
                target=histories[e['user_id'],d]
            elif e['timestamp']<CUTOFF:
                key=(e['user_id'],*key);target=train_d
            else: continue
            if key not in target or float(e['rating'])>float(target[key]['rating']): target[key]=event
        train[d]=list(train_d.values());warm[d]={e['item_id'] for e in train[d]};pop[d]=Counter(e['item_id'] for e in train[d])
    del raw
    histories={k:sorted(v.values(),key=lambda e:(e['timestamp'],e['item_id'])) for k,v in histories.items()}
    selected={'development':[],'confirmation':[]};counts={}
    for d in DOMAINS:
        eligible=[]
        for u in sorted(shared-used):
            if DOMAINS[int(digest([SEED,'domain',u]),16)%2]!=d:continue
            q=eligible_request(u,d,histories,warm)
            if q: eligible.append(q)
        eligible.sort(key=lambda q:digest([SEED,'cohort',q['user_id']]))
        if len(eligible)<52:raise ValueError('Too few fresh users for a development and confirmation cohort: '+d)
        selected['development']+=eligible[:48];selected['confirmation']+=eligible[48:548]
        counts[d]={'eligible':len(eligible),'development':48,'confirmation':len(eligible[48:548])}
    save(out/'prepared/selection.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'counts':counts,'shared_users':len(shared),'prior_prepared_shared_users':len(shared&used),'historical_identity_files':history_files,'input_sha256':hashes,'phases':{k:[{'user_id':q['user_id'],'target_domain':q['domain'],'target_timestamp':q['target_timestamp']} for q in v] for k,v in selected.items()},'scores_used_for_selection':False})
    print('FROZEN_SELECTION',json.dumps(counts),flush=True)
    models={}
    for d in DOMAINS:
        model=fit_cf(train[d],dimensions=32,seed=2026);models[d]=model
        bp=out/'backend'/d;bp.mkdir(parents=True,exist_ok=True);model.save(bp/'cf.npz')
        save(bp/'manifest.json',{'training':model.training_info,'events_sha256':digest(train[d]),'evaluation_shared_users_excluded':len(shared),'domain_only':True,'checkpoint_sha256':sha(bp/'cf.npz')})
        print('TRAINED',d,model.training_info,flush=True)
    for phase, qs in selected.items():
        rows=[]
        for q in qs:
            u,d=q['user_id'],q['domain'];sd=q['source_domain'];model=models[d]
            source=[]
            for idx,e in enumerate(q['source_history'][-6:]):
                source.append({'fact_id':'F'+str(idx+1),'timestamp':e['timestamp'],'date':datetime.fromtimestamp(e['timestamp'],timezone.utc).strftime('%Y-%m-%d'),'rating':float(e['rating']),'item_id':e['item_id'],'text':item_text(metas[sd].get(e['item_id'],{}))})
            source_text='Source domain: '+sd+'\n'+'\n'.join(f"{e['fact_id']}: date={e['date']}; rating={e['rating']:g}/5; {e['text']}" for e in source)
            all_observed={e['item_id'] for e in histories[u,d]}
            negatives=sorted(warm[d]-all_observed,key=lambda item:digest([SEED,'negative',u,item]))[:49]
            if len(negatives)!=49:raise ValueError('Insufficient candidates')
            candidates=negatives+[q['target_id']]
            state=model.user_state(q['history'])
            scores={item:float(np.dot(state,model.embeddings[model.index[item]])) for item in candidates}
            ordered=sorted(candidates,key=lambda item:(-scores[item],item))
            alias_order=sorted(candidates,key=lambda item:digest([SEED,'alias',u,item]));aliases={item:f'X{i+1:03d}' for i,item in enumerate(alias_order)}
            pool=[{'alias':aliases[item],'item_id':item,'cf_score':scores[item],'cf_rank':i+1,'text':item_text(metas[d].get(item,{}))} for i,item in enumerate(ordered)]
            # Full-catalog coverage is a descriptive retrieval diagnostic only.
            seen={e['item_id'] for e in q['history']};valid=[item for item in model.item_ids if item not in seen]
            values=model.embeddings@state;natural=sorted(valid,key=lambda item:(-float(values[model.index[item]]),item))[:50]
            rows.append({'user_id':u,'request_id':'cdmu1-'+digest([SEED,u,d])[:20],'target_domain':d,'source_domain':sd,'target_item_id':q['target_id'],'target_timestamp':q['target_timestamp'],'source_text':source_text,'source_evidence':source,'candidates':pool,'cf_ranking':[aliases[item] for item in ordered[:10]],'metadata':{'target_history_count':len(q['history']),'source_history_count':len(q['source_history']),'selected_source_count':len(source),'source_text_sha256':digest(source_text),'natural_cf_top50_contains_target':q['target_id'] in natural,'target_history_sha256':digest(q['history'])}})
        save(out/'prepared'/f'{phase}.json',rows)
        print('PREPARED',phase,len(rows),flush=True)
    save(out/'prepared/DONE.json',{'created_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha(out/'protocol.json'),'files':{p.name:sha(p) for p in (out/'prepared').glob('*.json')},'counts':counts,'llm_calls':0})

if __name__=='__main__':main()
