#!/usr/bin/env python3
"""Create label-free v8 dense/content and strictly budgeted memory baselines."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import numpy as np
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from evidence_complement_baselines import rank_scores,rrf_fusion,unit_rows
from prepare_evidence_coverage_text import count_tokens

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');os.replace(t,p)

def visible_vectors(occurrence,embedding_index,vectors):
    """Text-key joins retain distinct clipped variants; no missing history allowed."""
    keys=[e['text_key'] for e in occurrence['events']]
    candidatekeys=[occurrence['candidate_text_keys'][i] for i in occurrence['candidate_ids']]
    if any(k not in embedding_index for k in keys+candidatekeys):raise ValueError('Missing visible embedding')
    return vectors[[embedding_index[k] for k in keys]],vectors[[embedding_index[k] for k in candidatekeys]]

def dense_content_scores(history,event_vectors,candidate_vectors,candidates,query_timestamp,exclude=()):
    if len(history)!=len(event_vectors) or len(candidates)!=len(candidate_vectors):raise ValueError('Missing embedding rows')
    if len(set(candidates))!=len(candidates):raise ValueError('Duplicate candidates')
    for e in history:
        if e['timestamp']>=query_timestamp:raise ValueError('Non-past history')
        if not np.isfinite(e['rating']) or not 0<=e['rating']<=5:raise ValueError('Invalid rating')
    excluded=set(exclude);weights=np.array([e['rating']/5 if e['item_id'] not in excluded else 0. for e in history])
    centroid=weights@event_vectors
    norm=np.linalg.norm(centroid)
    if norm:centroid/=norm
    result=candidate_vectors@centroid
    if not np.isfinite(result).all():raise ValueError('Nonfinite content score')
    return dict(zip(candidates,map(float,result)))

def memory_assets(case,occurrence,event_vectors,candidate_vectors,tokenizer,budget=192):
    history=case['history'];events=occurrence['events'];groups={}
    for i,e in enumerate(history):groups.setdefault(e['item_id'],[]).append(i)
    if len(events)!=len(history):raise ValueError('Occurrence/history mismatch')
    for i,(e,o) in enumerate(zip(history,events)):
        if o['history_event_index']!=i or o['item_id']!=e['item_id']:raise ValueError('Event order mismatch')
    ids=sorted(groups);gv=unit_rows(np.array([event_vectors[groups[i]].mean(axis=0) for i in ids]))
    gindex={item:i for i,item in enumerate(ids)}
    relevance=dict(zip(ids,map(float,np.clip((gv@candidate_vectors.T).max(axis=1),0.,1.))))
    latest={i:max(history[j]['timestamp'] for j in groups[i]) for i in ids}
    oov={e['item_id'] for e in case['natural_oov_history']};omitted=oov|set(case['blocks']['B'])
    def rendered(selected):
        wanted=set(selected);indices=[i for i,e in enumerate(history) if e['item_id'] in wanted]
        return '\n'.join(events[i]['line'] for i in indices),indices
    def choose(name):
        eligible=[i for i in ids if name!='oov' or i in oov]
        if name=='warm':eligible=[i for i in ids if i not in oov]
        remaining=set(eligible);selected=[];skipped=[];selection_order=[]
        while remaining:
            def priority(item):
                if name=='recent':return (-latest[item],item)
                if name=='coverage_relevance':return (int(item not in omitted),-relevance[item],-latest[item],item)
                if name=='mmr':
                    redundancy=max([0.]+[float(gv[gindex[item]]@gv[gindex[j]]) for j in selected])
                    return (-.5*relevance[item]+.5*redundancy,-latest[item],item)
                return (-relevance[item],-latest[item],item)
            item=min(remaining,key=priority);remaining.remove(item);selection_order.append(item)
            text,_=rendered(selected+[item]);cost=count_tokens(tokenizer,text)
            if cost<=budget:selected.append(item)
            else:skipped.append({'item_id':item,'attempted_reference_tokens':cost,'group_event_count':len(groups[item])})
        text,indices=rendered(selected);n=count_tokens(tokenizer,text)
        if n>budget:raise AssertionError('Budget overflow')
        return {'text':text,'text_sha256':digest(text),'reference_tokens':n,'reference_token_budget':budget,
            'item_ids':selected,'history_event_indices':indices,'event_provenance':[dict(events[i]['provenance'],history_event_index=i,
                visible_metadata_sha256=events[i]['text_key']) for i in indices],
            'selector':name,'selection_order':selection_order,'skipped_groups':skipped,'empty':not bool(selected),
            'eligible_item_count':len(eligible),'selected_event_count':len(indices),'selected_item_count':len(selected),
            'selected_omitted_TA_count':sum(i in omitted for i in selected),'selected_oov_count':sum(i in oov for i in selected),
            'complete_selected_groups':all(sum(history[j]['item_id']==i for j in indices)==len(groups[i]) for i in selected)}
    return {name:choose(name) for name in ('recent','relevance','mmr','coverage_relevance','oov','warm')}

def make_row(case,occurrence,index,vectors,tokenizer,budget):
    start=time.perf_counter();history=case['history'];candidates=case['candidate_ids']
    if candidates!=occurrence['candidate_ids']:raise ValueError('Candidate mismatch')
    ev,cv=visible_vectors(occurrence,index,vectors)
    content={state:dense_content_scores(history,ev,cv,candidates,case['query_timestamp'],exclude) for state,exclude in
             [('full',()),('TA',case['blocks']['B']),('TB',case['blocks']['A'])]}
    scoremaps={f'content_{state}':s for state,s in content.items()}
    for state in ('full','TA','TB'):
        cf=dict(zip(candidates,case['scores'][state]['raw']))
        scoremaps[f'cf_{state}']=cf
        scoremaps[f'cf_content_{state}']=rrf_fusion([cf,content['full']],k=60.)
        scoremaps[f'cf_content_{state}_same_state']=rrf_fusion([cf,content[state]],k=60.)
    memories=memory_assets(case,occurrence,ev,cv,tokenizer,budget)
    return {'request_id':case['request_id'],'phase':case['phase'],'domain':case['domain'],'user_id':case['user_id'],
        'candidate_ids':candidates,'memories':memories,'direct_rankings':{k:rank_scores(v) for k,v in scoremaps.items()},
        'direct_scores':{k:[v[i] for i in candidates] for k,v in scoremaps.items()},
        'history_events':len(history),'history_embedding_coverage':len(ev),'candidate_embedding_coverage':len(cv),
        'query_compute_seconds':time.perf_counter()-start,'llm_calls':0,'natural_oov_eligible':case['natural_oov_eligible']}

def main():
    p=argparse.ArgumentParser();p.add_argument('--dense',default=str(ROOT/'runs/evidence_complement_v8/matched_dense'))
    p.add_argument('--output',default=str(ROOT/'runs/evidence_complement_v8/baseline_assets'))
    p.add_argument('--budget',type=int,default=192);a=p.parse_args();dense,out=Path(a.dense),Path(a.output)
    if a.budget!=192:raise ValueError('Only prospectively agreed 192 reference-token budget supported')
    done=read(dense/'DONE.json')
    for name,key in [('texts.json','texts_sha256'),('occurrences.json','occurrences_sha256'),('embeddings.npy','array_sha256')]:
        if sha(dense/name)!=done[key]:raise ValueError('Frozen dense asset changed')
    files=[ROOT/'runs/evidence_complement_v8/prepared'/n for n in ('development.json','confirmation_reserve.json')]
    codes=[Path(__file__),ROOT/'scripts/evidence_complement_baselines.py',ROOT/'scripts/prepare_evidence_complement_dense.py']
    signature={'inputs':{str(p.relative_to(ROOT)):sha(p) for p in files+[dense/'DONE.json']},
        'code':{str(p.relative_to(ROOT)):sha(p) for p in codes},'reference_budget':a.budget,
        'mmr_relevance_weight':.5,'rrf_k':60.,'coverage_priority':'TA omitted B groups or true OOV first; relevance within tiers; fill covered',
        'relevance':'max nonnegative cosine of group-mean visible metadata to entire unlabeled candidate pool',
        'group_budget':'Strict cap; skip entire nonfitting group, continue; no event drop within selected group; empty allowed',
        'fusion':'Equal RRF; full content available to all cf_content_STATE. _same_state suffix removes omitted block from content too.'}
    if (out/'DONE.json').exists():
        old=read(out/'manifest.json')
        if old['signature']!=signature:raise ValueError('Frozen baseline code/input signature changed; use new version')
        for f,h in read(out/'DONE.json')['output_sha256'].items():
            if sha(out/f)!=h:raise ValueError('Frozen baseline output changed')
        print('verified_existing_baseline_assets');return
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(ROOT/'data/models/Qwen2.5-7B-Instruct',local_files_only=True)
    texts=read(dense/'texts.json');index={r['key']:i for i,r in enumerate(texts)}
    vectors=np.load(dense/'embeddings.npy',mmap_mode='r');occ={r['request_id']:r for r in read(dense/'occurrences.json')}
    outputnames=[];summary={};start=time.monotonic()
    for path in files:
        cases=read(path);rows=[make_row(c,occ[c['request_id']],index,vectors,tok,a.budget) for c in cases]
        name=path.name;write(out/name,rows);outputnames.append(name)
        stats={'users':len(rows),'natural_oov_users':sum(r['natural_oov_eligible'] for r in rows),
            'history_events':sum(r['history_events'] for r in rows),'candidate_instances':sum(len(r['candidate_ids']) for r in rows),
            'selectors':{},'query_compute_seconds':sum(r['query_compute_seconds'] for r in rows),'labels_read':False}
        for method in rows[0]['memories']:
            memories=[r['memories'][method] for r in rows]
            stats['selectors'][method]={'empty':sum(m['empty'] for m in memories),'mean_reference_tokens':float(np.mean([m['reference_tokens'] for m in memories])),
                'max_reference_tokens':max(m['reference_tokens'] for m in memories),'selected_events':sum(m['selected_event_count'] for m in memories),
                'complete_selected_groups':all(m['complete_selected_groups'] for m in memories),'budget_violations':sum(m['reference_tokens']>a.budget for m in memories),
                'omitted_TA_selected_groups':sum(m['selected_omitted_TA_count'] for m in memories),'oov_selected_groups':sum(m['selected_oov_count'] for m in memories)}
        summary[path.stem]=stats
    manifest={'schema':'v8-baseline-assets-1','created_utc':datetime.now(timezone.utc).isoformat(),'signature':signature,
        'encoder_id':done['encoder_id'],'encoder_revision':done['encoder_revision'],'dense_done_sha256':sha(dense/'DONE.json'),
        'reference_tokenizer':'Qwen2.5-7B-Instruct local tokenizer; not GLM provider tokens',
        'embedding_build_seconds_sum':done['shard_compute_seconds_sum'],'elapsed_seconds':time.monotonic()-start,
        'summary':summary,'labels_read':False,'api_calls':0,'quality_metrics_computed':False}
    write(out/'manifest.json',manifest);outputnames.append('manifest.json')
    write(out/'DONE.json',{'status':'complete','output_sha256':{n:sha(out/n) for n in outputnames},'created_utc':datetime.now(timezone.utc).isoformat()})
    print(json.dumps({'status':'complete','summary':summary}),flush=True)
if __name__=='__main__':main()
