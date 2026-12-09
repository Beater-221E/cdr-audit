#!/usr/bin/env python3
"""Post-scan fixed freshness controls; register before the additional scoring."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse
from datetime import datetime,timezone
from pathlib import Path
import sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.cf import RankingTool
from discover_backend_patterns import dump,read,sha,history_window,state,ranks,metric,summarize


def earliest(events):
    events=sorted(events,key=lambda e:(e['timestamp'],e['item_id']))
    if not events:return []
    boundary=events[min(2,len(events)-1)]['timestamp']
    return [e for e in events if e['timestamp']<=boundary]


def protocol():
    return dict(status='post_scan_hypotheses_registered_before_additional_scoring',
        registered_utc=datetime.now(timezone.utc).isoformat(),seed=20261106,bootstrap_draws=2000,
        cells=[dict(name=b+'_'+s,backend=b,module='freshness_control') for b in ['cf','content','sasrec'] for s in ['all','latest3','earliest3','stale1']],
        comparisons=[dict(left=b+'_latest3',right=b+'_'+s,module='freshness_control') for b in ['cf','content','sasrec'] for s in ['earliest3','stale1']],
        code_sha256=sha(__file__),scope='Same782 old development targets; no independent confirmation.',
        window_rules='Latest/earliest nominal3 retain boundary timestamp ties; stale1 drops newest timestamp group; original candidate exclusions unchanged.',
        extra_strata=['nonempty_known_stale1','matched_known_latest_earliest_count','disjoint_known_latest_earliest','matched_count_and_disjoint','history_at_least10'],
        interpretation='Matched known lengths align SASRec position lengths. SVD/content have no positions. All-history SASRec remains max_len50.',
        multiplicity='6 fixed comparisons x2pools x2metrics Holm; feature strata exploratory.',
        motivation='43-cell scan showed recent3/full near-equal point estimates but stale-state losses; not an equivalence claim.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['register','run'],required=True)
    p.add_argument('--source-scan',default='reports/discovery_v3/backend');p.add_argument('--output',default='reports/discovery_v3/backend/freshness_controls')
    p.add_argument('--device',default='cpu');p.add_argument('--sibling-src',default='../llm4rec-bias-Integrated/src');a=p.parse_args()
    out=Path(a.output);parent=Path(a.source_scan);out.mkdir(parents=True,exist_ok=True)
    if a.phase=='register':
        if (out/'registered_controls.json').exists():raise FileExistsError('Already registered.')
        pr=protocol();pr['source_metric_sha256']=sha(parent/'metric_tensor.npz');pr['source_manifest_sha256']=sha(parent/'manifest.json')
        dump(out/'registered_controls.json',pr);print('Registered12 cells and6 comparisons.',flush=True);return
    begin=time.perf_counter();pr=read(out/'registered_controls.json');assert sha(__file__)==pr['code_sha256']
    assert sha(parent/'metric_tensor.npz')==pr['source_metric_sha256']
    if (out/'manifest.json').exists():raise FileExistsError('Completed output exists.')
    src=Path('runs/study/prepared');qs=sorted([q for q in read(src/'requests_all.json') if q['setting']=='target_only'],key=lambda q:q['pair_id'])
    features=read(parent/'prequery_features.json');old=np.load(parent/'metric_tensor.npz');olds=np.load(parent/'sampled_candidate_scores.npz')
    oi={name:i for i,name in enumerate(old['conditions'].tolist())};cells=pr['cells'];ci={c['name']:i for i,c in enumerate(cells)}
    data=np.zeros((12,len(qs),2,4));sample=np.zeros((12,len(qs),50),dtype=np.float32)
    reused={'cf_all':'cf_recentall_rating','cf_latest3':'cf_recent3_rating','cf_stale1':'cf_stale1_timestamp_groups','content_all':'content_source_a0',
        'sasrec_all':'sasrec_target_only_recentall','sasrec_latest3':'sasrec_target_only_recent3','sasrec_stale1':'sasrec_stale1_timestamp_groups'}
    for name,source in reused.items():data[ci[name]]=old['metrics'][oi[source]];sample[ci[name]]=olds['scores'][oi[source]]
    tools={name:RankingTool.load(src/(name+'.npz')) for name in ['cf','content']};ids=tools['cf'].item_ids;index=tools['cf'].index;items=read(src/'items.json')
    domains={d:np.array([i for i,item in enumerate(ids) if items[item]['domain']==d]) for d in {q['target_domain'] for q in qs}}
    histories={'latest3':[history_window(q['history'],'3') for q in qs],'earliest3':[earliest(q['history']) for q in qs],
               'stale1':[history_window(q['history'],'all',1) for q in qs]}
    known={k:[[e['item_id'] for e in h if e['item_id'] in index] for h in hs] for k,hs in histories.items()}
    subsets={'nonempty_known_stale1':np.array([bool(x) for x in known['stale1']]),
        'matched_known_latest_earliest_count':np.array([len(x)==len(y) for x,y in zip(known['latest3'],known['earliest3'])]),
        'disjoint_known_latest_earliest':np.array([bool(x) and bool(y) and not set(x)&set(y) for x,y in zip(known['latest3'],known['earliest3'])]),
        'history_at_least10':np.array([len(q['history'])>=10 for q in qs])}
    subsets['matched_count_and_disjoint']=subsets['matched_known_latest_earliest_count']&subsets['disjoint_known_latest_earliest']
    dump(out/'prequery_state_lengths.json',[dict(pair_id=q['pair_id'],history_length=len(q['history']),**{k+'_known_count':len(v[i]) for k,v in known.items()}) for i,q in enumerate(qs)])
    run_inference(a,out,pr,cells,ci,qs,features,tools,ids,index,domains,histories,known,subsets,data,sample,begin)


def run_inference(a,out,pr,cells,ci,qs,features,tools,ids,index,domains,histories,known,subsets,data,sample,begin):
    import torch
    sys.path.insert(0,str(Path(a.sibling_src).resolve()))
    from llm4rec.cf.sasrec import SASRec,encode_sequences
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    saved=torch.load('runs/mechanism_v2/backend/checkpoint.pt',map_location='cpu',weights_only=True)
    model=SASRec(len(ids),**saved['config']).to(a.device);model.load_state_dict(saved['state_dict']);model.eval();sas=[]
    with torch.no_grad():
        for start in range(0,len(qs),256):
            seq,length=encode_sequences(known['earliest3'][start:start+256],{item:i+1 for i,item in enumerate(ids)},max_len=50,device=a.device)
            values=model.forward_eval(seq,length)[:,1:].cpu().numpy();values[length.cpu().numpy()==0]=0.;sas.append(values)
    sas=np.concatenate(sas);del model
    if str(a.device).startswith('cuda'):torch.cuda.empty_cache()
    raw=[]
    for qi,q in enumerate(qs):
        seen={index[e['item_id']] for e in q['history'] if e['item_id'] in index}
        pools=[np.array([index[i] for i in q['candidates']]),np.array([i for i in domains[q['target_domain']] if i not in seen])]
        for name in ['cf_earliest3','content_earliest3','content_latest3','content_stale1','sasrec_earliest3']:
            backend,which=name.split('_',1)
            values=sas[qi] if backend=='sasrec' else tools[backend].embeddings@state(tools[backend],histories[which][qi],'rating')
            for pool,indices in enumerate(pools):
                order,rr=ranks(values,indices);rank=int(rr[index[q['target_id']]]);assert rank>0
                data[ci[name],qi,pool]=metric(rank)
                if pool==0:sample[ci[name],qi]=values[indices]
                raw.append(dict(condition=name,pair_id=q['pair_id'],pool=['sampled50','full_catalog'][pool],target_rank=rank,top20=[ids[i] for i in order[:20]]))
    np.savez_compressed(out/'metric_tensor.npz',conditions=np.array(list(ci)),pair_ids=np.array([q['pair_id'] for q in qs]),metrics=data)
    np.savez_compressed(out/'sampled_candidate_scores.npz',conditions=np.array(list(ci)),pair_ids=np.array([q['pair_id'] for q in qs]),candidate_ids=np.array([q['candidates'] for q in qs]),scores=sample)
    dump(out/'new_ranks.json',raw)
    summary,contrasts,family=summarize(data,qs,features,cells,pr,out)
    extra=[];rng=np.random.default_rng(pr['seed'])
    for group,mask in subsets.items():
        use=np.flatnonzero(mask);users=sorted({qs[i]['user_id'] for i in use});ui={u:i for i,u in enumerate(users)}
        cnt=np.zeros(len(users));sums=np.zeros((len(users),12,2,4))
        for qi in use:
            u=ui[qs[qi]['user_id']];cnt[u]+=1;sums[u]+=data[:,qi]
        weights=rng.multinomial(len(users),np.full(len(users),1/len(users)),size=2000)
        boot=((weights@sums.reshape(len(users),-1))/(weights@cnt)[:,None]).reshape(2000,12,2,4);means=sums.sum(0)/cnt.sum()
        for con in pr['comparisons']:
            l,r=ci[con['left']],ci[con['right']]
            for pool in range(2):
                row=dict(group=group,targets=len(use),users=len(users),pool=['sampled50','full_catalog'][pool],**con)
                for j,m in enumerate(['ndcg_at_10','recall_at_10']):
                    row[m+'_delta']=float(means[l,pool,j]-means[r,pool,j]);row[m+'_ci95']=np.quantile(boot[:,l,pool,j]-boot[:,r,pool,j],[.025,.975]).tolist()
                extra.append(row)
    dump(out/'extra_feature_contrasts.json',extra)
    manifest=dict(status='completed_post_scan_development_followup',seconds=time.perf_counter()-begin,cells=12,comparisons=6,holm_family=family,
        targets=len(qs),new_scored_cells=5,reused_cells=7,registered_sha256=sha(out/'registered_controls.json'),code_sha256=sha(__file__),
        subgroups={k:int(v.sum()) for k,v in subsets.items()},known_state_counts={k:dict(mean=float(np.mean([len(x) for x in v])),empty=sum(not x for x in v)) for k,v in known.items()},
        llm_calls=0,training_performed=False,limitations=['Post-scan hypotheses on782 old development targets, not confirmation.',
            'Equal known counts align sequence position lengths but not semantics. Original candidate exclusions remain fixed.',
            'Next review includes low ratings; undated metadata and full-period5-core inherited.'])
    dump(out/'manifest.json',manifest);(out/'DONE').write_text('complete\n');print(manifest,flush=True)


if __name__=='__main__':main()

