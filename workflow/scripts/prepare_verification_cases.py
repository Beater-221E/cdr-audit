#!/usr/bin/env python3
"""Freeze the candidate-text alignment x order/score-source factorial."""
import argparse, hashlib, json, random, sys
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.run import dump,digest,item_text
from personal_rec.cf import RankingTool,fit_content
from personal_rec.metrics import ranking_metrics,history_bin
from scripts.run_attribution import SYSTEM

def read(p): return json.loads(Path(p).read_text())
def main():
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser();p.add_argument('--prepared',default='runs/verification_v5/prepared');p.add_argument('--backend',default='runs/verification_v5/backend');p.add_argument('--output',default='runs/verification_v5/llm/prepared');a=p.parse_args()
    root=Path(a.prepared); backend=Path(a.backend); out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():raise FileExistsError('Frozen cases already exist')
    assert (root/'DONE.json').exists() and (backend/'DONE').exists()
    requests=read(root/'requests.json');items=read(root/'items.json');scores={r['request_id']:r for r in read(backend/'scores.json')}
    tok=AutoTokenizer.from_pretrained('data/models/Qwen2.5-7B-Instruct',local_files_only=True)
    count=lambda s:len(tok.encode(s,add_special_tokens=False))
    cf=RankingTool.load(backend/'cf.npz'); content=fit_content(cf.item_ids,items,64,2026);content.save(out/'content.npz')
    pop=Counter(e['item_id'] for e in read(root/'train_events.json'))
    cases=[];direct=[];audit=[]
    for qi,q in enumerate(requests):
        s=scores[q['id']]; maps={'A':s['cf_scores_by_item'],'B':s['sasrec_scores_by_item']}
        assert set(maps['A'])==set(maps['B'])==set(q['candidates'])
        ranks={k:sorted(q['candidates'],key=lambda i:(-v[i],i)) for k,v in maps.items()}; shown=ranks['A'][:20]
        aliases_ids=sorted(q['candidates']);random.Random(int(digest([q['id'],'aliases-v5'])[:16],16)).shuffle(aliases_ids)
        aliases={i:f'C{j+1:02d}' for j,i in enumerate(aliases_ids)}
        orders={k:sorted(shown,key=lambda i:(-v[i],i)) for k,v in maps.items()}
        normalized={}
        for k,m in maps.items():
            low=min(m[i] for i in shown); high=max(m[i] for i in shown)
            normalized[k]={i:(float(m[i])-low)/(high-low) if high>low else 0. for i in shown}
        rank_maps={k:{i:j+1 for j,i in enumerate(v)} for k,v in orders.items()}
        texts={i:item_text(items[i]) for i in shown}; permutations={}
        for seed in (1701,1702,1703):
            seq=sorted(shown);random.Random(int(digest([q['id'],'metadata-derangement',seed])[:16],16)).shuffle(seq)
            permutations[f'permuted_{seed}']={i:seq[(j+1)%20] for j,i in enumerate(seq)}
        base={k:q[k] for k in ('pair_id','user_id','target_domain','target_id','target_timestamp','target_history_length','source_history_length')}
        base.update(request_id=q['id'],request_index=qi,setting='target_only',history_bin=history_bin(len(q['history'])),history_sha256=digest(q['history']),candidates_sha256=digest(q['candidates']),target_visible=q['target_id'] in shown)
        direct_rankings={'cf_full50':ranks['A'],'sasrec_full50':ranks['B'],'cf_visible20':orders['A'],'sasrec_visible20':orders['B'],
          'rrf60_visible20':sorted(shown,key=lambda i:(-(1/(60+rank_maps['A'][i])+1/(60+rank_maps['B'][i])),i)),
          'mean_minmax_visible20':sorted(shown,key=lambda i:(-(normalized['A'][i]+normalized['B'][i])/2,i)),
          'mean_rank_visible20':sorted(shown,key=lambda i:((rank_maps['A'][i]+rank_maps['B'][i])/2,i)),
          'popularity_visible20':sorted(shown,key=lambda i:(-pop[i],i)),
          'content_visible20':[r['item_id'] for r in content.rank_candidates(q['history'],shown)],
          'content_full50':[r['item_id'] for r in content.rank_candidates(q['history'],q['candidates'])]}
        for name,ranking in direct_rankings.items():
            direct.append(dict(base,method=name,ranking=ranking[:10],input_tokens=0,output_tokens=0,total_tokens=0,**ranking_metrics(ranking[:10],q['target_id'],10)))
        counts={};changed={m:sum(texts[i]!=texts[j] for i,j in perm.items()) for m,perm in permutations.items()}
        for pair in ('AA','AB','BA','BB'):
            visible=[dict(item_id=i,alias=aliases[i],score=float(maps[pair[1]][i]),normalized_score=normalized[pair[1]][i],display_score=f'{normalized[pair[1]][i]:.6f}') for i in orders[pair[0]]]
            for mode in ('aligned','permuted_1701','permuted_1702','permuted_1703'):
                mapping={i:i for i in shown} if mode=='aligned' else permutations[mode]
                payload=''.join(r['alias']+' | score='+r['display_score']+' | '+texts[mapping[r['item_id']]]+'\n' for r in visible)
                messages=[{'role':'system','content':SYSTEM},{'role':'user','content':q['request']+'\nPersonal memory:\nNone supplied.\nCandidates:\n'+payload}]
                n=count(tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True));counts[pair+'_'+mode]=n
                assert n+61<=2400,(q['id'],pair,mode,n)
                c=dict(base,method=f'v5_{pair}_{mode}',experiment='V5',order_source=pair[0],score_source=pair[1],metadata_mode=mode,metadata_item_mapping=mapping,
                  messages=messages,visible_ids=orders[pair[0]],visible_scores=visible,allowed_aliases=[aliases[i] for i in orders[pair[0]]],alias_to_item={aliases[i]:i for i in shown},
                  memory='none',memory_text='',memory_payload_tokens=0,memory_origin_request_id=None,memory_call_ids=[],memory_build_input=0,memory_build_output=0,memory_update_input=0,memory_update_output=0,
                  candidate_payload_tokens=count(payload),prepared_input_tokens=n,prompt_messages_sha256=digest(messages))
                cases.append(c)
        rho=1-6*sum((rank_maps['A'][i]-rank_maps['B'][i])**2 for i in shown)/(20*(20**2-1))
        audit.append(dict(request_id=q['id'],target_visible=q['target_id'] in shown,rank_spearman_A_B=rho,identical_orders=orders['A']==orders['B'],duplicate_texts=20-len(set(texts.values())),actual_changed_texts=changed,prompt_tokens=counts,permutation_token_deltas={pair+'_'+m:counts[pair+'_'+m]-counts[pair+'_aligned'] for pair in ('AA','AB','BA','BB') for m in permutations}))
        if (qi+1)%100==0:print('Prepared',qi+1,'users',flush=True)
    assert len(cases)==len(requests)*16 and len({(c['request_id'],c['method']) for c in cases})==len(cases)
    dump(out/'cases.json',cases);dump(out/'requests.json',requests);dump(out/'direct_results.json',direct);dump(out/'audit.json',audit)
    manifest=dict(protocol='verification-v5',scope='Independent new Amazon23 cohort, sampled50 CFtop20 controlled candidate metadata intervention; no personal text memory',requests=len(requests),cases=len(cases),conditions_per_reader=16,permutation_seeds=[1701,1702,1703],primary_tests=read(root/'protocol.json')['primary_tests'],cases_sha256=digest(cases),source_requests_sha256=digest(requests),backend_manifest_sha256=digest(read(backend/'manifest.json')),visible_targets=sum(r['target_visible'] for r in audit),token_delta_counts=dict(Counter(v for r in audit for v in r['permutation_token_deltas'].values())),changed_text_counts=dict(Counter(v for r in audit for v in r['actual_changed_texts'].values())),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump(out/'manifest.json',manifest);dump(out/'DONE.json',{'cases':len(cases),'manifest_sha256':digest(manifest)});print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__':main()
