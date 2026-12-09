#!/usr/bin/env python3
"""Replace only scores on the original SVD20 shortlist/order/aliases."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.run import digest,dump,item_text
from personal_rec.metrics import ranking_metrics


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--original',default='runs/attribution_v1/prepared')
    p.add_argument('--backend',default='runs/mechanism_v2/backend')
    p.add_argument('--facts',default='runs/mechanism_v2/prepared_e3/selection.json')
    p.add_argument('--output',default='runs/mechanism_v2/backend_interface/prepared')
    p.add_argument('--tokenizer',default='data/models/Qwen2.5-3B-Instruct')
    a=p.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    count=lambda text:len(tok.encode(text,add_special_tokens=False))
    old=Path(a.original);backend=Path(a.backend);out=Path(a.output)
    if (out/'manifest.json').exists():raise FileExistsError('Choose a new output.')
    out.mkdir(parents=True,exist_ok=True)
    original=json.loads((old/'cases.json').read_text())
    oldcases={(c['request_id'],c['method']):c for c in original}
    requests=json.loads((old/'requests.json').read_text())
    facts={r['request_id']:r for r in json.loads(Path(a.facts).read_text())}
    scores={r['request_id']:r for r in json.loads((backend/'scores_llm64.json').read_text())}
    items=json.loads(Path('runs/study/prepared/items.json').read_text())
    cases=[];direct=[]
    for q in requests:
        base=oldcases[(q['id'],'cf_minmax_correct')]
        score=scores[q['id']]['scores_by_item']
        assert set(score)==set(q['candidates'])
        shown=base['visible_ids'];values=[score[i] for i in shown]
        low,high=min(values),max(values)
        visible=[]
        for r in base['visible_scores']:
            value=score[r['item_id']];normalized=(value-low)/(high-low) if high>low else 0.
            visible.append(dict(r,original_svd_score=r['score'],score=value,normalized_score=normalized,
                                display_score=f'{normalized:.6f}'))
        payload='\n'.join(r['alias']+' | score='+r['display_score']+' | '+item_text(items[r['item_id']]) for r in visible)
        for memory in ['none','correct','retrieved_facts128']:
            c=copy.deepcopy(oldcases[(q['id'],'cf_minmax_none' if memory=='none' else 'cf_minmax_correct')])
            text='' if memory=='none' else base['memory_text'] if memory=='correct' else facts[q['id']]['variants'][memory]
            c.update(method='cf_sasrec_minmax_'+memory,experiment='backend_score_interface',
                order='cf',scores='sasrec_minmax',memory=memory,score_backend='sasrec',
                display_order_backend='svd',visible_scores=copy.deepcopy(visible),
                memory_text=text,memory_payload_tokens=count(text),candidate_payload_tokens=count(payload))
            c['messages'][1]['content']=q['request']+'\nPersonal memory:\n'+(text or 'None supplied.')+'\nCandidates:\n'+payload
            if memory=='retrieved_facts128':
                c.update(memory_origin_request_id=q['id'],memory_call_ids=[],
                    selected_event_indices=facts[q['id']]['selected_event_indices'][memory],
                    memory_source='label-blind candidate-related event retrieval, exact frozen E3 variant',
                    fact_selection_seconds_shared_all_variants=facts[q['id']]['selection_seconds'])
                for stage in ['build','update']:
                    for direction in ['input','output']:c[f'memory_{stage}_{direction}']=0
            # All non-score content is held fixed against the corresponding SVD condition.
            assert c['visible_ids']==base['visible_ids'] and c['allowed_aliases']==base['allowed_aliases']
            assert c['alias_to_item']==base['alias_to_item']
            assert c['messages'][0]==base['messages'][0]
            c['prompt_messages_sha256']=digest(c['messages'])
            cases.append(c)
        for name,order in [('cf_direct',shown),('sasrec_direct_on_cf20',sorted(shown,key=lambda item:(-score[item],item)))]:
            ranking=order[:10]
            direct.append(dict(request_id=q['id'],pair_id=q['pair_id'],user_id=q['user_id'],
                target_id=q['target_id'],target_domain=q['target_domain'],
                history_bin=base['history_bin'],target_history_length=q['target_history_length'],
                method=name,ranking=ranking,visible_ids=shown,input_tokens=0,output_tokens=0,total_tokens=0,
                **ranking_metrics(ranking,q['target_id'],10)))
    dump(out/'cases.json',cases);dump(out/'requests.json',requests);dump(out/'direct_results.json',direct)
    manifest=dict(protocol='mechanism-v2-backend-score-interface',status='prepared_development',
        scope='64 old development users, fixed original SVD20 candidates/order/aliases; only displayed scores changed to SASRec. No backend-specific shortlist.',
        requests=len(requests),cases=len(cases),methods=sorted({c['method'] for c in cases}),
        source_original=a.original,source_backend=a.backend,source_facts=a.facts,
        cases_sha256=digest(cases),original_cases_sha256=digest(original),
        source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            [Path(a.facts),backend/'scores_llm64.json',backend/'checkpoint.pt',old/'cases.json']},
        score_transform='minmax only over unchanged20; six decimals; constant scores => zero',
        memory_cost_policy='Original summary costs retained; existing summary reused; factual retrieval has zero LLM write/update calls, CPU retrieval cost separately recorded.',
        limitations=['SASRec was stronger on613 development targets, not established stronger on this64-user subset.',
            'Order still conveys SVD preference and can conflict with SASRec score, deliberately isolating the score channel.',
            'Sampled candidate pools inject target; results are not end-to-end catalog retrieval.',
            'Original summary is shorter than128-token fact cap; this is not equal memory-length attribution.'],
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dump(out/'manifest.json',manifest)
    print(json.dumps({'prepared_cases':len(cases),'requests':len(requests),'max_memory_tokens':max(c['memory_payload_tokens'] for c in cases)},indent=2))


if __name__=='__main__':main()
