#!/usr/bin/env python3
"""Complete the post-discovery order-source x score-source 2x2 design."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.run import digest,dump
from personal_rec.constrained import UniqueRankingGrammar


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--original',default='runs/attribution_v1/prepared')
    p.add_argument('--order-source',default='runs/mechanism_v2/backend_followup/prepared')
    p.add_argument('--output',default='runs/mechanism_v2/provenance_cross/prepared')
    p.add_argument('--tokenizer',default='data/models/Qwen2.5-3B-Instruct')
    a=p.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    count=lambda text:len(tok.encode(text,add_special_tokens=False))
    load=lambda path:json.loads(Path(path).read_text())
    original,order_source,out=map(Path,[a.original,a.order_source,a.output])
    if (out/'manifest.json').exists():raise FileExistsError('Preserve frozen prepared artifacts')
    out.mkdir(parents=True,exist_ok=True)
    originals=load(original/'cases.json')
    ordering=load(order_source/'cases.json')
    bases={c['request_id']:c for c in originals if c['method']=='cf_minmax_none'}
    orders={c['request_id']:c for c in ordering if c['method']=='sasrec_sasrec_minmax_none'}
    requests=load(original/'requests.json')
    assert len(bases)==len(orders)==len(requests)==64
    checks=0
    def check(value,context):
        nonlocal checks
        checks+=1
        if not value:raise AssertionError(context)
    cases=[]
    for q in requests:
        b=bases[q['id']];order=orders[q['id']]
        shown=order['visible_ids']
        check(len(shown)==20 and set(shown)==set(b['visible_ids']),'fixed candidate membership')
        check(order['alias_to_item']==b['alias_to_item'],'fixed alias assignment')
        source_scores={s['item_id']:s for s in order['visible_scores']}
        check(shown==sorted(shown,key=lambda item:(-source_scores[item]['score'],item)),'SASRec raw-score order')
        text=b['messages'][1]['content']
        request=text.split('\nPersonal memory:\n',1)[0]
        payload=text.split('\nCandidates:\n',1)[1]
        lines=payload.splitlines()
        by_alias={line.split(' | ',1)[0]:line for line in lines}
        aliases={item:alias for alias,item in b['alias_to_item'].items()}
        svd_scores={s['item_id']:s for s in b['visible_scores']}
        new_payload='\n'.join(by_alias[aliases[item]] for item in shown)
        c=deepcopy(b)
        c.update(method='sasrec_cf_minmax_none',experiment='post_discovery_provenance_factorial_completion',
            order='sasrec',score_backend='svd',display_order_backend='sasrec',
            visible_ids=list(shown),allowed_aliases=[aliases[item] for item in shown],
            visible_scores=[deepcopy(svd_scores[item]) for item in shown],
            candidate_payload_tokens=count(new_payload))
        c['messages'][1]['content']=request+'\nPersonal memory:\nNone supplied.\nCandidates:\n'+new_payload
        c['prompt_messages_sha256']=digest(c['messages'])
        for key in ['target_id','target_timestamp','history_sha256','candidates_sha256',
                    'alias_to_item','target_visible','scores','memory','memory_text',
                    'memory_origin_request_id','memory_payload_tokens','memory_call_ids']:
            check(c[key]==b[key],'fixed field '+key)
        check(c['messages'][0]==b['messages'][0],'fixed system')
        check(sorted(new_payload.splitlines())==sorted(lines),'byte-identical SVD score/item lines')
        check({s['item_id']:s for s in c['visible_scores']}==svd_scores,'SVD numeric scores unchanged')
        check(c['memory']=='none' and c['memory_text']=='','no textual memory')
        check(all(c[f'memory_{stage}_{direction}']==0 for stage in ('build','update') for direction in ('input','output')),'no memory LLM costs')
        grammar=UniqueRankingGrammar(tok,c['allowed_aliases'],10)
        prompt=tok.apply_chat_template(c['messages'],tokenize=False,add_generation_prompt=True)
        c['prepared_input_tokens']=count(prompt);c['prepared_output_token_limit']=grammar.max_new_tokens
        check(c['prepared_input_tokens']+grammar.max_new_tokens<=2400,'within unchanged token budget')
        cases.append(c)
    check(len({c['request_id'] for c in cases})==64,'64 unique users/cases')
    dump(out/'cases.json',cases);dump(out/'requests.json',requests)
    dump(out/'direct_results.json',load(original/'direct_results.json'))
    sources=[original/'cases.json',order_source/'cases.json',order_source/'manifest.json']
    manifest={'protocol':'post-discovery-order-score-provenance-2x2-completion',
        'scope':'Exploratory development design completion after inspecting earlier cells; same64 previously inspected users; not confirmation or a newly selected favorable condition',
        'method':'sasrec_cf_minmax_none','cases':64,'users':64,'logical_reader_rows_for_two_models':128,
        'cell':'B-order/A-score, where A=SVD and B=SASRec; no textual memory',
        'other_cells':{'A-order/A-score':'runs/attribution_v1:cf_minmax_none',
            'A-order/B-score':'runs/mechanism_v2/backend_interface:cf_sasrec_minmax_none',
            'B-order/B-score':'runs/mechanism_v2/backend_followup:sasrec_sasrec_minmax_none'},
        'fixed':'Original CF20 membership, item metadata, aliases, old displayed SVD minmax scores, system prompt and constrained decoding. Only candidate display order changes.',
        'order_source':'Frozen SASRec raw-score descending order, lexicographic item-ID ties, previously prepared without target labels',
        'cases_sha256':digest(cases),'max_prepared_input_tokens':max(c['prepared_input_tokens'] for c in cases),
        'source_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    dump(out/'manifest.json',manifest)
    dump(out/'verification.json',{'passed':True,'checks':checks,'cases':64,'cases_sha256':digest(cases),
        'SVD_candidate_lines_preserved':True,'SASRec_order_reused':True,'no_memory_or_target_selection':True})
    print(json.dumps({'prepared':str(out),'cases':64,'checks':checks,'max_input_tokens':manifest['max_prepared_input_tokens']},indent=2))


if __name__=='__main__':main()
