#!/usr/bin/env python3
"""Freeze post-hoc backend order/identity probes without new candidate selection."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.run import digest, dump
from personal_rec.constrained import UniqueRankingGrammar


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--backend',default='runs/mechanism_v2/backend_interface/prepared')
    p.add_argument('--original',default='runs/attribution_v1/prepared')
    p.add_argument('--e3',default='runs/mechanism_v2/prepared_e3')
    p.add_argument('--output',default='runs/mechanism_v2/backend_followup/prepared')
    p.add_argument('--tokenizer',default='data/models/Qwen2.5-3B-Instruct')
    a=p.parse_args()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(a.tokenizer,local_files_only=True)
    count=lambda text:len(tok.encode(text,add_special_tokens=False))
    load=lambda path:json.loads(Path(path).read_text())
    backend,original,e3,out=map(Path,[a.backend,a.original,a.e3,a.output])
    if (out/'manifest.json').exists():raise FileExistsError('Use a new frozen output directory')
    out.mkdir(parents=True,exist_ok=True)
    backend_cases=load(backend/'cases.json')
    original_cases=load(original/'cases.json')
    e3_cases=load(e3/'cases.json')
    bases={c['request_id']:c for c in backend_cases if c['method']=='cf_sasrec_minmax_none'}
    randoms={c['request_id']:c for c in original_cases if c['method']=='random_minmax_none'}
    wrongs={c['request_id']:c for c in e3_cases if c['method']=='wrong_retrieved_facts128'}
    requests=load(backend/'requests.json')
    assert len(requests)==len(bases)==len(randoms)==len(wrongs)==64
    checks=0
    def check(value,context):
        nonlocal checks
        checks+=1
        if not value:raise AssertionError(context)
    cases=[]
    for q in requests:
        b=bases[q['id']]
        request=b['messages'][1]['content'].split('\nPersonal memory:\n',1)[0]
        payload=b['messages'][1]['content'].split('\nCandidates:\n',1)[1]
        lines=payload.splitlines()
        by_alias={line.split(' | ',1)[0]:line for line in lines}
        aliases={item:alias for alias,item in b['alias_to_item'].items()}
        score_by_id={s['item_id']:s for s in b['visible_scores']}
        check(len(lines)==len(by_alias)==len(aliases)==len(score_by_id)==20,'20 fixed candidate lines')
        sas_order=sorted(b['visible_ids'],key=lambda item:(-score_by_id[item]['score'],item))
        conditions=[('random_sasrec_minmax_none','random',randoms[q['id']]['visible_ids'],None),
                    ('sasrec_sasrec_minmax_none','sasrec',sas_order,None),
                    ('cf_sasrec_minmax_wrong_retrieved_facts128','cf',b['visible_ids'],wrongs[q['id']])]
        for method,order,shown,memory_case in conditions:
            check(len(shown)==20 and set(shown)==set(b['visible_ids']),'unchanged candidate membership')
            c=deepcopy(b)
            memory='' if memory_case is None else memory_case['memory_text']
            new_payload='\n'.join(by_alias[aliases[item]] for item in shown)
            c.update(method=method,experiment='backend_order_identity_followup',order=order,
                display_order_backend={'cf':'svd','sasrec':'sasrec','random':'frozen_E1_random'}[order],
                memory='none' if memory_case is None else 'wrong_retrieved_facts128',
                visible_ids=list(shown),allowed_aliases=[aliases[item] for item in shown],
                visible_scores=[deepcopy(score_by_id[item]) for item in shown],
                memory_text=memory,memory_payload_tokens=count(memory),
                candidate_payload_tokens=count(new_payload))
            if memory_case is not None:
                for key in ['memory_origin_request_id','memory_history_sha256','selected_event_indices',
                            'donor_user_id','memory_cap','retrieval_seconds']:
                    c[key]=deepcopy(memory_case[key])
                c['memory_source']='Exact frozen E3 wrong_retrieved_facts128; recipient CF20 unchanged'
            c['messages'][1]['content']=request+'\nPersonal memory:\n'+(memory or 'None supplied.')+'\nCandidates:\n'+new_payload
            c['prompt_messages_sha256']=digest(c['messages'])
            # Counterfactual operations above never consult target identity/rating.
            for key in ['target_id','target_timestamp','history_sha256','candidates_sha256',
                        'alias_to_item','target_visible','score_backend','scores']:
                check(c[key]==b[key], 'fixed source field '+key)
            check(c['messages'][0]==b['messages'][0], 'fixed system prompt')
            check(sorted(new_payload.splitlines())==sorted(lines), 'candidate text byte preservation')
            check({s['item_id']:s for s in c['visible_scores']}==score_by_id,'all raw/display scores fixed')
            check(all(c[f'memory_{stage}_{direction}']==0 for stage in ('build','update') for direction in ('input','output')),'zero LLM memory costs for reused serialized events')
            grammar=UniqueRankingGrammar(tok,c['allowed_aliases'],10)
            prompt=tok.apply_chat_template(c['messages'],tokenize=False,add_generation_prompt=True)
            c['prepared_input_tokens']=count(prompt)
            c['prepared_output_token_limit']=grammar.max_new_tokens
            check(c['prepared_input_tokens']+grammar.max_new_tokens<=2400,'token budget feasible')
            cases.append(c)
    check(len(cases)==192,'three cases per user')
    check(len({(c['request_id'],c['method']) for c in cases})==192,'unique cases')
    dump(out/'cases.json',cases)
    dump(out/'requests.json',requests)
    dump(out/'direct_results.json',load(backend/'direct_results.json'))
    sources=[backend/'cases.json',backend/'manifest.json',original/'cases.json',e3/'cases.json']
    manifest={'protocol':'backend-order-identity-followup-v1','scope':'Post-hoc development probes motivated by observed backend-interface results; 64 previously seen users, no confirmation',
        'cases':192,'users':64,'logical_reader_rows_for_two_models':384,
        'methods':sorted({c['method'] for c in cases}),'cases_sha256':digest(cases),
        'fixed':'Original CF20 membership, alias mapping, item text, SASRec raw/minmax displayed scores, reader model/system/grammar; only candidate display order or wrong-user memory changes',
        'random_order':'Exact frozen attribution E1 random_minmax_none order, no new seed search',
        'sasrec_order':'Descending existing raw SASRec score within original CF20; lexicographic item-ID tie break',
        'wrong_memory':'Exact frozen E3 donor and retrieved event text; no target-based rematching or filtering',
        'token_policy':'Actual rendered-input tokens recorded before launch; output tokens measured by existing constrained runner. Logical cases may share physical cached calls; aggregate unique generated calls separately.',
        'source_sha256':{str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'max_prepared_input_tokens':max(c['prepared_input_tokens'] for c in cases)}
    dump(out/'manifest.json',manifest)
    dump(out/'verification.json',{'passed':True,'checks':checks,'cases':len(cases),
        'cases_sha256':digest(cases),'candidate_line_multisets_identical':True,
        'raw_and_display_scores_preserved':True,'frozen_random_order_and_donor_reused':True,
        'prepared_inputs_within_budget':True})
    print(json.dumps({'prepared':str(out),'cases':len(cases),'checks':checks,
                      'max_input_tokens':manifest['max_prepared_input_tokens']},indent=2))


if __name__=='__main__':main()
