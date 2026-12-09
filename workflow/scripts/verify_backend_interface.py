#!/usr/bin/env python3
"""Independent score-channel, prompt, ledger, constrained-output and metric audit."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.constrained import UniqueRankingGrammar


def read(path):return json.loads(Path(path).read_text())
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def item_text(meta):
    title=' '.join(str(meta.get('title','')).split())[:90]
    cat=meta.get('categories',[])
    while cat and isinstance(cat[0],list):cat=cat[0]
    cat='/'.join(str(c) for c in cat[-2:])[:50] if isinstance(cat,list) else str(cat)[:50]
    return f'{title} [{cat}]'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--run-root',default='runs/mechanism_v2/backend_interface')
    p.add_argument('--prepared-only',action='store_true')
    a=p.parse_args();root=Path(a.run_root);prepared=root/'prepared'
    manifest=read(prepared/'manifest.json');cases=read(prepared/'cases.json')
    old={(c['request_id'],c['method']):c for c in read(Path(manifest['source_original'])/'cases.json')}
    facts={r['request_id']:r for r in read(manifest['source_facts'])}
    backend={r['request_id']:r for r in read(Path(manifest['source_backend'])/'scores_llm64.json')}
    requests={q['id']:q for q in read(prepared/'requests.json')}
    items=read('runs/study/prepared/items.json')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('data/models/Qwen2.5-3B-Instruct',local_files_only=True)
    def count(text):return len(tok.encode(text,add_special_tokens=False))
    def render(messages):
        try:return tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        except TypeError:return tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    checks=0
    def check(ok,message):
        nonlocal checks
        assert ok,message
        checks+=1
    check(len(cases)==192 and len(requests)==64,'expected cases')
    check(digest(cases)==manifest['cases_sha256'],'cases hash')
    for path,expected in manifest['source_sha256'].items():
        check(hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected,'source mutated: '+path)
    check(read(Path(manifest['source_backend'])/'verification.json')['status']=='passed','backend unverified')
    cmap={(c['request_id'],c['method']):c for c in cases}
    check(len(cmap)==len(cases),'duplicates')
    for c in cases:
        q=requests[c['request_id']];base=old[(q['id'],'cf_minmax_correct')]
        check(c['visible_ids']==base['visible_ids'],'changed member or display order')
        check(c['allowed_aliases']==base['allowed_aliases'] and c['alias_to_item']==base['alias_to_item'],'aliases changed')
        check(c['messages'][0]==base['messages'][0],'system prompt changed')
        check(c['method']=='cf_sasrec_minmax_'+c['memory'],'method assignment')
        scores=backend[q['id']]['scores_by_item'];values=[scores[i] for i in c['visible_ids']]
        lo,hi=min(values),max(values)
        payload=[]
        for r,oldr in zip(c['visible_scores'],base['visible_scores']):
            item=r['item_id'];value=scores[item];normal=(value-lo)/(hi-lo) if hi>lo else 0.
            check(r['score']==value and r['normalized_score']==normal and r['display_score']==f'{normal:.6f}','score transform')
            check(r['original_svd_score']==oldr['score'],'source score trace')
            payload.append(r['alias']+' | score='+f'{normal:.6f}'+' | '+item_text(items[item]))
        payload='\n'.join(payload)
        text='' if c['memory']=='none' else base['memory_text'] if c['memory']=='correct' else facts[q['id']]['variants']['retrieved_facts128']
        check(c['memory_text']==text,'memory mismatch')
        expected=q['request']+'\nPersonal memory:\n'+(text or 'None supplied.')+'\nCandidates:\n'+payload
        check(c['messages'][1]['content']==expected,'prompt not pure score intervention')
        check(c['memory_payload_tokens']==count(text) and c['candidate_payload_tokens']==count(payload),'payload count')
        check(c['prompt_messages_sha256']==digest(c['messages']),'prompt messages hash')
        if c['memory']=='retrieved_facts128':
            check(c['selected_event_indices']==facts[q['id']]['selected_event_indices']['retrieved_facts128'],'retrieval indices')
            check(all(e['timestamp']<q['target_timestamp'] for e in q['history']),'future history')
        sourcecost=old[(q['id'],'cf_minmax_none' if c['memory']=='none' else 'cf_minmax_correct')]
        for stage in ['build','update']:
            for direction in ['input','output']:
                key=f'memory_{stage}_{direction}'
                check(c[key]==(0 if c['memory']=='retrieved_facts128' else sourcecost[key]),'memory cost')
    for r in read(prepared/'direct_results.json'):
        q=requests[r['request_id']];base=old[(q['id'],'cf_minmax_correct')]
        scores=backend[q['id']]['scores_by_item']
        expected=base['visible_ids'] if r['method']=='cf_direct' else sorted(base['visible_ids'],key=lambda i:(-scores[i],i))
        check(r['ranking']==expected[:10],'direct ranking')
        rank=r['ranking'].index(q['target_id'])+1 if q['target_id'] in r['ranking'] else None
        check(r['recall_at_10']==float(rank is not None) and abs(r['ndcg_at_10']-(1/math.log2(rank+1) if rank else 0))<1e-12,'direct metrics')
    actual=0;logical=0
    if not a.prepared_only:
        for reader in ['qwen3b','qwen7b']:
            folder=root/reader/'shard_0';rows=read(folder/'results.json');config=read(folder/'config.json')
            check(len(rows)==192 and read(folder/'DONE.json')['rows']==192,'incomplete reader')
            check((folder/'exit_status').read_text().strip()=='0','reader process failed')
            check(config['cases_sha256']==digest(cases),'runner read wrong cases')
            oldconfig=read(Path('runs/attribution_v1')/reader/'shard_0/config.json')
            identity=lambda x:{k:v for k,v in x.items() if k!='device'}
            check(identity(config['model'])==identity(oldconfig['model']),'reader differs from original aside from device')
            calls=[json.loads(line) for line in (folder/'calls.jsonl').read_text().splitlines()]
            check(len({c['call_id'] for c in calls})==len(calls),'duplicate physical calls')
            actual+=len(calls);logical+=len(rows)
            check({(r['request_id'],r['method']) for r in rows}==set(cmap),'missing conditions')
            for r in rows:
                c=cmap[(r['request_id'],r['method'])];call=read(folder/'call_cache'/f"{r['call_id']}.json")
                prompt=render(c['messages'])
                check(call['prompt']==prompt,'rendered prompt mismatch')
                check(call['prompt_sha256']==hashlib.sha256(prompt.encode()).hexdigest(),'rendered prompt hash')
                check(call['input_tokens']==count(prompt)==r['input_tokens'],'query input token count')
                check(call['output_tokens']==len(call['output_token_ids'])==r['output_tokens'],'query output tokens')
                check(r['total_tokens']==r['input_tokens']+r['output_tokens'],'total token count')
                check(r['total_tokens']<=r['budget'],'budget exceeded')
                grammar=UniqueRankingGrammar(tok,c['allowed_aliases'],10);grammar.validate(call['output_token_ids']);checks+=1
                ids=json.loads(call['text'])
                check(len(ids)==len(set(ids))==10 and set(ids)<=set(c['allowed_aliases']),'invalid ranking')
                ranking=[c['alias_to_item'][i] for i in ids]
                check(r['ranking']==ranking and r['output_aliases']==ids,'ranking map')
                rank=ranking.index(c['target_id'])+1 if c['target_id'] in ranking else None
                check(r['recall_at_10']==float(rank is not None) and abs(r['ndcg_at_10']-(1/math.log2(rank+1) if rank else 0))<1e-12,'ranking metric')
                check(r['call_id']==digest([prompt,sorted(c['allowed_aliases']),call['model_identity'],grammar.version]),'cache key')
                check(call['model_identity']==config['model'],'reader identity')
    result=dict(status='passed',scope='prepared_only' if a.prepared_only else 'all_results',assertions=checks,
                cases=len(cases),logical_queries=logical,physical_calls=actual,
                limitations=['Tests score channel and recorded output, not causal generalization beyond old64-user development sample.'])
    name='prepared_verification.json' if a.prepared_only else 'verification.json'
    (root/name).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
