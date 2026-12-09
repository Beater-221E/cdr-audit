#!/usr/bin/env python3
"""Replay frozen cases against backend scores and source metadata; no outputs."""
import hashlib,json,random,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from personal_rec.run import digest,item_text
from scripts.run_attribution import SYSTEM

def read(p):return json.loads(Path(p).read_text())
def main():
    from transformers import AutoTokenizer
    prepared=ROOT/'runs/verification_v5/llm/prepared';source=ROOT/'runs/verification_v5/prepared';backend=ROOT/'runs/verification_v5/backend'
    assert (prepared/'DONE.json').exists()
    cases=read(prepared/'cases.json');manifest=read(prepared/'manifest.json');assert digest(cases)==manifest['cases_sha256']
    requests=read(source/'requests.json');items=read(source/'items.json');scores={r['request_id']:r for r in read(backend/'scores.json')}
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'data/models/Qwen2.5-7B-Instruct',local_files_only=True)
    count=lambda text:len(tokenizer.encode(text,add_special_tokens=False))
    by={(c['request_id'],c['method']):c for c in cases};assert len(by)==len(cases)==12800
    tokens=Counter();changes=Counter();checked=0
    for q in requests:
        s=scores[q['id']];maps={'A':s['cf_scores_by_item'],'B':s['sasrec_scores_by_item']}
        assert all(set(m)==set(q['candidates']) for m in maps.values())
        shortlist=sorted(q['candidates'],key=lambda i:(-maps['A'][i],i))[:20]
        aliases_ids=sorted(q['candidates']);random.Random(int(digest([q['id'],'aliases-v5'])[:16],16)).shuffle(aliases_ids)
        aliases={i:f'C{j+1:02d}' for j,i in enumerate(aliases_ids)}
        text={i:item_text(items[i]) for i in shortlist};permutations={}
        for seed in (1701,1702,1703):
            seq=sorted(shortlist);random.Random(int(digest([q['id'],'metadata-derangement',seed])[:16],16)).shuffle(seq)
            mapping={i:seq[(j+1)%20] for j,i in enumerate(seq)}
            assert set(mapping)==set(mapping.values())==set(shortlist) and all(i!=j for i,j in mapping.items())
            permutations['permuted_'+str(seed)]=mapping;changes[sum(text[i]!=text[j] for i,j in mapping.items())]+=1
        for pair in ('AA','AB','BA','BB'):
            order=sorted(shortlist,key=lambda i:(-maps[pair[0]][i],i));m=maps[pair[1]];lo=min(m[i] for i in shortlist);hi=max(m[i] for i in shortlist)
            aligned_tokens=None
            for mode in ('aligned','permuted_1701','permuted_1702','permuted_1703'):
                c=by[q['id'],'v5_'+pair+'_'+mode];mapping={i:i for i in shortlist} if mode=='aligned' else permutations[mode]
                assert c['target_id']==q['target_id'] and c['user_id']==q['user_id'] and c['target_timestamp']==q['target_timestamp']
                assert c['history_sha256']==digest(q['history']) and c['candidates_sha256']==digest(q['candidates'])
                assert c['visible_ids']==order and c['alias_to_item']=={aliases[i]:i for i in shortlist}
                assert c['metadata_item_mapping']==mapping and c['target_visible']==(q['target_id'] in shortlist)
                assert c['allowed_aliases']==[aliases[i] for i in order]
                lines=[]
                for i,row in zip(order,c['visible_scores']):
                    v=(m[i]-lo)/(hi-lo) if hi>lo else 0.
                    assert row==dict(item_id=i,alias=aliases[i],score=float(m[i]),normalized_score=v,display_score=f'{v:.6f}')
                    lines.append(aliases[i]+' | score='+f'{v:.6f}'+' | '+text[mapping[i]]+'\n')
                payload=''.join(lines)
                expected=[dict(role='system',content=SYSTEM),dict(role='user',content=q['request']+'\nPersonal memory:\nNone supplied.\nCandidates:\n'+payload)]
                assert c['messages']==expected and c['memory_text']==''
                assert c['prompt_messages_sha256']==digest(expected) and c['candidate_payload_tokens']==count(payload)
                n=count(tokenizer.apply_chat_template(expected,tokenize=False,add_generation_prompt=True))
                assert n==c['prepared_input_tokens'] and n+61<=2400
                if mode=='aligned':aligned_tokens=n
                else:tokens[n-aligned_tokens]+=1
                checked+=1
    assert checked==12800 and tokens==Counter({0:9600}) and changes==Counter({20:2400})
    result=dict(status='passed',scope='Reader-independent frozen-case replay; no LLM outcomes read',cases=checked,users=len(requests),permutation_input_token_deltas=dict(tokens),actual_changed_descriptions=dict(changes),checks=['identity/history/candidate hashes','identical membership and alias assignment','A/B order and scores recomputed from frozen backend maps','three pre-specified cycle derangements','correct item-title-category binding','samepair exact serialized Qwen token count','full prompt budget'],cases_sha256=digest(cases),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output=ROOT/'reports/verification_v5/case_audit.json';output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
