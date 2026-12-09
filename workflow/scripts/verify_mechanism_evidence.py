#!/usr/bin/env python3
"""Replay E3 evidence selection without importing its selection implementation."""
import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal_rec.run import digest, item_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepared', default='runs/mechanism_v2/prepared_e3')
    parser.add_argument('--output', default='reports/mechanism_v2/covariates/e3_evidence_verification.json')
    parser.add_argument('--model-path', default='data/models/Qwen2.5-3B-Instruct')
    args = parser.parse_args()
    load = lambda path: json.loads(Path(path).read_text())
    root = Path(args.prepared)
    records = load(root/'selection.json')
    manifest = load(root/'selection_manifest.json')
    requests = {q['id']:q for q in load('runs/attribution_v1/prepared/requests.json')}
    controls = {c['request_id']:c for c in load('runs/attribution_v1/prepared/controls.json')}
    bases = {c['request_id']:c for c in load('runs/attribution_v1/prepared/cases.json') if c['method']=='cf_minmax_correct'}
    items = load('runs/study/prepared/items.json')
    train = load('runs/study/prepared/train_events.json')
    catalog = sorted({e['item_id'] for e in train})
    vec = TfidfVectorizer(stop_words='english', sublinear_tf=True, max_features=12000)
    vec.fit([item_text(items[i]) for i in catalog])
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    count = lambda text: len(tok.encode(text,add_special_tokens=False))
    checks = 0

    def check(test, context):
        nonlocal checks
        checks += 1
        if not test:
            raise AssertionError(context)

    def render(e, prose):
        date = datetime.fromtimestamp(e['timestamp'], timezone.utc).strftime('%Y-%m-%d')
        title = item_text(items[e['item_id']])
        if prose:
            return f"On {date}, rated {title} {e['rating']:g}/5."
        return f"{date} | {e['rating']:g}/5 | {title}"

    check(len(records)==64, '64 records')
    check(digest(records)==manifest['selection_sha256'], 'selection digest')
    lengths=[]
    collision_counts=Counter()
    for r in records:
        q=requests[r['request_id']]
        check(r['base_case']==bases[q['id']], 'base case byte semantics')
        check(r['history']==q['history'], 'recipient history')
        donor_id=controls[q['id']]['donor_request_id']
        donor=requests[donor_id]
        check(r['donor_request_id']==donor_id, 'frozen donor')
        check(r['donor_user_id']==donor['user_id']!=q['user_id'], 'different identity')
        check(r['donor_history']==donor['history'], 'frozen donor history')
        check(r['donor_history_sha256']==digest(donor['history']), 'donor history digest')
        check(donor['target_domain']==q['target_domain'], 'same domain donor')
        for event in r['history']+r['donor_history']:
            check(event['timestamp']<q['target_timestamp'], 'strict prequery memory')
        visible=bases[q['id']]['visible_ids']
        v=vec.transform([item_text(items[i]) for i in visible])
        for source, history in [('recipient',r['history']),('donor',r['donor_history'])]:
            h=vec.transform([item_text(items[e['item_id']]) for e in history])
            relevance=np.asarray((h@v.T).toarray()).max(axis=1)
            saved=r['history_relevance'] if source=='recipient' else r['donor_history_relevance']
            check(np.allclose(relevance,saved,rtol=1e-12,atol=1e-12), 'replayed TFIDF max relevance')
            recent=sorted(range(len(history)),key=lambda i:(-history[i]['timestamp'],history[i]['item_id']))
            retrieved=sorted(range(len(history)),key=lambda i:(-float(relevance[i]),-history[i]['timestamp'],history[i]['item_id']))
            methods=[('wrong_retrieved_facts128',retrieved,128)] if source=='donor' else [
                ('recent_facts64',recent,64),('retrieved_facts64',retrieved,64),
                ('recent_facts128',recent,128),('retrieved_facts128',retrieved,128)]
            for method, order, cap in methods:
                selected=[]
                for idx in order:
                    proposal=selected+[idx]
                    facts='\n'.join(render(history[i],False) for i in proposal)
                    prose='\n'.join(render(history[i],True) for i in proposal)
                    if count(facts)<=cap and count(prose)<=cap:
                        selected=proposal
                check(bool(selected), 'nonempty evidence')
                check(selected==r['selected_event_indices'][method], 'replayed greedy selection')
                expected='\n'.join(render(history[i],False) for i in selected)
                check(expected==r['variants'][method], 'evidence text reconstruction')
                check(count(expected)==r['payload_tokens'][method]<=cap, 'exact token length')
        selected=r['selected_event_indices']['retrieved_facts128']
        check(r['selected_event_indices']['retrieved_prose128']==selected, 'same facts/prose events')
        prose='\n'.join(render(r['history'][i],True) for i in selected)
        check(prose==r['variants']['retrieved_prose128'], 'controlled prose reconstruction')
        check(count(prose)==r['payload_tokens']['retrieved_prose128']<=128, 'prose budget')
        wrong_selected=[r['donor_history'][i] for i in r['selected_event_indices']['wrong_retrieved_facts128']]
        # Outcome-label collisions are diagnostics only, computed after selection.
        # No rows or evidence are filtered using these values.
        collision_counts['donor_history_contains_target']+=int(any(e['item_id']==q['target_id'] for e in r['donor_history']))
        collision_counts['selected_donor_evidence_contains_target']+=int(any(e['item_id']==q['target_id'] for e in wrong_selected))
        collision_counts['selected_donor_evidence_overlaps_visible_candidates']+=int(any(e['item_id'] in visible for e in wrong_selected))
        lengths.append({'request_id':q['id'],'correct_tokens':r['payload_tokens']['retrieved_facts128'],
            'wrong_tokens':r['payload_tokens']['wrong_retrieved_facts128'],
            'correct_events':len(selected),'wrong_events':len(wrong_selected)})

    finalized=(root/'cases.json').exists()
    reader_cases=0
    if finalized:
        cases=load(root/'cases.json')
        check(len(cases)==64*7, 'seven finalized conditions')
        index={r['request_id']:r for r in records}
        writer=load(root.parent/'writer/memories.json')
        writer={m['request_id']:m for m in writer}
        for c in cases:
            reader_cases+=1
            r=index[c['request_id']];b=r['base_case'];method=c['method']
            for field in ('user_id','pair_id','target_id','target_timestamp','history_sha256',
                          'candidates_sha256','order','scores','visible_ids','visible_scores',
                          'allowed_aliases','alias_to_item','target_visible','candidate_payload_tokens'):
                check(c[field]==b[field], 'fixed reader field '+field)
            check(c['messages'][0]==b['messages'][0], 'fixed system prompt')
            request=b['messages'][1]['content'].split('\nPersonal memory:\n',1)[0]
            candidate_text=b['messages'][1]['content'].split('\nCandidates:\n',1)[1]
            memory=writer[c['request_id']]['text'] if method=='retrieved_summary128' else r['variants'][method]
            check(c['memory_text']==memory, 'case memory')
            check(c['messages'][1]['content']==request+'\nPersonal memory:\n'+memory+'\nCandidates:\n'+candidate_text, 'prompt reconstruction')
            donor=method=='wrong_retrieved_facts128'
            check(c['memory_origin_request_id']==(r['donor_request_id'] if donor else r['request_id']), 'memory provenance')
            check(c['memory_history_sha256']==digest(r['donor_history'] if donor else r['history']), 'memory source hash')
            check(c['memory_payload_tokens']==count(memory)<=c['memory_cap'], 'final memory token cap')
        check(digest(cases)==load(root/'manifest.json')['cases_sha256'], 'case hash')
    answer={'status':'passed', 'selection_checks_passed':True, 'assertions':checks,
        'users':64, 'finalized_case_checks_passed':finalized, 'finalized_cases':reader_cases,
        'selection_sha256':digest(records), 'label_blind_selection_replayed':True,
        'target_collision_diagnostics_only':dict(collision_counts),
        'donor_fairness':'Frozen same-domain E2 donors; recipient CF state/candidates untouched. Same cap does not equal exact token length or number of events; these are reported below, not rematched using outcomes.',
        'mean_correct_tokens':float(np.mean([r['correct_tokens'] for r in lengths])),
        'mean_wrong_tokens':float(np.mean([r['wrong_tokens'] for r in lengths])),
        'mean_correct_events':float(np.mean([r['correct_events'] for r in lengths])),
        'mean_wrong_events':float(np.mean([r['wrong_events'] for r in lengths])),
        'per_user_lengths':lengths,
        'limits':'Static snapshot metadata is untimed. Shared item_text truncation is inherited. Semantic fidelity of LLM summaries is not certified by this audit. Selection code and this replay were reviewed by the same delegated audit agent after adding the wrong-memory condition.'}
    Path(args.output).parent.mkdir(parents=True,exist_ok=True)
    Path(args.output).write_text(json.dumps(answer,indent=2)+'\n')
    print(json.dumps({k:v for k,v in answer.items() if k!='per_user_lengths'},indent=2))


if __name__=='__main__':
    main()
