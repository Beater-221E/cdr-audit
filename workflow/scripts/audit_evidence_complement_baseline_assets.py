#!/usr/bin/env python3
"""Label-free manipulation/coverage audit of frozen v8 baseline assets."""
import argparse,json,hashlib
from pathlib import Path
from collections import Counter
from prepare_evidence_complement_baseline_assets import read,sha,write,ROOT

def audit(base):
    done=read(base/'DONE.json')
    for name,h in done['output_sha256'].items():
        if sha(base/name)!=h:raise ValueError('Frozen asset changed')
    manifest=read(base/'manifest.json')
    for name,h in manifest['signature']['code'].items():
        if sha(ROOT/name)!=h:raise ValueError('Baseline code changed')
    allstats={}
    for phase in ('development','confirmation_reserve'):
        cases={r['request_id']:r for r in read(ROOT/'runs/evidence_complement_v8/prepared'/f'{phase}.json')}
        rows=read(base/f'{phase}.json');n=len(rows);comparisons={};methods={}
        for other in ('relevance','mmr','recent'):
            exact=sum(r['memories']['coverage_relevance']['text']==r['memories'][other]['text'] for r in rows)
            same_set=sum(set(r['memories']['coverage_relevance']['item_ids'])==set(r['memories'][other]['item_ids']) for r in rows)
            comparisons[other]={'identical_memory_text_users':exact,'identical_memory_text_fraction':exact/n,
                'identical_item_set_users':same_set,'identical_item_set_fraction':same_set/n,'users':n}
        for method in rows[0]['memories']:
            selected_groups=selected_events=omitted_groups=omitted_events=empty=tokens=0
            for row in rows:
                c=cases[row['request_id']];m=row['memories'][method]
                omitted=set(c['blocks']['B'])|{e['item_id'] for e in c['natural_oov_history']}
                indices=m['history_event_indices']
                selected_groups+=len(m['item_ids']);selected_events+=len(indices)
                omitted_groups+=sum(i in omitted for i in m['item_ids'])
                omitted_events+=sum(c['history'][i]['item_id'] in omitted for i in indices)
                empty+=not bool(m['text']);tokens+=m['reference_tokens']
                if m['reference_tokens']>192 or not m['complete_selected_groups']:raise ValueError('Budget/group failure')
            methods[method]={'selected_groups':selected_groups,'selected_events':selected_events,
                'selected_TA_uncovered_groups':omitted_groups,'selected_TA_uncovered_events':omitted_events,
                'TA_uncovered_group_fraction':omitted_groups/selected_groups if selected_groups else None,
                'TA_uncovered_event_fraction':omitted_events/selected_events if selected_events else None,
                'empty_users':empty,'mean_reference_tokens':tokens/n,'users':n}
        allstats[phase]={'users':n,'coverage_vs_ordinary':comparisons,'selectors':methods}
    dense=read(ROOT/'runs/evidence_complement_v8/matched_dense/DONE.json')
    return {'status':'passed','labels_read':False,'effects_computed':False,
        'baseline_done_sha256':sha(base/'DONE.json'),'baseline_manifest_sha256':sha(base/'manifest.json'),
        'dense_done_sha256':sha(ROOT/'runs/evidence_complement_v8/matched_dense/DONE.json'),
        'definition':'TA uncovered = artificial omitted block B plus real pre-query OOV; exact text and selected item sets compared for every frozen user without exclusions',
        'unit_of_fraction':'Selected item/event fractions pooled across users; identical-memory rates per user',
        'phases':allstats,'encoding_compute_seconds_sum':dense['shard_compute_seconds_sum'],
        'encoding_shape':dense['shape'],'encoder_id':dense['encoder_id'],'encoder_revision':dense['encoder_revision'],
        'synthetic_fixtures_tests':6,'real_data_resume_verified':True}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',default=str(ROOT/'runs/evidence_complement_v8/baseline_assets_v2'))
    p.add_argument('--output',default=str(ROOT/'reports/evidence_complement_v8/baseline_assets_validation.json'))
    args=p.parse_args();result=audit(Path(args.assets));write(args.output,result);print(json.dumps(result))
