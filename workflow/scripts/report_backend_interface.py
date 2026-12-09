#!/usr/bin/env python3
"""Paired score-channel contrasts; old SVD counterparts and new memory interaction."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import numpy as np


def read(path):return json.loads(Path(path).read_text())


def paired(left,right,seed=20261106):
    l={r['request_id']:r for r in left};r={r['request_id']:r for r in right}
    assert set(l)==set(r) and len(l)==64
    keys=sorted(l);rng=np.random.default_rng(seed);samples=rng.integers(0,len(keys),(5000,len(keys)))
    result={'n':len(keys),'bootstrap_unit':'user/request;64 distinct users','multiplicity':'unadjusted exploratory'}
    for field in ['ndcg_at_10','recall_at_10','input_tokens','output_tokens','total_tokens']:
        delta=np.array([l[k][field]-r[k][field] for k in keys],dtype=float)
        result[field]={'delta':float(delta.mean()),'ci95':np.quantile(delta[samples].mean(1),[.025,.975]).tolist()}
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',default='runs/mechanism_v2/backend_interface')
    p.add_argument('--e3',default='runs/mechanism_v2/e3');a=p.parse_args()
    root=Path(a.run_root);oldroot=Path('runs/attribution_v1');e3=Path(a.e3)
    groups=defaultdict(list);oldgroups=defaultdict(list);direct=defaultdict(list)
    for r in read(root/'prepared/direct_results.json'):direct[r['method']].append(r)
    rows=[]
    for reader in ['qwen3b','qwen7b']:
        records=read(root/reader/'shard_0/results.json')
        assert len(records)==192
        for r in records:groups[(reader,r['memory'])].append(r)
        for path in sorted((oldroot/reader).glob('shard_*/results.json')):
            for r in read(path):
                if r['method'] in ['cf_minmax_none','cf_minmax_correct']:oldgroups[(reader,r['memory'])].append(r)
        for path in sorted((e3/reader).glob('shard_*/results.json')):
            for r in read(path):
                if r['memory']=='retrieved_facts128':oldgroups[(reader,r['memory'])].append(r)
    for (reader,memory),rs in sorted(groups.items()):
        assert len(rs)==64 and len({r['user_id'] for r in rs})==64
        row=dict(reader=reader,score_backend='sasrec',memory=memory,n=len(rs))
        for key in ['ndcg_at_10','recall_at_10','input_tokens','output_tokens','total_tokens','memory_build_input',
                    'memory_build_output','memory_update_input','memory_update_output','elapsed_seconds']:
            row[key]=float(np.mean([r[key] for r in rs]))
        row['valid_fraction']=sum(r['status']=='ok' for r in rs)/len(rs);rows.append(row)
    direct_summary=[]
    for method,rs in direct.items():
        direct_summary.append(dict(method=method,n=len(rs),**{key:float(np.mean([r[key] for r in rs])) for key in
            ['ndcg_at_10','recall_at_10','input_tokens','output_tokens','total_tokens']}))
    contrasts=[]
    for reader in ['qwen3b','qwen7b']:
        for memory in ['none','correct','retrieved_facts128']:
            current=groups[(reader,memory)];other=oldgroups[(reader,memory)]
            if len(other)==64:
                contrasts.append(dict(reader=reader,contrast=f'sasrec_scores_minus_svd_scores:{memory}',
                                      **paired(current,other)))
            contrasts.append(dict(reader=reader,contrast=f'LLM_{memory}_minus_sasrec_direct_on_cf20',
                                  **paired(current,direct['sasrec_direct_on_cf20'])))
        for memory in ['correct','retrieved_facts128']:
            contrasts.append(dict(reader=reader,contrast=f'memory_{memory}_minus_none:with_sasrec_scores',
                **paired(groups[(reader,memory)],groups[(reader,'none')])))
        # Difference of paired memory effects, only when the original E3 counterpart is complete.
        if len(oldgroups[(reader,'retrieved_facts128')])==64:
            mapping={name:{r['request_id']:r for r in data} for name,data in
                [('newfacts',groups[(reader,'retrieved_facts128')]),('newnone',groups[(reader,'none')]),
                 ('oldfacts',oldgroups[(reader,'retrieved_facts128')]),('oldnone',oldgroups[(reader,'none')])]}
            interaction=[];zeros=[]
            for qid in sorted(mapping['newfacts']):
                values={k:mapping['newfacts'][qid][k]-mapping['newnone'][qid][k]-mapping['oldfacts'][qid][k]+mapping['oldnone'][qid][k]
                    for k in ['ndcg_at_10','recall_at_10','input_tokens','output_tokens','total_tokens']}
                interaction.append(dict(request_id=qid,**values));zeros.append(dict(request_id=qid,**{k:0. for k in values}))
            contrasts.append(dict(reader=reader,contrast='interaction:facts_minus_none_under_sasrec_minus_under_svd',
                                  **paired(interaction,zeros)))
    contrasts.append(dict(reader='no_llm',contrast='sasrec_direct_on_cf20_minus_cf_direct',
                          **paired(direct['sasrec_direct_on_cf20'],direct['cf_direct'])))
    output=dict(status='exploratory_development_64_users',summary=rows,direct_summary=direct_summary,
        contrasts=contrasts,baseline_counterpart_counts={str(k):len(v) for k,v in sorted(oldgroups.items())},
        scope='Only numeric score channel changes; SVD20 membership/order/aliases/content stay fixed. Source memory exactly reused.',
        caveats=['All64 users were previously inspected; no confirmation claims.',
            'SASRec scores may conflict with SVD display order; interaction is an interface effect, not whole-backend replacement.',
            'Facts have a128-token cap, original summary has its original variable length; unequal-memory-budget comparison.',
            'Intervals are unadjusted exploratory; no general positive/negative memory claim from isolated contrasts.',
            'Root E3 source-score fact contrasts are omitted until all64 counterparts exist.'])
    (root/'analysis.json').write_text(json.dumps(output,indent=2)+'\n')
    with (root/'summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
