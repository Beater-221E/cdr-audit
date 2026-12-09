#!/usr/bin/env python3
"""Post hoc, fixed-weight zero-LLM controls for the score-interface observation.

No parameter is selected using development outcomes. All fixed policies are
reported; these diagnostics do not establish a new confirmatory hypothesis.
"""
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.metrics import ranking_metrics
from report_backend_interface import paired


def main():
    root=Path('runs/mechanism_v2/backend_interface')
    original=json.loads(Path('runs/attribution_v1/prepared/cases.json').read_text())
    old={c['request_id']:c for c in original if c['method']=='cf_minmax_none'}
    cases=[c for c in json.loads((root/'prepared/cases.json').read_text()) if c['memory']=='none']
    groups={name:[] for name in ['equal_minmax_score','equal_rank','rrf60']}
    for c in cases:
        ids=c['visible_ids'];svd=old[c['request_id']]['visible_scores'];sas=c['visible_scores']
        svd_score={r['item_id']:r['normalized_score'] for r in svd}
        sas_score={r['item_id']:r['normalized_score'] for r in sas}
        assert ids==old[c['request_id']]['visible_ids']
        a=sorted(ids,key=lambda i:(-svd_score[i],i));b=sorted(ids,key=lambda i:(-sas_score[i],i))
        ra={item:n+1 for n,item in enumerate(a)};rb={item:n+1 for n,item in enumerate(b)}
        policies={'equal_minmax_score':{i:.5*(svd_score[i]+sas_score[i]) for i in ids},
                  'equal_rank':{i:-.5*(ra[i]+rb[i]) for i in ids},
                  'rrf60':{i:1/(60+ra[i])+1/(60+rb[i]) for i in ids}}
        for name,scores in policies.items():
            ranking=sorted(ids,key=lambda i:(-scores[i],i))[:10]
            groups[name].append(dict(request_id=c['request_id'],user_id=c['user_id'],ranking=ranking,
                input_tokens=0,output_tokens=0,total_tokens=0,**ranking_metrics(ranking,c['target_id'],10)))
    summary=[];contrasts=[]
    for name,rows in groups.items():
        summary.append(dict(method=name,n=len(rows),**{k:float(np.mean([r[k] for r in rows])) for k in
            ['ndcg_at_10','recall_at_10','input_tokens','output_tokens','total_tokens']}))
    for reader in ['qwen3b','qwen7b']:
        llm=[r for r in json.loads((root/reader/'shard_0/results.json').read_text()) if r['memory']=='none']
        for name,rows in groups.items():
            contrasts.append(dict(reader=reader,contrast='LLM_none_minus_'+name,**paired(llm,rows)))
    result=dict(status='post_hoc_exploratory_zero_LLM_diagnostic',
        motivation='Positive7B score-channel effect could reflect fusing SVD display order with SASRec scores rather than unique language reasoning.',
        frozen_policies={'equal_minmax_score':'0.5 SVD shortlist minmax + 0.5 SASRec shortlist minmax',
                         'equal_rank':'negative mean of two complete within20 ranks',
                         'rrf60':'1/(60+SVD_rank)+1/(60+SASRec_rank);60 fixed conventional constant'},
        tuning='none; all three fixed policies reported; developed after interface results inspected',
        summary=summary,contrasts=contrasts,per_request=groups,
        limitations=['These post hoc diagnostics use the same64 already-inspected development users.',
                     'No text metadata enters fusion; LLM also sees metadata.',
                     'This does not establish causal explanation of the LLM outputs or guarantee fusion generalizes.'])
    (root/'fusion_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'summary':summary,'contrasts':[{k:r[k] for k in ['reader','contrast','ndcg_at_10','recall_at_10']} for r in contrasts]},indent=2))


if __name__=='__main__':main()
