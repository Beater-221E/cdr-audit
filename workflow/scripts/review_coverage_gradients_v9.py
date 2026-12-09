#!/usr/bin/env python3
"""Post-hoc scale/geometry audit of frozen v9 choices; no relevance-label access."""
from __future__ import annotations
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import numpy as np
from types import SimpleNamespace
import analyze_coverage_gradients_v9 as g


def main():
    source=g.ROOT/'reports/coverage_mechanism_v9/gradients'
    out=g.ROOT/'reports/coverage_mechanism_v9/gradients_review';out.mkdir(parents=True,exist_ok=True)
    done=g.read(source/'DONE.json')
    for name,expected in done['artifact_sha256'].items():
        assert g.sha(source/name)==expected,name
    protocol=g.read(source/'protocol.json')
    assert g.sha(Path(g.__file__))==protocol['code_sha256']
    for name,expected in protocol['source_sha256'].items():assert g.sha(g.ROOT/name)==expected,name
    chosen=g.read(source/'development_selection.json')['chosen']
    with np.load(g.CHECKPOINT,allow_pickle=False) as loaded:
        ids=loaded['item_ids'].tolist();emb=np.asarray(loaded['embeddings'],dtype=np.float64)
    tool=SimpleNamespace(index={i:n for n,i in enumerate(ids)},embeddings=emb)
    metadata=g.read(g.ITEMS);domains={}
    for item in sorted(ids):domains.setdefault(metadata[item]['domain'],[]).append(item)
    previous=[json.loads(line) for line in (source/'evaluation_per_case.jsonl').read_text().splitlines()]
    old={(r['request_id'],r['method']):r for r in previous}
    rows=[];method_errors={};all_logits=[]
    for case in g.read(g.PREP/'confirmation_reserve.json'):
        d=g.pair_data(case,tool,domains);u0,b=d['u0'],d['b'];D,a=d['D'],d['a']
        assert d['negative_sha256']==old[(case['request_id'],'bpr_1')]['negative_sha256']
        V=np.asarray([emb[tool.index[i]] if i in tool.index else np.zeros(emb.shape[1]) for i in case['candidate_ids']])
        centered=V-V.mean(axis=0);sb=V@b;cb=centered@b
        update=g.updates(d,chosen);delta=update['bpr_1_norm_matched'];sd=V@delta
        norm=float(np.linalg.norm(b));score_norm=float(np.linalg.norm(sb));logits=D@u0
        all_logits.extend(logits.tolist())
        gradient=g.bpr_direction(u0,D,a);zero_logit=.5*(D.T@a)
        eig=np.linalg.svd(V,compute_uv=False);rank=int(np.sum(eig>eig[0]*1e-12)) if eig[0]>0 else 0
        row=dict(request_id=case['request_id'],user_id=case['user_id'],history_length=len(case['history']),
            b_norm=norm,score_b_norm=score_norm,centered_score_b_norm=float(np.linalg.norm(cb)),
            b_candidate_gain=score_norm/norm if norm>0 else None,
            update_candidate_gain=float(np.linalg.norm(sd)/np.linalg.norm(delta)) if np.linalg.norm(delta)>0 else None,
            candidate_spectral_norm=float(eig[0]),candidate_effective_rank=rank,
            candidate_condition_nonzero=float(eig[0]/eig[rank-1]) if rank else None,
            score_norm_ratio=old[(case['request_id'],'bpr_1_norm_matched')]['score_norm_ratio'],
            score_cosine=old[(case['request_id'],'bpr_1_norm_matched')]['score_cosine'],
            score_restoration=old[(case['request_id'],'bpr_1_norm_matched')]['score_restoration'],
            latent_restoration=old[(case['request_id'],'bpr_1_norm_matched')]['latent_restoration'],
            raw_bpr_latent_restoration=old[(case['request_id'],'bpr_1')]['latent_restoration'],
            centered_score_metrics=g.vector_metrics(centered@delta,cb),
            pair_logit_abs_max=float(np.max(np.abs(logits))),pair_logit_abs_mean=float(np.mean(np.abs(logits))),
            sigmoid_distance_from_half_max=float(np.max(np.abs(1/(1+np.exp(np.clip(logits,-700,700)))-.5))),
            true_vs_zero_logit_gradient_cosine=g.cosine(gradient,zero_logit),
            true_vs_zero_logit_gradient_relative_error=g.relative_error(gradient,zero_logit),
            bpr1_vs_bpr5_cosine=g.cosine(update['bpr_1'],update['bpr_5']),
            bpr1_vs_ridge_cosine=g.cosine(update['bpr_1'],update['ridge']))
        if row['score_restoration'] is not None:
            q=row['score_norm_ratio'];c=row['score_cosine']
            assert abs(row['score_restoration']-(2*q*c-q*q))<1e-8
        for method,increment in update.items():
            entry=method_errors.setdefault(method,dict(latent_error2=0.,latent_b2=0.,score_error2=0.,score_b2=0.,centered_error2=0.,centered_b2=0.))
            for label,matrix in [('latent',np.eye(len(b))),('score',V),('centered',centered)]:
                error=matrix@(increment-b);truth=matrix@b
                entry[label+'_error2']+=float(error@error);entry[label+'_b2']+=float(truth@truth)
        rows.append(row)
    def summarize(selected):
        fields=['b_norm','score_b_norm','b_candidate_gain','score_norm_ratio','score_cosine','score_restoration',
            'latent_restoration','raw_bpr_latent_restoration','candidate_spectral_norm','candidate_condition_nonzero',
            'pair_logit_abs_max','sigmoid_distance_from_half_max','true_vs_zero_logit_gradient_cosine',
            'true_vs_zero_logit_gradient_relative_error','bpr1_vs_bpr5_cosine','bpr1_vs_ridge_cosine']
        result=dict(users=len(selected),**{key:g.describe([r[key] for r in selected]) for key in fields})
        result['centered_score_metrics']={key:g.describe([r['centered_score_metrics'][key] for r in selected]) for key in ['cosine','norm_ratio','restoration']}
        return result
    b10=float(np.quantile([r['b_norm'] for r in rows],.1));s10=float(np.quantile([r['score_b_norm'] for r in rows],.1))
    groups=dict(all=rows,b_norm_bottom_decile=[r for r in rows if r['b_norm']<=b10],b_norm_above_bottom_decile=[r for r in rows if r['b_norm']>b10],
        score_b_norm_bottom_decile=[r for r in rows if r['score_b_norm']<=s10],score_b_norm_above_bottom_decile=[r for r in rows if r['score_b_norm']>s10],
        candidate_amplification_above_two=[r for r in rows if r['score_norm_ratio'] is not None and r['score_norm_ratio']>2],
        candidate_amplification_at_most_two=[r for r in rows if r['score_norm_ratio'] is not None and r['score_norm_ratio']<=2],
        candidate_direction_nonpositive=[r for r in rows if r['score_cosine'] is not None and r['score_cosine']<=0])
    totals={m:{label+'_aggregate_restoration':1-v[label+'_error2']/v[label+'_b2'] for label in ['latent','score','centered']} for m,v in method_errors.items()}
    sorted_bad=sorted((r for r in rows if r['score_restoration'] is not None),key=lambda r:r['score_restoration'])
    negative_sum=sum(min(0,r['score_restoration']) for r in sorted_bad)
    result=dict(status='completed_posthoc_scale_diagnostic',source_done_sha256=g.sha(source/'DONE.json'),code_sha256=g.sha(__file__),
        label_access=False,LLM_calls=0,selection_changed=False,epsilon_squared=g.EPS,undefined_geometry_users=[r['request_id'] for r in rows if r['score_restoration'] is None],
        thresholds=dict(b_norm_bottom_decile=b10,score_b_norm_bottom_decile=s10),
        groups={name:summarize(group) for name,group in groups.items()},aggregate_restoration=totals,
        absolute_pair_logits=g.describe([abs(x) for x in all_logits]),absolute_pair_logits_max=max(abs(x) for x in all_logits),
        worst10_share_negative_score_restoration=sum(min(0,r['score_restoration']) for r in sorted_bad[:10])/negative_sum,
        worst10=sorted_bad[:10],
        interpretation=['This is a scale and candidate-map diagnostic; no recommendation quality is measured.',
            'For q=||Vc delta||/||Vc b|| and c=cos(Vc delta,Vc b), score restoration is exactly 2qc-q^2. Latent norm matching does not force q=1.',
            'The aggregate ratio weights users by contribution energy; it answers a different question from equal-user mean ratios and is reported alongside, never substituted silently.',
            'BPR near-zero logits imply descent direction approximately 0.5 weighted mean(positive-negative). Similar BPR/ridge directions are not independent mechanisms.',
            'Candidate mean-centering removes common score offsets, a post-hoc ranking-geometry check without labels.'])
    g.write(out/'results.json',result)
    (out/'per_case.jsonl').write_text(''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in rows))
    g.write(out/'DONE.json',dict(status=result['status'],artifact_sha256={p.name:g.sha(p) for p in out.iterdir() if p.name!='DONE.json'}))
    print(json.dumps(dict(status=result['status'],output=str(out),all=result['groups']['all'],aggregate_restoration=totals,
        absolute_pair_logits=result['absolute_pair_logits'],absolute_pair_logits_max=result['absolute_pair_logits_max'],
        worst10_share_negative_score_restoration=result['worst10_share_negative_score_restoration'],undefined=result['undefined_geometry_users']),indent=2))


if __name__=='__main__':main()
