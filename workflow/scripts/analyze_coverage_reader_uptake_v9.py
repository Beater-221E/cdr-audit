#!/usr/bin/env python3
"""Post-hoc frozen-v7 tool-score response diagnostic; no labels, fitting or model calls."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse, csv, hashlib, html, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'runs/evidence_coverage_v7'
EPS = 1e-30

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def exposure(ranking, candidates):
    assert len(ranking) == len(set(ranking)) == 10
    idx = {v:i for i,v in enumerate(candidates)}
    e = np.zeros(len(candidates))
    for rank, item in enumerate(ranking, 1): e[idx[item]] = 1/np.log2(rank+1)
    return e

def response(full, masked, candidates, delta):
    d = np.asarray(delta)-np.mean(delta)
    movement = exposure(full,candidates)-exposure(masked,candidates)
    dn, mn = float(np.linalg.norm(d)), float(np.linalg.norm(movement))
    dot = float(d@movement)
    overlap = len(set(full)&set(masked))
    return dict(ordered_unchanged=full==masked,set_unchanged=overlap==10,overlap=overlap,
        movement_norm=mn,score_dot=dot,normalized_response=dot/dn if dn>EPS else None,
        cosine=dot/(dn*mn) if dn>EPS and mn>EPS else None)

def describe(values):
    a=np.array([v for v in values if v is not None],dtype=float)
    if not len(a): return dict(n=0)
    return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),
        p10=float(np.quantile(a,.1)),p90=float(np.quantile(a,.9)))

def summarize(rows):
    out=dict(n=len(rows),fields={k:describe([r.get(k) for r in rows]) for k in
        ['ordered_unchanged','set_unchanged','overlap','movement_norm','normalized_response','cosine','display_cosine']})
    changed=[r for r in rows if r['cosine'] is not None]
    out['changed_counts']=dict(n=len(changed),negative=sum(r['cosine']< -1e-10 for r in changed),
        positive=sum(r['cosine']>1e-10 for r in changed))
    valid=[r for r in rows if r['normalized_response'] is not None]
    if valid:
        rng=np.random.default_rng(20261109); means=np.zeros(4000)
        for domain in sorted({r['domain'] for r in valid}):
            a=np.array([r['normalized_response'] for r in valid if r['domain']==domain])
            means+=a[rng.integers(0,len(a),(4000,len(a)))].sum(axis=1)
        out['normalized_response_mean_ci95']=np.quantile(means/len(valid),[.025,.975]).tolist()
    return out

def self_test():
    c=[str(i) for i in range(50)]; rng=np.random.default_rng(20261109)
    for _ in range(500):
        a,b=rng.normal(size=(2,50))
        ra=[c[i] for i in np.argsort(-a)[:10]]; rb=[c[i] for i in np.argsort(-b)[:10]]
        r=response(ra,rb,c,a-b)
        assert r['score_dot']>=-1e-12
        np.testing.assert_allclose(r['normalized_response'],response(ra,rb,c,a-b+100)['normalized_response'],atol=1e-12)
    assert response(c[:10],c[1:11],c,np.ones(50))['cosine'] is None
    assert response(c[:10],c[:10],c,np.arange(50.))['normalized_response']==0
    assert response(c[-10:][::-1],c[:10],c,-np.arange(50.))['cosine']<0
    return dict(argmax_monotonicity_cases=500,additive_score_invariance=True,degenerate_and_opposite_cases=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/coverage_mechanism_v9/reader_uptake')
    args=parser.parse_args(); tests=self_test()
    paths=dict(scores=BASE/'scored/confirmation_pool/scores.json',
        requests=BASE/'prepared/confirmation_v3/requests.json',
        predictions=BASE/'local_qwen7b_v1_epoch2/api/confirmation/predictions.jsonl',
        completed_results=ROOT/'reports/evidence_coverage_v7/local_qwen7b_v1_epoch2/results.json')
    assert sha(paths['completed_results'])=='6e6b4827fd4aded977ba1dbc431b361dcc30440a489d6bc2d2e5b6bf238c4020'
    scores=json.loads(paths['scores'].read_text()); requests=json.loads(paths['requests'].read_text())
    preds={}
    for line in paths['predictions'].read_text().splitlines():
        p=json.loads(line)
        if p['method'] not in {state+'_'+memory for state in ['full','masked'] for memory in ['none','facts','summary']}: continue
        key=(p['request_id'],p['method'])
        assert key not in preds and p['replicate_id']==0
        preds[key]=p
    assert len(preds)==12000 and len(requests)==2000
    assert len({r['user_id'] for r in requests})==2000
    rows=[]; visibility=[]
    for req in requests:
        rid=req['request_id']; s=scores[rid]; c=list(req['candidates'])
        assert len(c)==len(set(c))==50
        raw={state:np.array([s[state]['raw_scores'][i] for i in c]) for state in ['full','masked']}
        display={state:np.array([s[state]['display_scores'][i] for i in c]) for state in ['full','masked']}
        d=raw['full']-raw['masked']; dd=display['full']-display['masked']
        nc=np.linalg.norm(d-d.mean()); nd=np.linalg.norm(dd-dd.mean())
        common=dict(request_id=rid,domain=req['domain'],history_length=len(req['history']))
        visibility.append(dict(**common,changed_scores=int(np.sum(display['full']!=display['masked'])),
            centered_raw_norm=float(nc),centered_display_norm=float(nd),
            rounding_erased=bool(nc>EPS and nd<=EPS),
            raw_display_cosine=float((d-d.mean())@(dd-dd.mean())/(nc*nd)) if nc>EPS and nd>EPS else None))
        df=s['full']['ranking'][:10]; dm=s['masked']['ranking'][:10]
        direct=response(df,dm,c,d)
        assert direct['score_dot']>=-1e-12
        rows.append(dict(**common,method='direct_cf',common_valid=True,fallback_in_pair=False,**direct))
        for memory in ['none','facts','summary']:
            f=preds[(rid,'full_'+memory)]; m=preds[(rid,'masked_'+memory)]
            for k in ['candidates_sha256','memory_sha256','facts_sha256']: assert f[k]==m[k],(rid,memory,k)
            assert f['direct_ranking']==df and m['direct_ranking']==dm
            for p,r in [(f,df),(m,dm)]:
                if p['fallback_used']: assert p['ranking']==r
            valid=bool(f['valid_output'] and m['valid_output'] and not f['fallback_used'] and not m['fallback_used'])
            shown=response(f['ranking'],m['ranking'],c,dd)
            rows.append(dict(**common,method='reader_'+memory,common_valid=valid,
                fallback_in_pair=bool(f['fallback_used'] or m['fallback_used']),
                display_cosine=shown['cosine'],**response(f['ranking'],m['ranking'],c,d)))
    summaries=[]
    for method in ['direct_cf','reader_none','reader_facts','reader_summary']:
        group=[r for r in rows if r['method']==method]
        for population,subset in [('all_pipeline',group),('common_valid',[r for r in group if r['common_valid']])]:
            for domain in ['ALL']+sorted({r['domain'] for r in subset}):
                sample=subset if domain=='ALL' else [r for r in subset if r['domain']==domain]
                summaries.append(dict(method=method,population=population,domain=domain,**summarize(sample)))
    report=dict(status='complete_exploratory_label_free_diagnostic',created_utc=datetime.now(timezone.utc).isoformat(),new_model_calls=0,
        protocol=dict(exposure='1/log2(rank+1) at top10; zero otherwise',
            normalized_response='dot(centered full-minus-masked score, full-minus-masked exposure)/norm(centered score)',
            cosine='same dot divided by both norms; undefined unchanged output or zero score direction; retain counts',
            bootstrap='4000 resamples of users within domain, seed20261109, unadjusted descriptive intervals',
            labels='No target, relevance, NDCG, or Recall field is accessed or used.',
            fallback='All pipeline and explicitly conditional common-valid pairs reported separately.',
            limitations=['Sensitivity is not relevance improvement, semantic information, or internal gradients.',
                'Negative alignment is not necessarily worse recommendation.',
                'One generation per condition cannot separate inference variation from score response.',
                'Common score shifts do not change this statistic but may affect LLM reading.',
                'Normalized response is exposure displacement along a unit score direction, not a slope or information fraction.',
                'Common-valid sets can differ across memory conditions; their means are descriptive, not paired contrasts.',
                'Post-hoc diagnostics do not change the null confirmatory coverage interaction.']),
        provenance={k:dict(path=str(p),sha256=sha(p)) for k,p in paths.items()},script_sha256=sha(__file__),tests=tests,
        checks=dict(users=2000,predictions=12000,matching_memory_candidate_hashes=True,
            direct_argmax_min_dot=min(r['score_dot'] for r in rows if r['method']=='direct_cf')),
        visibility=dict(n=2000,all_scores_unchanged=sum(r['changed_scores']==0 for r in visibility),
            centered_direction_erased=sum(r['rounding_erased'] for r in visibility),
            changed_scores=describe([r['changed_scores'] for r in visibility]),
            centered_raw_norm=describe([r['centered_raw_norm'] for r in visibility]),
            centered_display_norm=describe([r['centered_display_norm'] for r in visibility]),
            near_zero_raw_norm_count=sum(r['centered_raw_norm'] < 1e-12 for r in visibility),
            raw_display_cosine=describe([r['raw_display_cosine'] for r in visibility])),summaries=summaries)
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    for name,data in [('per_user.csv',rows),('score_visibility.csv',visibility)]:
        fields=list(dict.fromkeys(k for row in data for k in row))
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(data)
    (out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    doc='<!doctype html><meta charset="utf-8"><title>Reader uptake v9</title><style>body{max-width:1200px;margin:40px auto;font:16px/1.5 system-ui}td,th{padding:8px;border-bottom:1px solid #ccc}</style><h1>Do changed tool scores change reader outputs?</h1><p>Exploratory frozen v7 audit; zero model calls, no test labels. Response alignment is not recommendation quality.</p><table><tr><th>Method</th><th>Population</th><th>N</th><th>Ordered unchanged</th><th>Top10 overlap</th><th>Normalized response</th><th>Changed cosine</th><th>Negative/changed</th></tr>'
    for s in summaries:
        if s['domain']!='ALL':continue
        f=s['fields']; cc=s['changed_counts']
        values=[s['method'],s['population'],s['n']]+[round(f[k]['mean'],4) if 'mean' in f[k] else 'NA' for k in ['ordered_unchanged','overlap','normalized_response','cosine']]+[str(cc['negative'])+'/'+str(cc['n'])]
        doc+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in values)+'</tr>'
    doc+='</table><h2>Limits</h2><ul>'+''.join('<li>'+html.escape(v)+'</li>' for v in report['protocol']['limitations'])+'</ul><h2>Score serialization</h2><pre>'+html.escape(json.dumps(report['visibility'],indent=2))+'</pre>'
    (out/'report.html').write_text(doc)
    print(json.dumps(dict(status=report['status'],path=str(out),visibility=report['visibility'],summaries=[s for s in summaries if s['domain']=='ALL']),indent=2))
if __name__=='__main__': main()
