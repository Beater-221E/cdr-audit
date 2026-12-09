#!/usr/bin/env python3
"""Post-hoc fixed-embedding user-state geometry; no labels, LLM calls or item training."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from personal_rec.evidence_coverage import state_intervention

PREP=ROOT/'runs/evidence_complement_v8/prepared'
CHECKPOINT=ROOT/'runs/evidence_coverage_v7/backend/cf.npz'
ITEMS=ROOT/'runs/evidence_coverage_v7/prepared/items.json'
SEED='coverage-gradient-v9-20261108'
BPR_GRID=[dict(lr=lr,steps=steps) for steps in (1,5) for lr in (.1,1.,10.)]
RIDGE_GRID=[.01,.1,1.,10.]
EPS=1e-24


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def freeze(p,x):
    if Path(p).exists():
        if read(p)!=x:raise ValueError('Frozen diagnostic configuration changed: '+str(p))
    else:write(p,x)
def random_generator(*parts):
    seed=int(hashlib.sha256('|'.join(map(str,(SEED,*parts))).encode()).hexdigest()[:16],16)
    return np.random.default_rng(seed)

def protocol():
    manifest=read(PREP/'manifest.json');done=read(PREP/'DONE.json')
    source={str(p.relative_to(ROOT)):sha(p) for p in [CHECKPOINT,ITEMS,PREP/'development.json',PREP/'confirmation_reserve.json',ROOT/'personal_rec/evidence_coverage.py']}
    for p in (CHECKPOINT,ITEMS):
        if source[str(p.relative_to(ROOT))]!=manifest['signature']['input_sha256'][str(p.relative_to(ROOT))]:
            raise ValueError('Original model or metadata hash changed')
    for name in ('development.json','confirmation_reserve.json'):
        if sha(PREP/name)!=done['output_sha256'][name]:raise ValueError('Prepared history changed')
    return dict(schema='coverage-gradient-v9-protocol-1',status='posthoc_geometry_not_independent_confirmation',
        source_sha256=source,code_sha256=sha(Path(__file__)),numpy=np.__version__,seed=SEED,
        cohort=dict(development=96,evaluation=563,state='TA=full minus B; exactly one case per native user'),
        exclusions='No labels.json, heldout target IDs/ranks, response results, or LLM/API are read. Candidates enter only post-selection geometry diagnostics.',
        negatives=dict(per_positive_item=20,pool='Sorted same-domain warm checkpoint items absent from the entire available target-domain history.',
            selection='NumPy default_rng seeded by SHA256(seed|negative|user|domain|positive_item); sample without replacement.',
            assumption='Unobserved items are treated as pairwise negatives. Future positives are not identified or excluded and may be false negatives.'),
        bpr=dict(objective='sum a_ij log(1+exp(-u dot (vi-vj))); a_ij=(sum B ratings/5 for positive i)/(20*sum B ratings/5).',
            update='u <- u + eta sum a_ij sigmoid(-u dot dij) dij; item vectors remain fixed.',grid=BPR_GRID),
        ridge=dict(objective='0.5 sum a_ij (u dot dij - 1)^2 + 0.5 lambda ||u-u0||^2.',
            closed_form='delta=(D.T A D + lambda I)^(-1) D.T A (1-D u0).',grid=RIDGE_GRID),
        selection='Choose one BPR configuration separately for steps=1 and steps=5 and one ridge lambda by minimum dev-user mean ||delta-b||^2/||b||^2, tie by listed grid order. Freeze before parsing evaluation cases. No candidate score or future target enters selection.',
        controls=['partial delta=0','exact_restore delta=b','unit step on mean-encoder reconstruction loss (identically b, algebraic control)',
            'norm-match each selected update to ||b||','deterministic Gaussian direction matched to ||b||'],
        metrics=['latent update/b cosine and angle','update/b norm ratio','latent restoration=1-||delta-b||^2/||b||^2',
            'candidate-score residual cosine and restoration for Vc delta versus Vc b','top10 overlap with full CF, not target quality'],
        mean_encoder_identity='With zi=(rating_i/5)vi and OOV zi=0, Lfull=1/(2n) sum||u-zi||^2 has minimizer ufull. Lmask replaces B targets by zero while retaining n. grad Lfull(umask)=-b; eta=1 restores exactly. This is an algebraic interpretation of a mean encoder, not the SVD training objective, learned-parameter gradient, original-model influence function or LLM mechanism.',
        interpretation='BPR/ridge are counterfactual user-state adaptation objectives. Greater distance from b is not evidence of worse recommendation quality. Old v7/v8 results were already observed; all findings are post-hoc.')


def pair_data(case,tool,domains):
    if 'target_id' in case:raise ValueError('Label-bearing request passed to geometry pilot')
    history=case['history'];uid=case['user_id'];domain=case['domain']
    if any(e['timestamp']>=case['query_timestamp'] or e['user_id']!=uid or e['domain']!=domain or float(e['rating'])<4 for e in history):
        raise ValueError('Strict historical positive-only assumption failed')
    intervention=state_intervention(tool,history,case['blocks']['B'])
    for name,key in [('full','full'),('masked','TA'),('b','contribution_B')]:
        if not np.allclose(intervention[name],case['states'][key],rtol=1e-12,atol=1e-14):raise ValueError('Original float64 state mismatch')
    weights={item:0. for item in case['blocks']['B']}
    for e in history:
        if e['item_id'] in weights:weights[e['item_id']]+=float(e['rating'])/5.
    seen={e['item_id'] for e in history}
    pool=[item for item in domains[domain] if item not in seen]
    rows=[];row_weights=[];negative_ids={}
    for item in sorted(weights):
        negatives=random_generator('negative',uid,domain,item).choice(pool,size=20,replace=False).tolist()
        if len(set(negatives))!=20 or set(negatives)&seen:raise ValueError('Negative sampling leakage')
        negative_ids[item]=negatives
        for negative in negatives:
            rows.append(tool.embeddings[tool.index[item]]-tool.embeddings[tool.index[negative]])
            row_weights.append(weights[item]/(20*sum(weights.values())))
    D=np.asarray(rows,dtype=np.float64);a=np.asarray(row_weights,dtype=np.float64)
    return dict(case=case,u0=intervention['masked'],full=intervention['full'],b=intervention['b'],D=D,a=a,
        negatives=negative_ids,negative_sha256=digest(negative_ids))


def bpr_loss(u,D,a):return float(a@np.logaddexp(0.,-(D@u)))
def bpr_direction(u,D,a):return D.T@(a/(1.+np.exp(np.clip(D@u,-700,700))))
def bpr_update(data,lr,steps):
    u=data['u0'].copy()
    for _ in range(steps):u+=lr*bpr_direction(u,data['D'],data['a'])
    return u-data['u0']
def ridge_update(data,lam):
    D,a,u=data['D'],data['a'],data['u0']
    H=D.T@(a[:,None]*D)+lam*np.eye(D.shape[1])
    return np.linalg.solve(H,D.T@(a*(1.-D@u)))
def norm_match(delta,b):
    norm=float(np.linalg.norm(delta))
    return delta*(np.linalg.norm(b)/norm) if norm>0 else np.zeros_like(delta)
def relative_error(delta,b):
    den=float(b@b)
    return float((delta-b)@(delta-b)/den) if den>EPS else None


def self_tests():
    rng=np.random.default_rng(41);D=rng.normal(size=(12,4));a=np.ones(12)/12;u=rng.normal(size=4)
    step=1e-6;gradient=np.array([(bpr_loss(u+np.eye(4)[i]*step,D,a)-bpr_loss(u-np.eye(4)[i]*step,D,a))/(2*step) for i in range(4)])
    assert np.allclose(-bpr_direction(u,D,a),gradient,atol=1e-8)
    data=dict(D=D,a=a,u0=u);delta=ridge_update(data,.7)
    assert np.linalg.norm(D.T@(a*(D@(u+delta)-1))+.7*delta)<1e-10
    centers=rng.normal(size=(5,4));b=centers[[1,3]].sum(axis=0)/5;full=centers.mean(axis=0);masked=full-b
    assert np.allclose(masked-(masked-full),full,atol=1e-14)
    random=norm_match(rng.normal(size=4),b);cos=float(random@b/(np.linalg.norm(random)*np.linalg.norm(b)))
    assert abs((1-relative_error(random,b))-(2*cos-1))<1e-12
    return dict(tests=4,passed=True,scope='Synthetic numerical tests only; not research evidence')


def describe(values):
    present=np.asarray([v for v in values if v is not None],dtype=np.float64)
    if not np.isfinite(present).all():raise ValueError('Nonfinite metric')
    if not len(present):return dict(n=0,undefined=len(values),mean=None,median=None,p10=None,p90=None)
    return dict(n=len(present),undefined=len(values)-len(present),mean=float(present.mean()),
        median=float(np.median(present)),p10=float(np.quantile(present,.1)),p90=float(np.quantile(present,.9)))

def cosine(x,y):
    norm=float(np.linalg.norm(x)*np.linalg.norm(y))
    return float(np.clip((x@y)/norm,-1.,1.)) if norm>EPS else None

def vector_metrics(delta,b):
    cos=cosine(delta,b);error=relative_error(delta,b);den=float(np.linalg.norm(b))
    return dict(cosine=cos,angle_degrees=float(np.degrees(np.arccos(cos))) if cos is not None else None,
        norm_ratio=float(np.linalg.norm(delta)/den) if den>math.sqrt(EPS) else None,
        restoration=1.-error if error is not None else None)

def choose_development(data):
    rows=[]
    for config in BPR_GRID:
        errors=[relative_error(bpr_update(d,**config),d['b']) for d in data]
        rows.append(dict(family='bpr',lr=config['lr'],steps=config['steps'],lam=None,**describe(errors)))
    for lam in RIDGE_GRID:
        errors=[relative_error(ridge_update(d,lam),d['b']) for d in data]
        rows.append(dict(family='ridge',lr=None,steps=None,lam=lam,**describe(errors)))
    if any(row['undefined'] for row in rows):raise ValueError('Zero B state in development selection')
    chosen={}
    for steps in (1,5):
        best=min((row for row in rows if row['family']=='bpr' and row['steps']==steps),key=lambda r:r['mean'])
        chosen['bpr_'+str(steps)]=dict(lr=best['lr'],steps=steps,dev_mean_relative_squared_error=best['mean'],
            grid_boundary=best['lr'] in (.1,10.))
    best=min((row for row in rows if row['family']=='ridge'),key=lambda r:r['mean'])
    chosen['ridge']=dict(lam=best['lam'],dev_mean_relative_squared_error=best['mean'],grid_boundary=best['lam'] in (.01,10.))
    return chosen,rows

def updates(data,chosen):
    b=data['b'];u0=data['u0'];case=data['case']
    # This gradient is a mean-encoder identity, not an estimated training gradient.
    mean_loss_gradient=u0-data['full']
    assert np.allclose(-mean_loss_gradient,b,rtol=1e-12,atol=1e-14)
    out=dict(partial=np.zeros_like(b),exact_restore=b,mean_encoder_gradient_step=-mean_loss_gradient)
    for steps in (1,5):
        config=chosen['bpr_'+str(steps)];name='bpr_'+str(steps)
        out[name]=bpr_update(data,config['lr'],config['steps'])
        out[name+'_norm_matched']=norm_match(out[name],b)
    out['ridge']=ridge_update(data,chosen['ridge']['lam'])
    out['ridge_norm_matched']=norm_match(out['ridge'],b)
    out['random_norm_matched']=norm_match(random_generator('direction',case['user_id'],case['domain']).normal(size=len(b)),b)
    return out

def evaluate(data,tool,chosen,split,out):
    rows=[];sampling=[]
    for record in data:
        case=record['case'];ids=case['candidate_ids']
        if len(ids)!=50 or len(set(ids))!=50:raise ValueError('Candidate pool differs from original fixed50')
        V=np.asarray([tool.embeddings[tool.index[i]] if i in tool.index else np.zeros(tool.embeddings.shape[1]) for i in ids])
        full_scores=V@record['full'];residual=V@record['b']
        if not np.allclose(full_scores,case['scores']['full']['raw'],rtol=1e-11,atol=1e-13):raise ValueError('Original score reconstruction mismatch')
        original_top=set(np.argsort(-full_scores,kind='stable')[:10].tolist())
        sampling.append(dict(request_id=case['request_id'],user_id=case['user_id'],negative_sha256=record['negative_sha256'],negatives=record['negatives']))
        for method,delta in updates(record,chosen).items():
            latent=vector_metrics(delta,record['b']);score=vector_metrics(V@delta,residual)
            top=set(np.argsort(-(V@(record['u0']+delta)),kind='stable')[:10].tolist())
            row=dict(split=split,request_id=case['request_id'],user_id=case['user_id'],domain=case['domain'],
                history_length=len(case['history']),B_unique_items=len(case['blocks']['B']),method=method,
                b_norm=float(np.linalg.norm(record['b'])),score_residual_norm=float(np.linalg.norm(residual)),
                candidate_OOV=sum(i not in tool.index for i in ids),negative_sha256=record['negative_sha256'],
                full_tool_top10_overlap=len(top&original_top)/10.,**{'latent_'+k:v for k,v in latent.items()},
                **{'score_'+k:v for k,v in score.items()})
            if method.endswith('_norm_matched') and latent['cosine'] is not None:
                assert abs(latent['restoration']-(2*latent['cosine']-1))<1e-10
            rows.append(row)
    for name,values in [(split+'_per_case.jsonl',rows),(split+'_negatives.jsonl',sampling)]:
        (out/name).write_text(''.join(json.dumps(row,sort_keys=True,allow_nan=False)+'\n' for row in values))
    metrics=['latent_cosine','latent_angle_degrees','latent_norm_ratio','latent_restoration',
        'score_cosine','score_angle_degrees','score_norm_ratio','score_restoration','full_tool_top10_overlap']
    summary={}
    for method in dict.fromkeys(row['method'] for row in rows):
        selected=[row for row in rows if row['method']==method]
        summary[method]={metric:describe([row[metric] for row in selected]) for metric in metrics}
        for prefix in ('latent','score'):
            values=[row[prefix+'_restoration'] for row in selected if row[prefix+'_restoration'] is not None]
            summary[method][prefix+'_positive_restoration_fraction']=float(np.mean(np.asarray(values)>0)) if values else None
    return dict(users=len(data),logical_method_rows=len(rows),unique_native_users=len({r['case']['user_id'] for r in data}),
        history_length=describe([len(r['case']['history']) for r in data]),
        B_unique_items=describe([len(r['case']['blocks']['B']) for r in data]),methods=summary)


def csv_write(path,rows):
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


ALGEBRA='''The weighted-mean encoder and counterfactual state objectives

Let z_e=(rating_e/5) v_item for warm items and z_e=0 for OOV items. Let n be the full available-history event count, including OOV events.
L_full(u)=1/(2n) sum_e ||u-z_e||^2. Its gradient is u-u_full, so its minimizer is the original mean-encoder state.
The mask loss replaces B-event z_e by zero while preserving n. Its minimizer is u_0=u_full-b, where b=sum_B z_e/n. Thus grad L_full(u_0)=-b. A unit descent step gives u_0+b=u_full exactly.
This equality is algebra, not new empirical evidence. It does not identify the SVD training objective, model-parameter gradients, an influence function of the original model, or the mechanism of the frozen language-model reader.

For d_ij=v_i-v_j and weights a_ij summing to one, the counterfactual BPR state loss is sum a_ij softplus(-u dot d_ij). Its descent direction is sum a_ij sigmoid(-u dot d_ij) d_ij. This direction contains negative-item terms and state-dependent pair weights, whereas b is the original positive weighted sum divided by the history length. There is no general equality.

The counterfactual ridge state loss is 0.5 sum a_ij (u dot d_ij-1)^2 + 0.5 lambda ||u-u_0||^2. Its exact increment is (D.T A D+lambda I)^(-1) D.T A (1-D u_0). Its direction depends on pair curvature and the imposed unit margin.

For any update delta, latent restoration=1-||delta-b||^2/||b||^2. If ||delta||=||b||, this is 2 cosine(delta,b)-1. A norm-matched update must have cosine greater than 0.5 to improve squared state restoration. For candidate scores replace delta,b by V_C delta,V_C b; latent norm matching need not match score norms.

The random and norm-matched controls use the known historical b norm for diagnosis. The BPR/ridge losses add modeling assumptions. Farther from b does not imply lower recommendation quality. Fixed-50 candidate score geometry and top10 agreement quantify recovery of a known tool state/ranking, not relevance or generalization. Old v7/v8 outcomes were previously seen; every v9 observation is post-hoc. No future-target label or rank is inspected or used in sampling, tuning, or measurement.
'''


def render(out,result):
    table=[]
    for name,values in result['evaluation']['methods'].items():
        cols=[name]+[values[k]['mean'] for k in ['latent_cosine','latent_restoration','score_cosine','score_restoration','full_tool_top10_overlap']]
        table.append('<tr>'+''.join('<td>'+html.escape(str(v) if not isinstance(v,float) else f'{v:.6f}')+'</td>' for v in cols)+'</tr>')
    page='''<!doctype html><html><head><meta charset="utf-8"><title>Coverage gradient diagnostic v9</title>
<style>body{font:16px system-ui;max-width:1150px;margin:40px auto;line-height:1.5}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:6px}h1{font-size:26px}</style></head><body>
<h1>Doing an update is not the same as restoring a missing contribution</h1>
<p>Post-hoc, zero-LLM state-geometry pilot: 96 development users select a small fixed grid; 563 previously observed reserve users evaluate it. No held-out targets, target ranks, labels, or recommendation-quality metrics are read. Item embeddings stay fixed.</p>
<p>The original recommender is a weighted mean encoder. Re-inserting the exact removed history contribution restores it by construction. BPR and ridge impose new counterfactual user-state objectives and an unobserved-item negative assumption. They are not the original SVD training loss, a model influence function, or LLM parameter gradients. Distance from the old state does not establish recommendation quality.</p>
<p>Restoration = 1 − squared error / squared missing-contribution norm. Zero is the partial state; one is exact restoration; negatives mean farther from the full-state contribution. Top10 overlap measures reproduction of the original tool ranking, not relevance. Score geometry uses the existing unlabelled fixed 50-item pools.</p>
<table><thead><tr><th>Method</th><th>State cosine</th><th>State restoration</th><th>Score cosine</th><th>Score restoration</th><th>Full-tool top10 overlap</th></tr></thead><tbody>'''+''.join(table)+'''</tbody></table>
<h2>Selected settings</h2><pre>'''+html.escape(json.dumps(result['selection'],indent=2))+'''</pre>
<p>Norm-matched controls use the known historical contribution norm only as a diagnostic. Their state restoration equals 2 cosine − 1. A selected grid endpoint is only the best tried value; no grid extension was made after evaluation.</p>
<p><a href="results.json">Full results</a> · <a href="protocol.json">Frozen diagnostic protocol</a> · <a href="development_grid.csv">Development grid</a> · <a href="development_selection.json">Frozen selection</a> · <a href="algebra.txt">Derivation and boundaries</a></p></body></html>'''
    (out/'index.html').write_text(page)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ROOT/'reports/coverage_mechanism_v9/gradients')
    parser.add_argument('--self-test-only',action='store_true');args=parser.parse_args()
    tests=self_tests()
    if args.self_test_only:print(json.dumps(tests));return
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    spec=protocol();freeze(out/'protocol.json',spec);write(out/'self_tests.json',tests)
    with np.load(CHECKPOINT,allow_pickle=False) as loaded:
        if str(loaded['kind'])!='cf_svd':raise ValueError('Unexpected checkpoint kind')
        ids=loaded['item_ids'].tolist();embeddings=np.asarray(loaded['embeddings'],dtype=np.float64)
    tool=SimpleNamespace(item_ids=ids,index={item:i for i,item in enumerate(ids)},embeddings=embeddings)
    metadata=read(ITEMS);domains={}
    for item in sorted(ids):domains.setdefault(metadata[item]['domain'],[]).append(item)
    development_cases=read(PREP/'development.json')
    if len(development_cases)!=96:raise ValueError('Development count changed')
    development=[pair_data(case,tool,domains) for case in development_cases]
    chosen,grid=choose_development(development)
    selection=dict(schema='coverage-gradient-v9-selection-1',protocol_sha256=sha(out/'protocol.json'),
        selection_input='Historical B state only, development96; candidate-score geometry excluded',chosen=chosen,grid=grid)
    freeze(out/'development_selection.json',selection);csv_write(out/'development_grid.csv',grid)
    # Evaluation cases are parsed only after the protocol and dev-only choice are frozen.
    evaluation_cases=read(PREP/'confirmation_reserve.json')
    if len(evaluation_cases)!=563:raise ValueError('Evaluation count changed')
    all_users=[case['user_id'] for case in development_cases+evaluation_cases]
    if len(set(all_users))!=659:raise ValueError('Native users overlap or are duplicated')
    evaluation=[pair_data(case,tool,domains) for case in evaluation_cases]
    result=dict(schema='coverage-gradient-v9-results-1',status='completed_posthoc_geometry_only',
        protocol_sha256=sha(out/'protocol.json'),selection_sha256=sha(out/'development_selection.json'),
        model=dict(kind='cf_svd',fixed_item_count=len(ids),latent_dimension=embeddings.shape[1]),
        cost=dict(LLM_calls=0,LLM_input_tokens=0,LLM_output_tokens=0,new_item_training=0),
        label_access=False,selection=chosen,
        development=evaluate(development,tool,chosen,'development',out),
        evaluation=evaluate(evaluation,tool,chosen,'evaluation',out),
        interpretation_boundaries=spec['interpretation'],negative_assumption=spec['negatives']['assumption'])
    write(out/'results.json',result);(out/'algebra.txt').write_text(ALGEBRA);render(out,result)
    artifacts=sorted(p for p in out.iterdir() if p.is_file() and p.name!='DONE.json')
    write(out/'DONE.json',dict(status=result['status'],artifact_sha256={p.name:sha(p) for p in artifacts},
        development_users=96,evaluation_users=563,label_access=False,LLM_calls=0))
    print(json.dumps(dict(status=result['status'],output=str(out),selection=chosen,
        evaluation={name:{k:v[k]['mean'] for k in ('latent_cosine','latent_restoration','score_cosine','score_restoration','full_tool_top10_overlap')} for name,v in result['evaluation']['methods'].items()}),indent=2))


if __name__=='__main__':main()
