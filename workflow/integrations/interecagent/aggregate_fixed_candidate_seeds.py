#!/usr/bin/env python3
"""CPU-only summary: average generation seeds within user, then bootstrap users."""
import argparse, collections, hashlib, html, json, math, random, statistics
from pathlib import Path

ARMS = ('CF_direct', 'no_text', 'recent_history_titles')
METRICS = ('ndcg_at_10', 'recall_at_10')
TOKENS = ('prompt_tokens', 'completion_tokens', 'total_tokens')

def quantile(x, p):
    x = sorted(x); a = p * (len(x)-1); lo = math.floor(a); hi = math.ceil(a)
    return x[lo] + (x[hi]-x[lo]) * (a-lo)

def stats(values, draws):
    if any(x is None for x in values):
        return dict(n_users=len(values), mean=None, ci95=None, unknown_users=sum(x is None for x in values))
    b = [statistics.mean(values[i] for i in d) for d in draws]
    return dict(n_users=len(values), mean=statistics.mean(values), ci95=[quantile(b,.025), quantile(b,.975)])

def flatten(user):
    out = {}
    for arm in ARMS:
        m = user['methods'][arm]
        for policy in ('strict','raw','posthoc'):
            q = m['raw'] if arm == 'CF_direct' else (m['posthoc_serialization_audit']['quality'] if policy == 'posthoc' else m[policy])
            for metric in METRICS: out[f'{policy}/{metric}/{arm}'] = q[metric]
        out[f'valid/{arm}'] = m['valid']
        out[f'exposed_unique/{arm}'] = m['exposed_unique']
        out[f'exact_CF_order/{arm}'] = 1 if arm == 'CF_direct' else int(m['posthoc_serialization_audit']['order_equals_CF_top10'])
        usage = m['cost'].get('exact_usage')
        for t in TOKENS: out[f'tokens/{t}/{arm}'] = usage[t] if usage is not None else None
    for policy in ('strict','raw','posthoc'):
        for metric in METRICS:
            c,a0,at = [out[f'{policy}/{metric}/{a}'] for a in ARMS]
            for key,value in dict(delta=at-a0,below_CF=min(at,c)-min(a0,c),above_CF=max(at-c,0)-max(a0-c,0)).items():
                out[f'paired/{policy}/{metric}/{key}'] = value
    for t in TOKENS:
        a0,at = [out[f'tokens/{t}/{a}'] for a in ARMS[1:]]
        out[f'paired/tokens/{t}'] = None if a0 is None or at is None else at-a0
    return out

def summarize(users, reps, seed):
    n=len(users); rng=random.Random(seed)
    draws=[[rng.randrange(n) for _ in range(n)] for _ in range(reps)]
    return dict(n_users=n, statistics={k:stats([u['seed_means'][k] for u in users],draws) for k in users[0]['seed_means']})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed-report',action='append',default=[],metavar='SEED=RESULTS_JSON')
    p.add_argument('--reference',type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--bootstrap',type=int,default=10000)
    p.add_argument('--bootstrap-seed',type=int,default=20261111)
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if args.self_test:
        s=summarize([{'seed_means':{'v':0.0}},{'seed_means':{'v':1.0}}],5000,1)
        assert s['n_users']==2 and s['statistics']['v']['mean']==.5
        assert stats([None,1],[[0,1]])['mean'] is None
        print('{"self_test":"passed","synthetic_only":true}'); return
    assert len(args.seed_report)>=2 and args.output and args.bootstrap>=5000
    reports=[]; provenance=[]; seeds=set(); engines=set(); inputs=[]; source_hashes=set()
    for spec in args.seed_report:
        seed_s,name=spec.split('=',1); seed=int(seed_s); path=Path(name).resolve()
        assert seed not in seeds; seeds.add(seed)
        blob=path.read_bytes(); r=json.loads(blob)
        assert r['status']=='completed_exploratory_analysis'
        event_paths=[Path(x) for x in r['input_sha256'] if x.endswith('/events.jsonl')]
        assert len(event_paths)==1
        mp=event_paths[0].parent/'manifest.json'; mb=mp.read_bytes(); m=json.loads(mb)
        assert hashlib.sha256(mb).hexdigest()==r['input_sha256'][str(mp)]
        engine=m['arguments']['engine']; engines.add(engine); inputs.append(m['input_hashes']); source_hashes.add(m['source_sha256'])
        event_seeds=collections.Counter()
        for line in event_paths[0].read_text().splitlines():
            e=json.loads(line)
            if e.get('event')=='llm_client_start': event_seeds[str(e['parameters'].get('seed'))]+=1
        assert event_seeds and set(event_seeds)=={str(seed)}, ('actual_client_payload_seed_mismatch',event_seeds,seed)
        provenance.append(dict(generation_seed=seed,run_id=r['run_id'],analysis_path=str(path),analysis_sha256=hashlib.sha256(blob).hexdigest(),run_manifest=str(mp),run_manifest_sha256=hashlib.sha256(mb).hexdigest(),engine=engine,runner_source_sha256=m['source_sha256'],analyzer_source_sha256=r['source_sha256'],vendor_commit=m.get('vendor_commit'),input_hashes=m['input_hashes'],actual_client_payload_seed_counts=dict(event_seeds)))
        reports.append(r)
    assert len(engines)==1 and len(source_hashes)==1
    assert all(x==inputs[0] for x in inputs), 'Fixture or CF state changed'
    banks=[{u['user_id']:u for u in r['per_user']} for r in reports]
    ids=set(banks[0]); assert all(set(b)==ids and len(b)==len(r['per_user']) for b,r in zip(banks,reports))
    users=[]
    for uid in sorted(ids):
        us=[b[uid] for b in banks]; first=us[0]
        for u in us[1:]:
            assert all(u[k]==first[k] for k in ('request_id','domain','history_length'))
            assert u['methods']['CF_direct']['raw']==first['methods']['CF_direct']['raw']
        fs=[flatten(u) for u in us]
        avg={k:None if any(f[k] is None for f in fs) else statistics.mean(f[k] for f in fs) for k in fs[0]}
        users.append({k:first[k] for k in ('user_id','request_id','domain','history_length')}|{'seed_means':avg})
    subsets={'all':users,'history<=5':[u for u in users if u['history_length']<=5],'history6-20':[u for u in users if 6<=u['history_length']<=20],'history>20':[u for u in users if u['history_length']>20]}
    subsets.update({'domain:'+d:[u for u in users if u['domain']==d] for d in sorted({u['domain'] for u in users})})
    ref=None if args.reference is None else dict(path=str(args.reference.resolve()),sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest())
    out=dict(schema='fixed_candidate_repeated_seed_analysis_v1',exploratory=True,reused_users=True,no_significance_claim=True,engine=next(iter(engines)),n_users=len(users),seed_count=len(reports),generation_seeds=sorted(seeds),generation_rows=len(users)*len(reports)*2,bootstrap=dict(unit='user after averaging seeds within user',replicates=args.bootstrap,seed=args.bootstrap_seed,interval='percentile95 conditional on observed generation seeds'),decomposition='Signed min/max components computed separately per user and seed before averaging; not from averaged quality.',groups={k:summarize(v,args.bootstrap,args.bootstrap_seed+i) for i,(k,v) in enumerate(subsets.items()) if v},per_seed=[dict(generation_seed=pr['generation_seed'],run_id=r['run_id'],summary=r['groups']['all'],server_cost_audit=r['server_cost_audit']) for pr,r in zip(provenance,reports)],per_user_seed_means=users,provenance=dict(runs=provenance,weights_reference=ref,aggregator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),limits='Sixteen reused users; three seeds are repeated measurements, not48 users. Conditional user-bootstrap is not an equivalence test or full generation uncertainty estimate. Fixed50 pool and CFtop10 exposure; deterministic title memory; official final module is an explanation generator with JSON-adapter instruction conflict. Cached SVD cannot establish online CF latency or end-to-end speedup. Different model sizes are not pooled.')
    s=out['groups']['all']['statistics']
    def fmt(k): return 'unknown' if s[k]['mean'] is None else f"{s[k]['mean']:.6f}"
    parts=["<!doctype html><html lang='en'><meta charset='utf-8'><title>Repeated-seed pilot</title><style>body{font:16px system-ui;max-width:1100px;margin:3em auto;line-height:1.5}td,th{padding:.5em;border:1px solid #ccc}table{border-collapse:collapse}pre{white-space:pre-wrap;word-break:break-word}</style><h1>Repeated-seed fixed-candidate pilot</h1>",'<p>'+html.escape(out['limits'])+'</p>','<p>Strict results retain frozen invalid-as-zero scoring. Posthoc explicit-sequence scores are a separate format audit: no output repair, filling, or rerunning. Formatting loss is not automatically preference-ranking loss.</p>','<table><tr><th>Arm</th><th>Strict NDCG / Recall</th><th>Posthoc NDCG / Recall</th><th>Valid</th><th>Input / output tokens</th></tr>']
    for a in ARMS:
        vals=[a,fmt(f'strict/ndcg_at_10/{a}')+' / '+fmt(f'strict/recall_at_10/{a}'),fmt(f'posthoc/ndcg_at_10/{a}')+' / '+fmt(f'posthoc/recall_at_10/{a}'),fmt(f'valid/{a}'),fmt(f'tokens/prompt_tokens/{a}')+' / '+fmt(f'tokens/completion_tokens/{a}')]
        parts.append('<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in vals)+'</tr>')
    parts.append('</table><p>Memory build/update cost: zero LLM tokens for deterministic recent-target-title serialization. Source history is unused; query costs include memory. No significance claim.</p>')
    for title,key in [('Each seed retained','per_seed'),('User-bootstrap estimates and signed components','groups'),('Model/source/seed provenance','provenance')]: parts.append('<h2>'+title+'</h2><pre>'+html.escape(json.dumps(out[key],ensure_ascii=False,indent=2))+'</pre>')
    parts.append('</html>'); args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'results.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    (args.output/'report.html').write_text(''.join(parts))
    print(json.dumps(dict(status='completed_exploratory_seed_summary',n_users=len(users),seeds=len(reports),output=str(args.output.resolve()))))

if __name__=='__main__': main()
