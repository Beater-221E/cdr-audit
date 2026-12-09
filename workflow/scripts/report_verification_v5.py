#!/usr/bin/env python3
"""Completed-run confirmation: paired users and a fixed two-hypothesis family."""
import argparse,csv,hashlib,html,json,sys
from collections import Counter,defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.vendor'))
import numpy as np
from personal_rec.run import digest
from personal_rec.metrics import ranking_metrics
from personal_rec.constrained import UniqueRankingGrammar
PAIRS=('AA','AB','BA','BB');MODES=('aligned','permuted_1701','permuted_1702','permuted_1703')
METRICS=('ndcg_at_10','recall_at_10')
def read(p):return json.loads(Path(p).read_text())
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def csvwrite(p,rows):
    if not rows:return
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def summary_stats(d,label,nboot,nsign=0):
    d=np.asarray(d,dtype=float);rng=np.random.default_rng(int(sha(label)[:12],16));n=len(d);means=[]
    for start in range(0,nboot,512):means.extend(d[rng.integers(0,n,size=(min(512,nboot-start),n))].mean(axis=1).tolist())
    lo,hi=np.quantile(means,[.025,.975]);out=dict(users=n,mean=float(d.mean()),ci_low=float(lo),ci_high=float(hi),bootstrap_replicates=nboot)
    if nsign:
        nz=d[d!=0];observed=abs(float(d.sum()));extreme=0
        for start in range(0,nsign,512):
            signs=rng.integers(0,2,size=(min(512,nsign-start),len(nz)),dtype=np.int8)*2-1
            extreme+=int(np.count_nonzero(np.abs((signs*nz).sum(axis=1))>=observed-1e-12))
        out.update(p_two_sided=(extreme+1)/(nsign+1),signflip_replicates=nsign)
    return out
def holm(rows):
    ordered=sorted(rows,key=lambda r:r['p_two_sided']);last=0.
    for k,r in enumerate(ordered):last=max(last,min(1.,r['p_two_sided']*(len(rows)-k)));r['p_holm']=last;r['family_size']=len(rows)
def table(rows,columns):
    def fmt(v):return f'{v:.5f}' if isinstance(v,float) else str(v)
    return '<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in columns)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(fmt(r.get(k,'')))+'</td>' for k in columns)+'</tr>' for r in rows)+'</table>'
def preflight(run,cases):
    paths={};missing=[]
    for reader,pairs in [('qwen7b',PAIRS),('vicuna7b',('AB',))]:
        shards=sorted((run/reader).glob('shard_*'));paths[reader]=shards
        if not shards:missing.append(str(run/reader)+' has no shards');continue
        configs=[]
        for shard in shards:
            for name in ('DONE.json','config.json','results.json','calls.jsonl'):
                if not (shard/name).exists():missing.append(str(shard/name))
            if (shard/'config.json').exists():configs.append(read(shard/'config.json'))
        if len(configs)!=len(shards):continue
        n=configs[0]['args']['shards']
        if len(shards)!=n or {c['args']['shard'] for c in configs}!=set(range(n)):missing.append(reader+' incomplete shard indices')
        expected=[c for c in cases if c['order_source']+c['score_source'] in pairs]
        if sum(c['selected_rows'] for c in configs)!=len(expected):missing.append(reader+' selected row count mismatch')
    if missing:raise RuntimeError('Refusing partial inference report before reading outcomes: '+str(missing))
    return paths
def load_complete(run,prepared,cases,paths):
    from transformers import AutoTokenizer
    index={(c['request_id'],c['method']):c for c in cases};rows=[];costs=[];audits=[]
    for reader,shards in paths.items():
        found=set();model=None;logical_in=logical_out=physical_in=physical_out=physical_calls=0;seconds=0.
        for shard in shards:
            config=read(shard/'config.json');done=read(shard/'DONE.json');data=read(shard/'results.json')
            args=config['args'];selected=[c for c in cases if c['request_index']%args['shards']==args['shard'] and (not args.get('methods') or c['method'] in args['methods']) and (args.get('limit_requests') is None or c['request_index']<args['limit_requests'])]
            assert config['selected_cases_sha256']==done['selected_cases_sha256']==digest(selected)
            assert config['cases_sha256']==digest(cases) and done['results_sha256']==digest(data)
            assert done['rows']==len(data)==len(selected)
            if model is None:model=config['model']
            assert model==config['model']
            overlay=shard/'model_template_overlay'
            tokenizer=AutoTokenizer.from_pretrained(str(overlay if overlay.exists() else ROOT/'data/models/Qwen2.5-7B-Instruct'),local_files_only=True)
            calls=[json.loads(line) for line in (shard/'calls.jsonl').read_text().splitlines() if line]
            callmap={c['call_id']:c for c in calls};assert len(callmap)==len(calls)==done['actual_calls']
            assert sum(c['input_tokens'] for c in calls)==done['actual_input_tokens']
            assert sum(c['output_tokens'] for c in calls)==done['actual_output_tokens']
            physical_in+=done['actual_input_tokens'];physical_out+=done['actual_output_tokens'];physical_calls+=len(calls);seconds+=done['physical_seconds']
            assert abs(sum(c['elapsed_seconds'] for c in calls)-done['physical_seconds'])<1e-5
            grammar_cache={};shardkeys=set()
            for r in data:
                key=(r['request_id'],r['method']);assert key not in found;found.add(key);shardkeys.add(key);c=index[key]
                assert r['case_sha256']==digest(c) and r['user_id']==c['user_id'] and r['target_id']==c['target_id']
                call=callmap[r['call_id']];assert call==read(shard/'call_cache'/(r['call_id']+'.json'))
                prompt=tokenizer.apply_chat_template(c['messages'],tokenize=False,add_generation_prompt=True)
                assert call['prompt']==prompt and call['prompt_sha256']==r['prompt_sha256']==sha(prompt)
                assert len(tokenizer.encode(prompt,add_special_tokens=False))==call['input_tokens']==r['input_tokens']
                aliases=tuple(c['allowed_aliases'])
                if aliases not in grammar_cache:grammar_cache[aliases]=UniqueRankingGrammar(tokenizer,list(aliases),10)
                parsed=grammar_cache[aliases].validate(call['output_token_ids'])
                assert parsed==json.loads(call['text'])==r['output_aliases'] and len(set(parsed))==10
                ranking=[c['alias_to_item'][alias] for alias in parsed];assert ranking==r['ranking']
                assert call['output_tokens']==len(call['output_token_ids'])==r['output_tokens']
                assert r['total_tokens']==r['input_tokens']+r['output_tokens']
                metrics=ranking_metrics(ranking,c['target_id'],10)
                for metric in METRICS:assert abs(metrics[metric]-r[metric])<1e-12
                assert r['target_visible']==(c['target_id'] in c['visible_ids'])
                row={k:r[k] for k in ('request_id','user_id','method','target_domain','target_history_length','target_visible','input_tokens','output_tokens','total_tokens','ranking')}
                row.update(reader=reader,**metrics);rows.append(row)
            assert shardkeys=={(c['request_id'],c['method']) for c in selected}
            assert sum(r['input_tokens'] for r in data)==done['logical_input_tokens'] and sum(r['output_tokens'] for r in data)==done['logical_output_tokens']
            logical_in+=done['logical_input_tokens'];logical_out+=done['logical_output_tokens']
            audits.append(dict(reader=reader,shard=str(shard),rows=len(data),cases_sha256=config['selected_cases_sha256'],results_sha256=done['results_sha256']))
        expected={(c['request_id'],c['method']) for c in cases if reader=='qwen7b' or c['order_source']+c['score_source']=='AB'}
        assert found==expected
        costs.append(dict(reader=reader,logical_requests=len(found),logical_input_tokens=logical_in,logical_output_tokens=logical_out,physical_calls=physical_calls,physical_input_tokens=physical_in,physical_output_tokens=physical_out,physical_inference_seconds=seconds,memory_build_tokens=0,memory_update_tokens=0))
    direct=read(prepared/'direct_results.json')
    for r in direct:
        metrics=ranking_metrics(r['ranking'],r['target_id'],10)
        for metric in METRICS:assert abs(metrics[metric]-r[metric])<1e-12
        rows.append(dict(r,reader='direct'))
    return rows,costs,audits
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/verification_v5/llm');p.add_argument('--prepared',default='runs/verification_v5/llm/prepared');p.add_argument('--output',default='reports/verification_v5/results');p.add_argument('--bootstrap',type=int,default=20000);p.add_argument('--signflip',type=int,default=100000);a=p.parse_args()
    assert a.bootstrap>=20000 and a.signflip>=100000
    run=Path(a.run);prepared=Path(a.prepared);cases=read(prepared/'cases.json');manifest=read(prepared/'manifest.json')
    assert (prepared/'DONE.json').exists() and manifest['cases_sha256']==digest(cases)
    paths=preflight(run,cases);rows,costs,audits=load_complete(run,prepared,cases,paths)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    ids=sorted({c['request_id'] for c in cases});assert len(ids)==800
    by={(r['reader'],r['method'],r['request_id']):r for r in rows};assert len(by)==len(rows)
    summaries=[];groups=defaultdict(list)
    for r in rows:
        cohorts=('all','domain:'+r['target_domain'],'history:'+('1-4' if r['target_history_length']<=4 else '5+'))
        if r['target_visible']:cohorts+=('target_visible_only',)
        for cohort in cohorts:groups[r['reader'],r['method'],cohort].append(r)
    for (reader,method,cohort),group in sorted(groups.items()):
        result=dict(reader=reader,method=method,cohort=cohort,users=len(group))
        for name in (*METRICS,'input_tokens','output_tokens','total_tokens'):result[name]=float(np.mean([r[name] for r in group]))
        result['cf20_target_coverage']=float(np.mean([r['target_visible'] for r in group]))
        summaries.append(result)
    def vector(reader,pair,mode,metric):return np.array([by[reader,'v5_'+pair+'_'+mode,i][metric] for i in ids])
    primary=[];secondary=[]
    for reader,pairs in [('qwen7b',PAIRS),('vicuna7b',('AB',))]:
        for metric in METRICS:
            deltas={pair:vector(reader,pair,'aligned',metric)-sum(vector(reader,pair,m,metric) for m in MODES[1:])/3 for pair in pairs}
            definitions={'H1_AB_alignment':deltas['AB']}
            if reader=='qwen7b':definitions['H2_alignment_x_provenance']=(deltas['AB']+deltas['BA']-deltas['AA']-deltas['BB'])/2
            for name,d in definitions.items():
                is_primary=reader=='qwen7b' and metric=='ndcg_at_10'
                record=dict(reader=reader,contrast=name,metric=metric,scope='primary_Holm2' if is_primary else 'secondary',**summary_stats(d,reader+name+metric,a.bootstrap,a.signflip if is_primary or (reader=='vicuna7b' and metric=='ndcg_at_10') else 0))
                (primary if is_primary else secondary).append(record)
            for pair in pairs:
                if pair!='AB':secondary.append(dict(reader=reader,contrast=pair+'_alignment',metric=metric,scope='secondary',**summary_stats(deltas[pair],reader+pair+metric,a.bootstrap)))
    holm(primary)
    baselines=[]
    for reader in ('qwen7b','vicuna7b'):
        for method in ('cf_visible20','sasrec_visible20','rrf60_visible20','mean_minmax_visible20','mean_rank_visible20','popularity_visible20','content_visible20'):
            for metric in METRICS:
                d=vector(reader,'AB','aligned',metric)-np.array([by['direct',method,i][metric] for i in ids])
                baselines.append(dict(reader=reader,contrast='AB_aligned_minus_'+method,metric=metric,scope='secondary_utility',**summary_stats(d,reader+method+metric,a.bootstrap)))
    token_deltas={}
    for reader,pairs in [('qwen7b',PAIRS),('vicuna7b',('AB',))]:
        counts=Counter()
        for pair in pairs:
            for mode in MODES[1:]:
                for i in ids:counts[by[reader,'v5_'+pair+'_'+mode,i]['input_tokens']-by[reader,'v5_'+pair+'_aligned',i]['input_tokens']]+=1
        token_deltas[reader]=dict(counts)
    decisions={}
    for r in primary:decisions[r['contrast']]='supported positive direction' if r['mean']>0 and r['p_holm']<.05 else 'significant opposite direction' if r['mean']<0 and r['p_holm']<.05 else 'not established'
    utility=[r for r in baselines if r['reader']=='qwen7b' and r['metric']=='ndcg_at_10' and r['contrast'] in ('AB_aligned_minus_rrf60_visible20','AB_aligned_minus_sasrec_visible20')]
    decisions['utility']='Secondary nominal intervals above both tools; separate confirmation still needed.' if all(r['ci_low']>0 for r in utility) else 'No consistent improvement over both fixed RRF and direct SASRec; do not claim Agent utility.'
    audit=dict(status='passed',users=len(ids),cases_sha256=digest(cases),shards=audits,actual_permutation_input_token_deltas=token_deltas,code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    interpretation={'decisions':decisions,'scope':'Amazon23 new800 shared-native-user cohort; fixed injected50/CF20, all800 denominator. No personal text memory.','statistics':'Two Qwen NDCG hypotheses, paired user mean of three permutations first, Holm2. Unadjusted95pct paired user-bootstrap CIs; other analyses secondary.','limits':['H1 alone does not establish crossed-source-specific benefit.','Negative significant H2 reverses the proposed direction.','No internal-reasoning or dual-memory-complementarity conclusion.','Positive-only/full-period five-core filtering, untimed metadata, first eligible warm target and full-period shared-user selection remain limitations.','Costs cover these frozen inference runs, excluding smoke tests and backend compute.']}
    for name,value in [('primary',primary),('secondary',secondary),('baseline_contrasts',baselines),('summary',summaries),('costs',costs),('audit',audit),('interpretation',interpretation),('logical_results',rows)]:dump(out/(name+'.json'),value)
    for name,value in [('primary',primary),('secondary',secondary),('baseline_contrasts',baselines),('summary',summaries),('costs',costs)]:csvwrite(out/(name+'.csv'),value)
    page='<!doctype html><meta charset="utf-8"><title>Verification v5</title><style>body{font:16px sans-serif;max-width:1400px;margin:32px auto;padding:20px}table{border-collapse:collapse;margin:20px 0}td,th{border:1px solid #ccc;padding:6px;text-align:right}</style><h1>Candidate-text verification</h1><p>'+html.escape(str(interpretation))+'</p>'
    page+='<h2>Primary</h2>'+table(primary,['contrast','mean','ci_low','ci_high','p_two_sided','p_holm','users'])
    page+='<h2>All conditions</h2>'+table([r for r in summaries if r['cohort']=='all'],['reader','method','users','ndcg_at_10','recall_at_10','input_tokens','output_tokens','cf20_target_coverage'])
    page+='<h2>Secondary</h2>'+table(secondary,['reader','contrast','metric','mean','ci_low','ci_high','p_two_sided'])+'<h2>Zero-LLM utility comparisons</h2>'+table(baselines,['reader','contrast','metric','mean','ci_low','ci_high'])
    page+='<h2>Costs</h2>'+table(costs,list(costs[0]))+'<p>Domain/history/visible-only summaries: summary.csv. Full-catalog backend results reported separately.</p>'
    (out/'results.html').write_text(page);print(json.dumps({'primary':primary,'decisions':decisions,'rows':len(rows),'costs':costs},indent=2))
if __name__=='__main__':main()

