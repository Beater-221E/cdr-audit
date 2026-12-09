#!/usr/bin/env python3
"""Separate free-form calibration: first 16 frozen users, two conditions, BF16."""
from __future__ import annotations
import argparse, csv, hashlib, importlib.metadata, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.vendor'))
from personal_rec.metrics import parse_ranking, ranking_metrics
from personal_rec.run import digest,dump,append
METHODS=('cf_minmax_none','cf_minmax_correct')
PROTOCOL='attribution-freeform-calibration-v1'
def atomic(path,value):
    tmp=path.with_suffix('.tmp');dump(tmp,value);tmp.replace(path)
def parse(text,allowed,alias_to_item,target):
    try: decoded=json.loads(text.strip())
    except (ValueError,TypeError): decoded=None
    valid=(isinstance(decoded,list) and len(decoded)==10 and all(isinstance(v,str) for v in decoded) and len(set(decoded))==10 and set(decoded)<=set(allowed))
    strict_aliases=decoded if valid else [];partial_aliases=parse_ranking(text,allowed,10)
    strict=[alias_to_item[v] for v in strict_aliases];partial=[alias_to_item[v] for v in partial_aliases]
    return dict(valid_ranking=bool(valid),output_aliases=strict_aliases,ranking=strict,partial_aliases=partial_aliases,partial_ranking=partial,partial_count=len(partial),**ranking_metrics(strict,target,10),**{'partial_'+k:v for k,v in ranking_metrics(partial,target,10).items()})
def failure_flags(text,allowed,output_count):
    flags={'invalid_json':False,'json_not_list':False,'non_string_id':False,'short_list':False,'long_list':False,'duplicates':False,'out_of_pool':False,'output_cap':output_count==96}
    try: decoded=json.loads(text.strip())
    except (ValueError,TypeError):flags['invalid_json']=True;return flags,None
    if not isinstance(decoded,list):flags['json_not_list']=True;return flags,None
    flags['short_list']=len(decoded)<10;flags['long_list']=len(decoded)>10
    strings=[v for v in decoded if isinstance(v,str)]
    flags['non_string_id']=len(strings)!=len(decoded)
    flags['duplicates']=len(set(strings))<len(strings)
    flags['out_of_pool']=any(v not in allowed for v in strings)
    return flags,len(decoded)
def run(a):
    import torch
    from transformers import LogitsProcessor,LogitsProcessorList
    from personal_rec.llm import LocalLLM
    class FiniteLogits(LogitsProcessor):
        def __init__(self,n):self.n=n;self.last_output_ids=[]
        def __call__(self,ids,scores):
            self.last_output_ids=ids[0,self.n:].detach().cpu().tolist()
            if torch.isnan(scores).any() or torch.isposinf(scores).any() or not torch.isfinite(scores).any(dim=-1).all():
                raise FloatingPointError('Non-finite free-form logits; no repair or fallback')
            return scores
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True);(out/'call_cache').mkdir(exist_ok=True)
    all_cases=json.loads((Path(a.prepared)/'cases.json').read_text())
    cases=[c for c in all_cases if c['request_index']<16 and c['method'] in METHODS]
    assert len(cases)==32 and len({c['user_id'] for c in cases})==16
    llm=LocalLLM(a.model_path,a.device,seed=2026,dtype_name='bfloat16')
    assert llm.identity['dtype']=='torch.bfloat16'
    config=dict(protocol=PROTOCOL,reader=a.reader,args=vars(a),selection='request_index < 16; fixed before outcomes; two named conditions',cases_sha256=digest(all_cases),model=llm.identity,max_new_tokens=96,code_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),ROOT/'personal_rec/llm.py')},packages={p:importlib.metadata.version(p) for p in ('torch','transformers','tokenizers','numpy')})
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==config,'Changed resume configuration'
    dump(out/'config.json',config);rows=[]
    for c in cases:
        prompt=llm._render(c['messages']);encoded=llm.tokenizer(prompt,return_tensors='pt',add_special_tokens=False)
        n=int(encoded['input_ids'].shape[-1]);assert n+96<=min(a.budget,llm.context_limit)
        key=digest([PROTOCOL,prompt,llm.identity,96]);path=out/'call_cache'/f'{key}.json';hit=path.exists()
        if hit:call=json.loads(path.read_text())
        else:
            inputs={k:v.to(llm.device) for k,v in encoded.items()};guard=FiniteLogits(n)
            if llm.device.type=='cuda':torch.cuda.synchronize(llm.device)
            start=time.perf_counter();error=None
            try:
                with torch.inference_mode():
                    generated=llm.model.generate(**inputs,max_new_tokens=96,do_sample=False,num_beams=1,pad_token_id=llm.tokenizer.pad_token_id if llm.tokenizer.pad_token_id is not None else llm.tokenizer.eos_token_id,eos_token_id=llm.tokenizer.eos_token_id,use_cache=True,repetition_penalty=1.,logits_processor=LogitsProcessorList([guard]))
                if llm.device.type=='cuda':torch.cuda.synchronize(llm.device)
                ids=generated[0,n:].detach().cpu().tolist()
            except Exception as exc:
                error={'type':type(exc).__name__,'message':str(exc)};ids=guard.last_output_ids
            call=dict(call_id=key,prompt=prompt,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),text=llm.tokenizer.decode(ids,skip_special_tokens=True),input_tokens=n,output_tokens=len(ids),output_token_ids=ids,token_source='tokenizer_actual' if error is None else 'observed_prefix_lower_bound_on_failed_generation',stage='query',max_new_tokens=96,model_identity=llm.identity,elapsed_seconds=time.perf_counter()-start,exception=error,finite_logits_guard=True,protocol=PROTOCOL)
            atomic(path,call);append(out/'calls.jsonl',call)
        row={k:v for k,v in c.items() if k not in ('messages','memory_text')}
        parsed=parse(call['text'],c['allowed_aliases'],c['alias_to_item'],c['target_id'])
        if call['exception']:parsed.update(valid_ranking=False,ranking=[],output_aliases=[],ndcg_at_10=0.,recall_at_10=0.)
        row.update(parsed,reader=a.reader,protocol=PROTOCOL,call_id=key,cache_hit=hit,status='exception' if call['exception'] else 'ok' if parsed['valid_ranking'] else 'invalid',input_tokens=call['input_tokens'],output_tokens=call['output_tokens'],total_tokens=call['input_tokens']+call['output_tokens'],elapsed_seconds=call['elapsed_seconds'],prompt_sha256=call['prompt_sha256'],exception=call['exception'],hit_output_cap=call['output_tokens']==96)
        rows.append(row);atomic(out/'results.json',rows)
        print(json.dumps(dict(reader=a.reader,rows=len(rows),request_index=c['request_index'],method=c['method'],status=row['status'])),flush=True)
        if call['exception']:raise RuntimeError(f'Generation failed; explicit error and observed prefix saved: {path}')
    atomic(out/'DONE.json',dict(rows=len(rows),users=16,valid=sum(r['valid_ranking'] for r in rows),actual_calls_this_invocation=sum(not r['cache_hit'] for r in rows)))
def report(a):
    from report_attribution import boot,html_table
    import numpy as np
    base=Path(a.run_dir);out=Path(a.output);out.mkdir(parents=True,exist_ok=True);main={}
    for reader in ('qwen3b','qwen7b'):
        for path in (base/reader).glob('shard_*/results.json'):
            for row in json.loads(path.read_text()):
                if row['request_index']<16 and row['method'] in METHODS:
                    key=(reader,row['request_id'],row['method']);assert key not in main
                    call=json.loads((path.parent/'call_cache'/f"{row['call_id']}.json").read_text());main[key]=(row,call)
    combined=[];pairs=[];files=[];seen=set();free_count=0;failures=[]
    metrics=('ndcg_at_10','recall_at_10','valid_ranking','input_tokens','output_tokens','total_tokens')
    for reader in ('qwen3b','qwen7b'):
        path=base/'freeform'/reader/'results.json'
        if not path.exists():continue
        free=json.loads(path.read_text());free_count+=len(free)
        files.append(dict(path=str(path),rows=len(free),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for row in free:
            key=(reader,row['request_id'],row['method']);assert key not in seen;seen.add(key)
            assert row['request_index']<16 and row['method'] in METHODS
            if key not in main:
                if a.allow_incomplete:continue
                raise AssertionError(('Missing constrained result',key))
            constrained,call=main[key];free_call=json.loads((path.parent/'call_cache'/f"{row['call_id']}.json").read_text())
            flags,length=failure_flags(free_call['text'],row['allowed_aliases'],row['output_tokens'])
            failures.append(dict(reader=reader,method=row['method'],request_id=row['request_id'],call_id=row['call_id'],valid=row['valid_ranking'],parsed_length=length,partial_count=row['partial_count'],output_tokens=row['output_tokens'],flags=flags))
            assert row['prompt_sha256']==call['prompt_sha256'],('Prompt changed',key)
            assert free_call['input_tokens']==call['input_tokens']
            assert not row['exception'],('Failed generation',key)
            for field in ('model_path','config_sha256','chat_template_sha256','dtype','seed'):
                assert free_call['model_identity'][field]==call['model_identity'][field],(key,field)
            assert call['model_identity']['dtype']=='torch.bfloat16'
            combined.extend((dict(row,decode='freeform_strict'),dict(row,decode='freeform_partial',ndcg_at_10=row['partial_ndcg_at_10'],recall_at_10=row['partial_recall_at_10']),dict(constrained,decode='constrained',valid_ranking=True)))
    summary=[]
    for reader in ('qwen3b','qwen7b'):
        for method in METHODS:
            for mode in ('constrained','freeform_strict','freeform_partial'):
                selected=[r for r in combined if r['reader']==reader and r['method']==method and r['decode']==mode]
                if not selected:continue
                summary.append(dict(reader=reader,method=method,decode=mode,users=len(selected),**{m:float(np.mean([r[m] for r in selected])) for m in metrics}))
            for baseline in ('freeform_strict','freeform_partial'):
                left={r['request_id']:r for r in combined if r['reader']==reader and r['method']==method and r['decode']=='constrained'}
                right={r['request_id']:r for r in combined if r['reader']==reader and r['method']==method and r['decode']==baseline}
                for metric in metrics:
                    differences=[left[k][metric]-right[k][metric] for k in sorted(left.keys()&right.keys())]
                    value=dict(reader=reader,method=method,comparison='constrained minus '+baseline,metric=metric)
                    value.update(boot(differences,2000,json.dumps(value,sort_keys=True)));pairs.append(value)
    matched=len(combined)//3;complete=free_count==matched==64
    if not a.allow_incomplete:assert complete,('Expected 64 paired calls',free_count,matched)
    audit=dict(complete=complete,freeform_calls=free_count,paired_calls=matched,selection='First 16 frozen request indices; cf_minmax_none/correct; not outcome-selected',interpretation='Small exploratory decoding calibration, not E1/E2 primary or independent confirmation',prompt_and_model_identity_equal=True,dtype='bfloat16',max_freeform_new_tokens=96,main_results_unchanged=True,excluded_from_main_1280=True,source_files=files)
    reasons=[]
    for reader in ('qwen3b','qwen7b'):
        for method in ('all',*METHODS):
            selected=[r for r in failures if r['reader']==reader and (method=='all' or r['method']==method)]
            if not selected:continue
            reasons.append(dict(reader=reader,method=method,calls=len(selected),valid=sum(r['valid'] for r in selected),invalid=sum(not r['valid'] for r in selected),**{flag:sum(r['flags'][flag] for r in selected) for flag in selected[0]['flags']}))
    dump(out/'invalid_reasons.json',dict(note='Flags overlap; output_cap is a token-count observation and not itself proof of invalidity. Invalid JSON cannot support structural length/duplicate classification.',summary=reasons,cases=failures))
    dump(out/'summary.json',summary);dump(out/'contrasts.json',pairs);dump(out/'audit.json',audit)
    if summary:
        with (out/'summary.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    body='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>自由输出校准</title><style>body{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:20px}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border-bottom:1px solid #ddd}.scroll{overflow:auto}</style><h1>自由输出与约束输出的小样本校准</h1>'
    body+=f'<p>完整状态：{complete}；{matched}/64 对调用。固定前16位开发用户，两条件、两reader，非效果选择；主实验1280条不含自由输出。</p>'
    body+='<p>同一冻结prompt、同一bf16模型；自由输出最多96 tokens，约束输出只允许十个合法唯一ID。严格主分对非法、不完整、重复或非JSON输出记零；partial只对可解析合法ID去重，不做CF补位。partial不是另一份生成，valid列仍表示原输出的严格有效率。本对照检验输出协议的整体影响，包括约束解码与输出上限，不能当成摘要或模型能力的新结论。</p>'
    body+=html_table(summary,[('reader','Reader'),('method','Condition'),('decode','Decode'),('users','Users'),('ndcg_at_10','NDCG@10'),('recall_at_10','Recall@10'),('valid_ranking','Strict valid'),('input_tokens','Input'),('output_tokens','Output'),('total_tokens','Total')])
    body+='<h2>自由输出失败类型</h2><p>标记可重叠；output cap只表示生成达到96 token，不自动意味着非法。非法JSON无法可靠确定列表长度或重复项。</p>'
    body+=html_table(reasons,[('reader','Reader'),('method','Condition'),('calls','Calls'),('valid','Valid'),('invalid_json','Invalid JSON'),('non_string_id','Non-string ID'),('short_list','Short'),('long_list','Long'),('duplicates','Duplicates'),('out_of_pool','Out of pool'),('output_cap','Cap')])
    shown=[dict(p,interval=f"[{p['ci_low']:.4f}, {p['ci_high']:.4f}]") for p in pairs if p['mean'] is not None and p['metric'] in ('ndcg_at_10','valid_ranking','total_tokens')]
    body+='<h2>用户内配对差异</h2><p>2000次用户bootstrap、95%区间；仅16用户，作为开发诊断。</p>'
    body+=html_table(shown,[('reader','Reader'),('method','Condition'),('comparison','Contrast'),('metric','Metric'),('mean','Difference'),('interval','95% CI')])
    body+='<p><a href="summary.csv">CSV</a> · <a href="contrasts.json">配对统计</a> · <a href="invalid_reasons.json">失败分类</a> · <a href="audit.json">审计</a></p></html>'
    (out/'results.html').write_text(body);print(json.dumps(audit,indent=2))
def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('run');q.add_argument('--prepared',default='runs/attribution_v1/prepared');q.add_argument('--output',required=True);q.add_argument('--model-path',required=True);q.add_argument('--reader',choices=('qwen3b','qwen7b'),required=True);q.add_argument('--device',default='cuda:0');q.add_argument('--budget',type=int,default=2400)
    q=sub.add_parser('report');q.add_argument('--run-dir',default='runs/attribution_v1');q.add_argument('--output',default='reports/attribution_v1/freeform_calibration');q.add_argument('--allow-incomplete',action='store_true')
    a=p.parse_args();run(a) if a.command=='run' else report(a)
if __name__=='__main__':main()
