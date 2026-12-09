#!/usr/bin/env python3
"""Paired exploratory E3 results; immutable old baselines, real token ledger."""
import argparse,csv,hashlib,html,json,sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from report_attribution import boot,holm,html_table
from personal_rec.run import digest
from personal_rec.metrics import ranking_metrics
from personal_rec.constrained import UniqueRankingGrammar
import numpy as np

READERS=['qwen3b','qwen7b']
NEW=['recent_facts64','retrieved_facts64','recent_facts128','retrieved_facts128','retrieved_prose128','retrieved_summary128','wrong_retrieved_facts128']
OLD=['cf_minmax_none','cf_minmax_correct']
COMPARISONS=[('retrieved_facts128','cf_minmax_none'),('retrieved_facts128','cf_minmax_correct'),('retrieved_facts128','wrong_retrieved_facts128'),('retrieved_summary128','retrieved_facts128'),('retrieved_prose128','retrieved_facts128'),('retrieved_facts64','recent_facts64'),('retrieved_facts128','recent_facts128'),('retrieved_facts128','retrieved_facts64'),('recent_facts128','recent_facts64')]

def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def csvwrite(p,rows):
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def plot_effects(contrasts,out):
 import os
 os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'.mplconfig'))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 labels=['Facts - no memory','Facts - old summary','Facts - wrong facts','Re-summary - same facts','Prose - same facts','Retrieval - recent (64)','Retrieval - recent (128)','128 - 64 (retrieval)','128 - 64 (recent)']
 fig,axes=plt.subplots(1,2,figsize=(11.5,5.6),sharex=True,sharey=True)
 for ax,reader in zip(axes,READERS):
  chosen=[c for c in contrasts if c['reader']==reader and c['history_group']=='all' and c['metric']=='ndcg_at_10']
  for i,c in enumerate(chosen):
   ax.errorbar(c['mean'],i,xerr=[[max(0,c['mean']-c['ci_low'])],[max(0,c['ci_high']-c['mean'])]],fmt='o',color='#087e8b',capsize=3)
  ax.axvline(0,color='gray',ls='--',lw=1);ax.set_title(reader);ax.set_xlabel('Paired change in sampled NDCG@10');ax.set_yticks(range(len(labels)),labels);ax.grid(axis='x',alpha=.2)
 axes[0].invert_yaxis();fig.suptitle('E3: same 64 development users; 95% paired bootstrap intervals')
 fig.tight_layout();dest=out/'figures';dest.mkdir(exist_ok=True)
 for ext in ['pdf','png']:fig.savefig(dest/f'memory_effects.{ext}',bbox_inches='tight',dpi=210)
 plt.close(fig)
def main():
 p=argparse.ArgumentParser();p.add_argument('--prepared',default='runs/mechanism_v2/prepared_e3');p.add_argument('--run-dir',default='runs/mechanism_v2/e3');p.add_argument('--output',default='reports/mechanism_v2/e3');a=p.parse_args()
 prepared=Path(a.prepared);run=Path(a.run_dir);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained('data/models/Qwen2.5-3B-Instruct',local_files_only=True)
 cases=json.loads((prepared/'cases.json').read_text());manifest=json.loads((prepared/'manifest.json').read_text())
 assert digest(cases)==manifest['cases_sha256'];index={(c['request_id'],c['method']):c for c in cases}
 assert len(index)==448 and set(c['method'] for c in cases)==set(NEW)
 old=Path('runs/attribution_v1');oldcases={(c['request_id'],c['method']):c for c in json.loads((old/'prepared/cases.json').read_text())}
 direct=json.loads((old/'prepared/direct_results.json').read_text());rows=[];files=[];ledger={};seen=set()
 for reader in READERS:
  physical={}
  for root,methods,new in [(old,OLD,False),(run,NEW,True)]:
   paths=sorted((root/reader).glob('shard_*/results.json'));assert len(paths)==2
   configs=[]
   for path in paths:
    assert (path.parent/'DONE.json').exists()
    config=json.loads((path.parent/'config.json').read_text());configs.append(config)
    assert config['model']['dtype']=='torch.bfloat16'
    files.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    calls=[json.loads(line) for line in (path.parent/'calls.jsonl').read_text().splitlines() if line]
    if new:
     for c in calls:
      pk=(path.parent.name,c['call_id']);assert pk not in physical;physical[pk]=c
    for r in json.loads(path.read_text()):
     if r['method'] not in methods:continue
     key=(r['request_id'],r['method']);unique=(reader,*key);assert unique not in seen;seen.add(unique)
     c=(index if new else oldcases)[key];row=dict(c);row.update(r)
     assert len(row['ranking'])==len(set(row['ranking']))==10 and set(row['ranking'])<=set(c['visible_ids'])
     for k,v in ranking_metrics(row['ranking'],row['target_id'],10).items():assert abs(v-row[k])<1e-12
     call=json.loads((path.parent/'call_cache'/f"{row['call_id']}.json").read_text())
     prompt=tok.apply_chat_template(c['messages'],tokenize=False,add_generation_prompt=True)
     assert call['prompt']==prompt
     assert len(tok.encode(prompt,add_special_tokens=False))==row['input_tokens']==call['input_tokens']
     assert len(call['output_token_ids'])==row['output_tokens']==call['output_tokens']
     UniqueRankingGrammar(tok,c['allowed_aliases'],10).validate(call['output_token_ids'])
     assert json.loads(call['text'])==row['output_aliases'] and row['total_tokens']==row['input_tokens']+row['output_tokens']
     row['group']='1-4' if row['target_history_length']<5 else '5+'
     if new:
      base=oldcases[row['request_id'],'cf_minmax_correct']
      for k in ['visible_ids','allowed_aliases','alias_to_item','visible_scores','target_id','target_timestamp','history_sha256','candidates_sha256']:assert c[k]==base[k],(key,k)
      assert c['messages'][0]==base['messages'][0]
      assert c['messages'][1]['content'].split('\nCandidates:\n')[1]==base['messages'][1]['content'].split('\nCandidates:\n')[1]
      assert (path.parent.name,row['call_id']) in physical
     rows.append(row)
   if new:
    for cfg in configs:assert {k:v for k,v in cfg['model'].items() if k!='device'}==oldmodel
   else:oldmodel={k:v for k,v in configs[0]['model'].items() if k!='device'}
  assert 0<len(physical)<=448
  ledger[reader]={'logical_new_rows':448,'physical_calls':len(physical),'distinct_prompt_call_ids':len({c['call_id'] for c in physical.values()}),'input_tokens':sum(c['input_tokens'] for c in physical.values()),'output_tokens':sum(c['output_tokens'] for c in physical.values()),'policy':'Calls counted per shard ledger, identical prompts reused within shard; condition quality/cost uses logical requests.'}
 assert len(rows)==1152
 for r in direct:r.update(reader='backend',group='1-4' if r['target_history_length']<5 else '5+')
 summary=[]
 for reader in READERS+['backend']:
  for group in ['all','1-4','5+']:
   for method in (OLD+NEW if reader!='backend' else ['cf_direct']):
    part=[r for r in rows+direct if r['reader']==reader and r['method']==method and (group=='all' or r['group']==group)]
    assert len(part)==(64 if group=='all' else 32)
    s={'reader':reader,'method':method,'history_group':group,'users':len(part)}
    for k in ['ndcg_at_10','recall_at_10','input_tokens','output_tokens','total_tokens','memory_payload_tokens','memory_build_input','memory_build_output','memory_update_input','memory_update_output']:
     s[k]=float(np.mean([r.get(k,0) for r in part]))
    s['query_conditioned_compression_tokens']=s['memory_build_input']+s['memory_build_output'] if method=='retrieved_summary128' else 0.
    s['end_to_end_query_llm_tokens']=s['total_tokens']+s['query_conditioned_compression_tokens']
    summary.append(s)
 contrasts=[]
 for reader in READERS:
  ri={(r['request_id'],r['method']):r for r in rows if r['reader']==reader}
  for group in ['all','1-4','5+']:
   ids=sorted({r['request_id'] for r in rows if r['reader']==reader and (group=='all' or r['group']==group)})
   for a1,b in COMPARISONS:
    for metric in ['ndcg_at_10','recall_at_10']:
     c={'reader':reader,'history_group':group,'a':a1,'b':b,'metric':metric}
     c.update(boot([ri[i,a1][metric]-ri[i,b][metric] for i in ids],4000,json.dumps(c,sort_keys=True),True));contrasts.append(c)
   for metric in ['ndcg_at_10','recall_at_10']:holm([c for c in contrasts if c['reader']==reader and c['history_group']==group and c['metric']==metric])
 writer=prepared.parent/'writer';wc=[json.loads(line) for line in (writer/'calls.jsonl').read_text().splitlines() if line]
 assert 0<len(wc)==len({c['call_id'] for c in wc})<=64
 ledger['writer']={'logical_memories':64,'physical_calls':len(wc),'input_tokens':sum(c['input_tokens'] for c in wc),'output_tokens':sum(c['output_tokens'] for c in wc),'truncated_outputs':sum(m['hit_output_cap'] for m in json.loads((writer/'memories.json').read_text()))}
 audit={'complete':True,'new_reader_rows':896,'new_reader_physical_calls':sum(ledger[r]['physical_calls'] for r in READERS),'new_writer_calls':len(wc),'reused_baseline_rows':256,'users':64,'scope':'Previously inspected development users. Fixed sampled CF20; memory caps are not fixed total budgets. No noninferiority or confirmation claim.','files':files,'cases_sha256':digest(cases),'checks':'Recomputed ranking metrics, actual input/output tokens and grammar; frozen candidate IDs/order/scores/system; reader model identity equals baseline; exact complete call ledger.'}
 csvwrite(out/'summary.csv',summary);dump(out/'contrasts.json',contrasts);dump(out/'costs.json',ledger);dump(out/'audit.json',audit)
 allrows=[s for s in summary if s['history_group']=='all'];mainc=[dict(c,interval=f"[{c['ci_low']:.4f}, {c['ci_high']:.4f}]") for c in contrasts if c['history_group']=='all' and c['metric']=='ndcg_at_10']
 body='<html lang="zh-CN"><meta charset="utf-8"><title>E3 memory mechanism</title><style>body{max-width:1180px;margin:40px auto;font:15px/1.65 system-ui;padding:20px}table{border-collapse:collapse;font-size:12px}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:right}.scroll{overflow:auto}img{max-width:100%}</style><h1>具体行为证据、摘要与身份：E3 开发实验</h1><p>64位真实用户，七个新条件，两个BF16 reader；896次新重排、64次新摘要。候选成员、顺序、分数、模型及合法输出协议均固定。事实按近期或与全部20候选的最大TF-IDF相似度选择，禁止用留出目标单独查询。对照复用原冻结基线。</p><p>64/128是记忆payload上限，实际总输入不完全相等；因此这些结果不是相同总token预算的优劣证明。facts/prose含完全相同的事件；片段摘要只使用同一批retrieved_facts128。wrong facts复用预先冻结、时间合法的同领域donor，并针对接收者同一20候选检索。所有用户已经多次观察，置信区间及Holm校正仍为探索性。</p>'
 body=body.replace('896次新重排、64次新摘要',f"896条重排结果（{audit['new_reader_physical_calls']}次实际生成）、64条新摘要（{len(wc)}次实际生成）")
 body+=html_table(allrows,[(k,k) for k in ['reader','method','users','ndcg_at_10','recall_at_10','input_tokens','output_tokens','memory_payload_tokens','memory_build_input','memory_build_output','end_to_end_query_llm_tokens']])
 body+='<h2>事先列定的配对比较</h2>'+html_table(mainc,[(k,k) for k in ['reader','a','b','mean','interval','p_holm']])
 body+='<p>95%用户配对bootstrap，4000次；每reader/metric/history组内九个比较Holm校正。两组分别显著/不显著不能作为组间交互证据。</p><h2>历史长度分层</h2>'+html_table([s for s in summary if s['history_group']!='all'],[(k,k) for k in ['reader','history_group','method','ndcg_at_10','recall_at_10','total_tokens']])
 body+='<h2>成本与复跑</h2><p>事实序列化无LLM构建/更新token，但有CPU检索开销。retrieved_summary128按当前候选选择证据，属于查询时证据压缩，不能默认作为持久记忆摊销：每请求需把writer input+output算入end_to_end_query_llm_tokens。原始字段memory_build仍保留运行日志格式，其时机在此明确区分。旧全历史摘要保留持久构建/更新成本。没有测量未来更新或跨查询证据复用。selection_seconds包含多种条件的准备，不是单一在线方法延迟；生成时间只计模型推理，不能替代端到端延迟。64/128整事件greedy选择不保证事件集合严格嵌套，不能解释成仅添加同一证据的tokens。</p><pre>'+html.escape(json.dumps(ledger,indent=2))+'</pre><p><a href="summary.csv">结果CSV</a> · <a href="contrasts.json">全部比较</a> · <a href="audit.json">审计</a> · <a href="costs.json">调用台账</a></p></html>'
 plot_effects(contrasts,out)
 body=body.replace('<h2>事先列定的配对比较</h2>','<h2>事先列定的配对比较</h2><img src="figures/memory_effects.png" alt="E3 paired memory effects">')
 (out/'results.html').write_text(body)
 print(json.dumps({'complete':True,'logical_reader_rows':896,'physical_reader_calls':audit['new_reader_physical_calls'],'physical_writer_calls':len(wc),'output':str(out)},indent=2))
if __name__=='__main__':main()
