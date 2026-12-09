#!/usr/bin/env python3
"""Explicitly post-discovery order and identity follow-up, paired development users."""
import csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
from report_attribution import boot,holm,html_table
from personal_rec.metrics import ranking_metrics
from personal_rec.constrained import UniqueRankingGrammar
from personal_rec.run import digest
import numpy as np
READERS=['qwen3b','qwen7b']
NONE='cf_sasrec_minmax_none';FACTS='cf_sasrec_minmax_retrieved_facts128';WRONG='cf_sasrec_minmax_wrong_retrieved_facts128';RANDOM='random_sasrec_minmax_none';OWN='sasrec_sasrec_minmax_none'
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained('data/models/Qwen2.5-3B-Instruct',local_files_only=True)
 run=Path('runs/mechanism_v2');out=Path('reports/mechanism_v2/backend_followup');out.mkdir(parents=True,exist_ok=True)
 prepared=run/'backend_followup/prepared';cases=json.loads((prepared/'cases.json').read_text());ci={(c['request_id'],c['method']):c for c in cases};assert len(ci)==192
 source={c['request_id']:c for c in json.loads((run/'backend_interface/prepared/cases.json').read_text()) if c['method']==NONE}
 rows=[];audit={'logical_new_rows':384,'physical':{},'source_files':[],'prepared_cases_sha256':digest(cases)}
 for reader in READERS:
  oldpaths=sorted((run/'backend_interface'/reader).glob('shard_*/results.json'));assert len(oldpaths)==1
  olddir=oldpaths[0].parent;assert (olddir/'DONE.json').exists()
  old=json.loads(oldpaths[0].read_text());assert len(old)==192
  audit['source_files'].append({'path':str(oldpaths[0]),'sha256':hashlib.sha256(oldpaths[0].read_bytes()).hexdigest(),'reused':True})
  oldmodel=json.loads((olddir/'config.json').read_text())['model'];oldmodel={k:v for k,v in oldmodel.items() if k!='device'}
  rows.extend(old);oldindex={(r['request_id'],r['method']):r for r in old};physical={};new=[]
  paths=sorted((run/'backend_followup'/reader).glob('shard_*/results.json'));assert len(paths)==2
  for p in paths:
   assert (p.parent/'DONE.json').exists();data=json.loads(p.read_text());cfg=json.loads((p.parent/'config.json').read_text());assert {k:v for k,v in cfg['model'].items() if k!='device'}==oldmodel
   audit['source_files'].append({'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
   for line in (p.parent/'calls.jsonl').read_text().splitlines():
    call=json.loads(line);key=(p.parent.name,call['call_id']);assert key not in physical;physical[key]=call
   for r in data:
    c=ci[r['request_id'],r['method']];base=source[r['request_id']];call=json.loads((p.parent/'call_cache'/f"{r['call_id']}.json").read_text())
    assert (p.parent.name,r['call_id']) in physical
    prompt=tok.apply_chat_template(c['messages'],tokenize=False,add_generation_prompt=True)
    assert prompt==call['prompt'];assert len(tok.encode(prompt,add_special_tokens=False))==call['input_tokens']==r['input_tokens']
    assert len(call['output_token_ids'])==call['output_tokens']==r['output_tokens'];UniqueRankingGrammar(tok,c['allowed_aliases'],10).validate(call['output_token_ids'])
    assert len(r['ranking'])==len(set(r['ranking']))==10 and set(r['ranking'])<=set(base['visible_ids'])
    assert set(c['visible_ids'])==set(base['visible_ids']) and c['alias_to_item']==base['alias_to_item']
    assert c['messages'][0]==base['messages'][0]
    def lines(v):return set(v['messages'][1]['content'].split('\nCandidates:\n',1)[1].splitlines())
    assert lines(c)==lines(base)
    if c['method']==WRONG:assert c['visible_ids']==base['visible_ids']
    else:
     assert c['memory_text']==base['memory_text']==''
     original=oldindex[r['request_id'],NONE]
     assert r['input_tokens']==original['input_tokens'] and r['output_tokens']==original['output_tokens']
    for k,v in ranking_metrics(r['ranking'],r['target_id'],10).items():assert abs(v-r[k])<1e-12
    assert r['total_tokens']==r['input_tokens']+r['output_tokens'];new.append(r)
  assert len(new)==192 and len({(r['request_id'],r['method']) for r in new})==192
  rows.extend(new);audit['physical'][reader]={'calls':len(physical),'input_tokens':sum(c['input_tokens'] for c in physical.values()),'output_tokens':sum(c['output_tokens'] for c in physical.values())}
 summary=[];contrasts=[]
 for reader in READERS:
  index={(r['request_id'],r['method']):r for r in rows if r['reader']==reader};ids=sorted({key[0] for key in index});assert len(ids)==64
  for method in [NONE,'cf_sasrec_minmax_correct',FACTS,WRONG,RANDOM,OWN]:
   part=[index[i,method] for i in ids];s={'reader':reader,'method':method,'users':64}
   for k in ['ndcg_at_10','recall_at_10','input_tokens','output_tokens','total_tokens']:s[k]=float(np.mean([r[k] for r in part]))
   summary.append(s)
  for a,b in [(RANDOM,NONE),(OWN,NONE),(RANDOM,OWN),(WRONG,NONE),(FACTS,WRONG),(FACTS,NONE)]:
   for metric in ['ndcg_at_10','recall_at_10']:
    c={'reader':reader,'a':a,'b':b,'metric':metric};c.update(boot([index[i,a][metric]-index[i,b][metric] for i in ids],4000,json.dumps(c,sort_keys=True),True));contrasts.append(c)
  for metric in ['ndcg_at_10','recall_at_10']:holm([c for c in contrasts if c['reader']==reader and c['metric']==metric])
 audit.update(complete=True,rows_including_reused_interface=768,scope='Post-E3 and post-interface discovery follow-up. Same64 inspected users; one fixed permutation and matched donor; exploratory, not independent confirmation.')
 dump(out/'audit.json',audit);dump(out/'contrasts.json',contrasts);dump(out/'summary.json',summary)
 with (out/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 body='<html lang="zh-CN"><meta charset="utf-8"><title>Backend follow-up</title><style>body{max-width:1150px;margin:40px auto;font:15px/1.65 system-ui;padding:20px}table{border-collapse:collapse;font-size:12px}td,th{padding:8px;border-bottom:1px solid #ddd}.scroll{overflow:auto}</style><h1>分数、顺序与错误记忆：探索性后续实验</h1><p>在看到E3和第一批SASRec接口结果后提出，不能当作独立确认。固定原CF20成员、aliases、六位SASRec显示分数、元数据与模型，比较旧CF顺序、原冻结随机顺序、SASRec本身顺序，以及旧CF顺序下的错用户事实。相同事实/无文字基线复用第一批接口结果。两个reader×三个新条件×64人=384逻辑新结果。</p>'
 body+=html_table(summary,[(k,k) for k in summary[0]])
 shown=[dict(c,interval=f"[{c['ci_low']:.4f},{c['ci_high']:.4f}]") for c in contrasts if c['metric']=='ndcg_at_10']
 body+='<h2>用户内配对比较</h2>'+html_table(shown,[(k,k) for k in ['reader','a','b','mean','interval','p_holm']])
 body+='<p>4000次用户配对bootstrap，六个比较在每reader/metric内Holm校正。只有一个固定随机排列和一个匹配donor；即使出现差异也不能把所有收益归因于信号融合，候选语义和模型先验仍可能贡献。正确>错误需要和正确>无文字同时解释。</p><p><a href="contrasts.json">全部NDCG/Recall统计</a> · <a href="summary.csv">结果CSV</a> · <a href="audit.json">实际生成台账与审计</a></p></html>'
 (out/'results.html').write_text(body);print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
