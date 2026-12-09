#!/usr/bin/env python3
"""Exploratory order-source by score-source design completion."""
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT))
from report_attribution import boot,holm,html_table
from personal_rec.metrics import ranking_metrics
import numpy as np
def read(p):return json.loads(Path(p).read_text())
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def main():
 base=Path('runs/mechanism_v2');out=Path('reports/mechanism_v2/provenance_cross');out.mkdir(parents=True,exist_ok=True)
 summary=[];effects=[];audit={'scope':'Post-discovery completion, old64 users; A=SVD B=SASRec; candidates always A20; no personal text.','logical_new_rows':128,'physical':{}}
 from transformers import AutoTokenizer
 from personal_rec.constrained import UniqueRankingGrammar
 tok=AutoTokenizer.from_pretrained('data/models/Qwen2.5-3B-Instruct',local_files_only=True)
 cases={c['request_id']:c for c in read(base/'provenance_cross/prepared/cases.json')}
 for reader in ['qwen3b','qwen7b']:
  sources={('A','A'):(Path('runs/attribution_v1')/reader,'cf_minmax_none'),('A','B'):(base/'backend_interface'/reader,'cf_sasrec_minmax_none'),('B','B'):(base/'backend_followup'/reader,'sasrec_sasrec_minmax_none'),('B','A'):(base/'provenance_cross'/reader,'sasrec_cf_minmax_none')}
  cells={};ledger=[]
  for cell,(root,method) in sources.items():
   selected=[]
   for p in sorted(root.glob('shard_*/results.json')):
    assert (p.parent/'DONE.json').exists();part=[r for r in read(p) if r['method']==method];selected.extend(part)
    if cell==('B','A'):
     ledger.extend(json.loads(l) for l in (p.parent/'calls.jsonl').read_text().splitlines() if l)
     for r in part:
      c=cases[r['request_id']];call=read(p.parent/'call_cache'/f"{r['call_id']}.json")
      prompt=tok.apply_chat_template(c['messages'],tokenize=False,add_generation_prompt=True)
      assert prompt==call['prompt'] and len(tok.encode(prompt,add_special_tokens=False))==r['input_tokens']==call['input_tokens']
      assert len(call['output_token_ids'])==r['output_tokens']==call['output_tokens'];UniqueRankingGrammar(tok,c['allowed_aliases'],10).validate(call['output_token_ids'])
      assert len(r['ranking'])==len(set(r['ranking']))==10 and set(r['ranking'])<=set(c['visible_ids'])
      for k,v in ranking_metrics(r['ranking'],r['target_id'],10).items():assert abs(v-r[k])<1e-12
   assert len(selected)==64;cells[cell]={r['request_id']:r for r in selected};assert len(cells[cell])==64
   s={'reader':reader,'order_source':cell[0],'score_source':cell[1],'users':64}
   for k in ['ndcg_at_10','recall_at_10','input_tokens','output_tokens']:s[k]=float(np.mean([r[k] for r in selected]))
   summary.append(s)
  ids=sorted(cells['A','A']);assert all(set(c)==set(ids) for c in cells.values())
  for i in ids:
   assert len({(c[i]['input_tokens'],c[i]['output_tokens']) for c in cells.values()})==1
   assert all(set(c[i]['visible_ids'])==set(cells['A','A'][i]['visible_ids']) for c in cells.values())
  for metric in ['ndcg_at_10','recall_at_10']:
   aa,ab,ba,bb=[np.array([cells[cell][i][metric] for i in ids]) for cell in [('A','A'),('A','B'),('B','A'),('B','B')]]
   for name,delta in [('order_B_minus_A',(ba+bb-aa-ab)/2),('scores_B_minus_A',(ab+bb-aa-ba)/2),('crossed_minus_matched',(ab+ba-aa-bb)/2)]:
    e={'reader':reader,'metric':metric,'effect':name};e.update(boot(delta,4000,json.dumps(e,sort_keys=True),True));effects.append(e)
   holm([e for e in effects if e['reader']==reader and e['metric']==metric])
  audit['physical'][reader]={'calls':len(ledger),'input_tokens':sum(c['input_tokens'] for c in ledger),'output_tokens':sum(c['output_tokens'] for c in ledger)}
 audit.update(complete=True,per_request_tokens_identical_all_four_cells=True,new_tokens_and_metrics_recomputed=True)
 dump(out/'summary.json',summary);dump(out/'effects.json',effects);dump(out/'audit.json',audit)
 with (out/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 body='<html lang="zh-CN"><meta charset="utf-8"><title>Ranker provenance</title><style>body{max-width:1100px;margin:40px auto;font:15px/1.6 system-ui}td,th{padding:8px;border-bottom:1px solid #ddd}.scroll{overflow:auto}</style><h1>顺序来源×分数来源：完整2×2</h1><p>A=SVD，B=SASRec。所有组无个人文字，固定A的同20候选/aliases，每请求实际input/output tokens四组完全相同。最后一格在观察先前结果和文献后补齐，属于探索性设计闭环，非确认实验。</p>'
 body+=html_table(summary,[(k,k) for k in summary[0]])
 shown=[dict(e,interval=f"[{e['ci_low']:.4f},{e['ci_high']:.4f}]") for e in effects]
 body+=html_table(shown,[(k,k) for k in ['reader','metric','effect','mean','interval','p_holm']])
 body+='<p>crossed_minus_matched=(AB+BA−AA−BB)/2，表示交叉来源减同来源平均值，不是经典交互的同符号同尺度。4000次用户配对bootstrap，三效应按reader/metric内Holm校正。正值可支持本接口下来源组合互补，不能证明内部融合、普适性或胜过廉价融合；所有组保留A候选筛选先验。<a href="effects.json">完整统计</a> · <a href="audit.json">审计</a></p></html>'
 (out/'results.html').write_text(body);print(json.dumps({'summary':summary,'effects':effects,'audit':audit},indent=2))
if __name__=='__main__':main()
