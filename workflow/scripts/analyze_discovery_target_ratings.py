#!/usr/bin/env python3
"""Posthoc label sensitivity of frozen predictions; never a routing rule."""
import csv,hashlib,html,json
from collections import Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads((ROOT/p).read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def main():
 out=ROOT/'reports/discovery_v3/semantic/target_rating_sensitivity';out.mkdir(parents=True,exist_ok=True)
 outcomes=read('reports/discovery_v3/semantic/outcome_only_diagnostics.json');labels={r['request_id']:r for r in outcomes}
 qs=read('runs/discovery_v3/llm/prepared/requests.json');ids=sorted(q['id'] for q in qs)
 oldlabels={r['request_id']:r for r in read('reports/mechanism_v2/covariates/per_user.json')}
 assert len(ids)==64 and len({q['user_id'] for q in qs})==64 and len(outcomes)==782
 assert all(labels[i]['target_rating']==oldlabels[i]['target_rating'] for i in ids)
 rows=read('reports/discovery_v3/llm/logical_results.json');result={(r['reader'],r['request_id'],r['method']):r for r in rows}
 groups={'all64':ids,'target_rating_ge4':[i for i in ids if labels[i]['target_rating']>=4],'target_rating_le3':[i for i in ids if labels[i]['target_rating']<=3]}
 distributions=[]
 for name,records in [('development782',outcomes),('llm64',[labels[i] for i in ids])]:
  distributions.append({'cohort':name,'requests':len(records),'users':len({r['user_id'] for r in records}),'ratings':dict(sorted(Counter(str(r['target_rating']) for r in records).items())),'ge4':sum(r['target_rating']>=4 for r in records),'le3':sum(r['target_rating']<=3 for r in records),'le2_descriptive_only':sum(r['target_rating']<=2 for r in records)})
 rng=np.random.default_rng(2026110607);draws={g:rng.integers(0,len(use),size=(10000,len(use))) for g,use in groups.items()}
 summary=[];contrasts=[];interactions=[]
 d1=[f'd1_{s}_{m}' for s in ['clean','lag180','wrong'] for m in ['none','facts','summary']]
 d2=[f'd2_AB_{m}' for m in ['aligned','omitted','permuted']]
 def values(reader,method,use):return np.array([result[reader,i,method]['ndcg_at_10'] for i in use])
 for reader in ['qwen3b','qwen7b']:
  specs=[('D1',f'd1_{s}_{m}',reader,f'd1_{s}_none') for s in ['clean','lag180','wrong'] for m in ['facts','summary']]
  specs += [('D1',f'd1_{s}_{m}','backend',f'd1_{s}_direct') for s in ['clean','lag180','wrong'] for m in ['facts','summary']]
  specs += [('D2_AB','d2_AB_'+a,reader,'d2_AB_'+b) for a,b in [('omitted','aligned'),('permuted','aligned'),('permuted','omitted')]]
  for group,use in groups.items():
   for method in d1+d2:
    v=values(reader,method,use)
    summary.append({'reader':reader,'group':group,'n_users':len(use),'method':method,'ndcg_at_10':float(v.mean()),'ci95':np.quantile(v[draws[group]].mean(1),[.025,.975]).tolist(),'recall_at_10':float(np.mean([result[reader,i,method]['recall_at_10'] for i in use]))})
   for exp,left,rr,right in specs:
    delta=values(reader,left,use)-values(rr,right,use)
    contrasts.append({'reader':reader,'experiment':exp,'group':group,'n_users':len(use),'left':left,'right_reader':rr,'right':right,'ndcg_delta':float(delta.mean()),'ci95':np.quantile(delta[draws[group]].mean(1),[.025,.975]).tolist()})
  for exp,left,rr,right in specs:
   pos,nonpos=groups['target_rating_ge4'],groups['target_rating_le3'];a=values(reader,left,pos)-values(rr,right,pos);b=values(reader,left,nonpos)-values(rr,right,nonpos)
   boot=a[draws['target_rating_ge4']].mean(1)-b[draws['target_rating_le3']].mean(1)
   interactions.append({'reader':reader,'experiment':exp,'left':left,'right_reader':rr,'right':right,'n_ge4':len(pos),'n_le3':len(nonpos),'positive_minus_nonpositive_effect':float(a.mean()-b.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist()})
 for group,use in groups.items():
  for state in ['clean','lag180','wrong']:
   method=f'd1_{state}_direct';v=values('backend',method,use)
   summary.append({'reader':'backend','group':group,'n_users':len(use),'method':method,'ndcg_at_10':float(v.mean()),'ci95':np.quantile(v[draws[group]].mean(1),[.025,.975]).tolist(),'recall_at_10':float(np.mean([result['backend',i,method]['recall_at_10'] for i in use]))})
 for filename,data in [('distributions',distributions),('conditions',summary),('contrasts',contrasts),('interactions',interactions)]:
  dump(out/(filename+'.json'),data)
  if filename!='distributions':
   with (out/(filename+'.csv')).open('w') as f:
    w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 limitation='Outcome-conditioned posthoc diagnostic, not a pre-query covariate or deployable routing rule. Only16 targets have rating<=3; rating<=2 is count-only. All comparisons and both readers are reported;10000 paired whole-user bootstrap draws give unadjusted marginal95% intervals, not simultaneous significance claims. Different subgroup significance statuses do not prove an interaction; paired-effect interactions are separately reported. Unobserved alternatives are not verified dislikes. Candidates, memories and predictions remain frozen; zero new model calls.'
 body='<!doctype html><meta charset="utf-8"><title>Target rating sensitivity</title><style>body{max-width:1400px;margin:30px auto;font:14px/1.6 system-ui}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ccc;padding:5px}</style><h1>下一次评论目标评分：事后敏感性</h1><p>'+html.escape(limitation)+'</p><pre>'+html.escape(json.dumps(distributions,indent=2))+'</pre>'
 for title,data in [('全部条件',summary),('全部配对差',contrasts),('目标评分组间配对效应差',interactions)]:
  keys=list(data[0]);body+='<h2>'+title+'</h2><table><tr>'+''.join('<th>'+k+'</th>' for k in keys)+'</tr>'
  for row in data:body+='<tr>'+''.join('<td>'+html.escape(f'{row[k]:.5f}' if isinstance(row[k],float) else str(row[k]))+'</td>' for k in keys)+'</tr>'
  body+='</table>'
 (out/'results.html').write_text(body)
 dump(out/'manifest.json',{'status':'completed_posthoc_outcome_diagnostic','no_model_calls':True,'frozen_predictions':True,'summary_rows':len(summary),'contrast_rows':len(contrasts),'interaction_rows':len(interactions),'bootstrap_draws':10000,'limitations':limitation,'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['reports/discovery_v3/semantic/outcome_only_diagnostics.json','reports/discovery_v3/llm/logical_results.json']}})
 print(json.dumps({'distributions':distributions,'positive_target_D1_memory_effects':[r for r in contrasts if r['group']=='target_rating_ge4' and r['experiment']=='D1' and r['right'].endswith('_none')],'D2_AB_conditions':[r for r in summary if r['method'].startswith('d2_AB') and r['group']!='all64']},indent=2))
if __name__=='__main__':main()
