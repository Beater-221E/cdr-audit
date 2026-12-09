#!/usr/bin/env python3
"""Frozen paired cross-domain memory comparison; held-out labels only here."""
import argparse,hashlib,json,math
from pathlib import Path
from collections import Counter
import numpy as np
METHODS=('C','L0','LF','LM','BF','BM','LD','BD')
TERMS={'J':{'LM':1,'L0':-1,'BM':-1,'C':1},'I':{'LM':1,'LF':-1,'BM':-1,'BF':1},'LM-L0':{'LM':1,'L0':-1},'LM-C':{'LM':1,'C':-1},'BM-C':{'BM':1,'C':-1},'LF-L0':{'LF':1,'L0':-1},'BF-C':{'BF':1,'C':-1},'LM-LF':{'LM':1,'LF':-1},'BM-BF':{'BM':1,'BF':-1},'LM-LD':{'LM':1,'LD':-1},'BM-BD':{'BM':1,'BD':-1}}
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def valid(row,aliases):return isinstance(aliases,list) and len(aliases)==10 and all(isinstance(a,str) for a in aliases) and len(set(aliases))==10 and set(aliases)<={c['alias'] for c in row['candidates']}
def evaluate_ranking(row,aliases):
 if not valid(row,aliases):raise ValueError('Invalid ranking')
 target=next(c['alias'] for c in row['candidates'] if c['item_id']==row['target_item_id'])
 rank=aliases.index(target)+1 if target in aliases else None
 return {'ndcg10':1/math.log2(rank+1) if rank else 0.,'hr10':float(rank is not None)}
def paired_cluster_bootstrap(values,components,domains,names,replicates=10000,seed=20261111):
 a=np.asarray(values,dtype=float);rng=np.random.default_rng(seed);draw=np.zeros((replicates,len(names)));point=a.mean(axis=0);cd={}
 for c,d in zip(components,domains):cd.setdefault(c,set()).add(d)
 if any(len(s)!=1 for s in cd.values()):raise ValueError('Cluster crosses domains')
 for domain in sorted(set(domains)):
  indices=[i for i,d in enumerate(domains) if d==domain];group={}
  for i in indices:group.setdefault(components[i],[]).append(i)
  if len(group)<2:raise ValueError('Insufficient donor components')
  sums=np.stack([a[ix].sum(axis=0) for ix in group.values()]);sizes=np.array([len(ix) for ix in group.values()])
  for start in range(0,replicates,250):
   count=rng.multinomial(len(group),np.ones(len(group))/len(group),size=min(250,replicates-start))
   draw[start:start+len(count)]+=len(indices)/len(a)*(count@sums)/(count@sizes)[:,None]
 ci=np.quantile(draw,[.025,.975],axis=0)
 return {name:{'estimate':float(point[j]),'ci95':[float(ci[0,j]),float(ci[1,j])],'user_equivalent_variance':float(len(a)*draw[:,j].var(ddof=1)),'role':'sole_primary' if name=='J' else 'explanatory'} for j,name in enumerate(names)}
def summarize(users,policy):
 if not users:return {'users':0,'status':'empty sensitivity subset'}
 means={m:{metric:float(np.mean([u['methods'][m][policy][metric] for u in users])) for metric in ['ndcg10','hr10']} for m in METHODS}
 values=np.array([[sum(c*u['methods'][m][policy]['ndcg10'] for m,c in term.items()) for term in TERMS.values()] for u in users])
 try:effects=paired_cluster_bootstrap(values,[u['component'] for u in users],[u['domain'] for u in users],list(TERMS))
 except ValueError as e:effects={'status':str(e)}
 return {'users':len(users),'methods':means,'effects':effects}
def analyze(root,phase):
 prepared=root/'prepared'/f'{phase}.json';rows=read(prepared);rd=root/'reader'/phase;fusionpath=root/'embeddings'/f'fusion_{phase}.json'
 fusion={x['request_id']:x for x in read(fusionpath)};manifest=read(rd/'input_manifest.json');donors=read(rd/'donors.json');episodes={e['episode_key']:e for e in manifest['episodes']}
 if len({r['user_id'] for r in rows})!=len(rows):raise ValueError('Repeated user')
 byid={r['request_id']:r for r in rows};records=[read(f) for f in (rd/'readers').glob('*.json')];rr={(r['request_id'],r['condition']):r for r in records}
 if len(rr)!=len(records) or set(rr)!={(r['request_id'],m) for r in rows for m in ['L0','LF','LM','LD']} or set(fusion)!=set(byid):raise ValueError('Incomplete or duplicated result population')
 if {e['request_id'] for e in episodes.values()}!=set(byid) or set(episodes)!=set(donors):raise ValueError('Manifest mismatch')
 components={};membership={}
 for ek,e in episodes.items():
  a=donors[ek];other=episodes[a['donor_episode_key']];r=byid[e['request_id']];o=byid[other['request_id']]
  if e['user_id']!=r['user_id'] or e['user_id']==o['user_id'] or r['target_domain']!=o['target_domain'] or r['source_domain']!=o['source_domain']:raise ValueError('Invalid donor')
  if donors[a['donor_episode_key']]['donor_component_id']!=a['donor_component_id']:raise ValueError('Donor component mismatch')
  components[e['request_id']]=a['donor_component_id'];membership.setdefault(a['donor_component_id'],set()).add(ek)
 for ek,a in donors.items():
  members=membership[a['donor_component_id']]
  if len(members)!=a['component_size']:raise ValueError('Component size mismatch')
  visited=set();cur=ek
  while cur not in visited:visited.add(cur);cur=donors[cur]['donor_episode_key']
  if visited!=members:raise ValueError('Donor graph disconnected')
 users=[];movement={m:0 for m in ['BF','BM','BD']};compmetrics={m:[] for m in ['BF_competitive','BM_competitive']}
 for row in rows:
  rid=row['request_id'];pool=row['candidates']
  if len(pool)!=50 or len({c['item_id'] for c in pool})!=50 or len({c['alias'] for c in pool})!=50 or sum(c['item_id']==row['target_item_id'] for c in pool)!=1:raise ValueError('Candidate protocol mismatch')
  if row['source_domain']==row['target_domain']:raise ValueError('Not cross domain')
  u={'request_id':rid,'user_id':row['user_id'],'domain':row['target_domain'],'component':components[rid],'methods':{},'summary_fallback':False}
  for m in METHODS:
   if m=='C':rank=row['cf_ranking'];ok=True
   elif m in ['BF','BM','BD']:rank=fusion[rid][m];ok=True;movement[m]+=rank!=row['cf_ranking']
   else:
    record=rr[rid,m];rank=record['ranking'];ok=record['valid']
    if record['user_id']!=row['user_id'] or record['donor_component_id']!=components[rid]:raise ValueError('Result identity mismatch')
    u['summary_fallback']|=record['own_summary_fallback'] or record['donor_summary_fallback']
   ok=bool(ok and valid(row,rank));actual=rank if ok else row['cf_ranking'];score=evaluate_ranking(row,actual)
   u['methods'][m]={'valid':ok,'fallback':score,'strict_zero':score if ok else {'ndcg10':0.,'hr10':0.}}
  u['common_valid']=all(x['valid'] for x in u['methods'].values());users.append(u)
  for m in compmetrics:compmetrics[m].append(evaluate_ranking(row,fusion[rid][m])['ndcg10'])
 result={'schema':'cross-domain-memory-use-analysis-v1','phase':phase,'users':len(users),'primary':'J=(LM-L0)-(BM-C)','secondary':'I=(LM-LF)-(BM-BF)','scope':'Conditional ranking among one positive and 49 sampled warm items; not natural retrieval or end-to-end recommendation.','margin':.01,'bootstrap':{'seed':20261111,'replicates':10000,'ci':.95,'unit':'paired donor components within target domain; original domain user proportions fixed'},'primary_cf_fallback':summarize(users,'fallback'),'strict_zero_sensitivity':summarize(users,'strict_zero'),'common_valid_sensitivity':summarize([u for u in users if u['common_valid']],'fallback'),'no_summary_fallback_sensitivity':summarize([u for u in users if not u['summary_fallback']],'fallback'),'by_domain':{d:summarize([u for u in users if u['domain']==d],'fallback') for d in sorted({u['domain'] for u in users})},'invalid_counts':{m:sum(not u['methods'][m]['valid'] for u in users) for m in METHODS},'summary_fallback_users':sum(u['summary_fallback'] for u in users),'fusion_top10_changed_users':movement,'competitive_dev_selected_ndcg10':{m:float(np.mean(v)) for m,v in compmetrics.items()},'natural_cf_top50_target_coverage':sum(r['metadata']['natural_cf_top50_contains_target'] for r in rows)/len(rows),'per_user':users,'input_hashes':{str(p):sha(p) for p in [prepared,fusionpath,rd/'input_manifest.json',rd/'donors.json',root/'protocol.json']},'analysis_code_sha256':sha(__file__),'limits':['One model and encoder; two related domains; positive-only 5-core data.','Writer validity means format/length, not a verified factuality label.','Non-significance does not establish no effect. Compare each CI upper bound to .01.','Donor benefit alone may be mismatch harm; also compare no source.','Common-valid and writer-valid sensitivity subsets change the population.']}
 j=result['primary_cf_fallback']['effects']['J'];result['J_interpretation']={'positive_interaction_ci_excludes_zero':j['ci95'][0]>0,'positive_interaction_at_least_margin_excluded':j['ci95'][1]<.01,'memory_benefit_itself_not_identified_by_J':True}
 writers=[read(f) for f in (rd/'writers').glob('*.json')];allcalls=writers+records
 result['cost']={'physical_calls':len(allcalls),'unknown_usage_calls':sum(not r.get('physical_usage_known') for r in allcalls),'by_condition':{m:{'calls':len(v),'prompt_tokens':sum(x['usage'].get('prompt_tokens',0) for x in v),'completion_tokens':sum(x['usage'].get('completion_tokens',0) for x in v),'elapsed_seconds_sum':sum(x['elapsed_seconds'] for x in v)} for m in ['M','L0','LF','LM','LD'] for v in [[r for r in allcalls if r['condition']==m]]},'caveat':'Writer cost is paid once per constructed memory; reuse is hypothetical unless measured; elapsed sums are not wall time. Encoder token audit reported separately.'}
 result['changed_outcomes_vs_cf']={m:{'new_top10_hit':sum(u['methods'][m]['fallback']['hr10']>u['methods']['C']['fallback']['hr10'] for u in users),'lost_top10_hit':sum(u['methods'][m]['fallback']['hr10']<u['methods']['C']['fallback']['hr10'] for u in users),'positive_ndcg_contribution':float(np.mean([max(0,u['methods'][m]['fallback']['ndcg10']-u['methods']['C']['fallback']['ndcg10']) for u in users])),'negative_ndcg_contribution':float(np.mean([min(0,u['methods'][m]['fallback']['ndcg10']-u['methods']['C']['fallback']['ndcg10']) for u in users]))} for m in METHODS if m!='C'}
 return result
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]/'runs/cross_domain_memory_use_v1');p.add_argument('--phase',required=True,choices=['development','confirmation']);a=p.parse_args();out=a.root/'analysis'/f'{a.phase}.json'
 if out.exists():raise FileExistsError('Do not overwrite report')
 result=analyze(a.root,a.phase);out.parent.mkdir(exist_ok=True)
 with out.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
 print(json.dumps({'status':'ANALYSIS_DONE','phase':a.phase,'users':result['users'],'output':str(out)}))
if __name__=='__main__':main()
