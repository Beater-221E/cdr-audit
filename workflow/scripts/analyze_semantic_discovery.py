#!/usr/bin/env python3
"""CPU semantic discovery: separate pre-query covariates from outcome diagnostics.

All thresholds, modifiers and contrasts below are reported. This is a repeatedly
inspected development cohort, not confirmation or a learned routing policy.
"""
import argparse,csv,hashlib,html,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from personal_rec.run import item_text,digest


def load(p):return json.loads(Path(p).read_text())
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def entropy(xs):
 c=Counter(xs);n=sum(c.values())
 return -sum((v/n)*math.log(v/n) for v in c.values())/math.log(len(c)) if len(c)>1 else 0.
def jsd(a,b):
 if not a or not b:return None
 ca,cb=Counter(a),Counter(b);keys=set(ca)|set(cb);answer=0.
 for k in keys:
  p,q=ca[k]/len(a),cb[k]/len(b);m=(p+q)/2
  if p:answer+=.5*p*math.log2(p/m)
  if q:answer+=.5*q*math.log2(q/m)
 return answer
def bootstrap(values,seed=1106,reps=4000):
 v=np.asarray(values,float)
 if not len(v):return {'n':0,'mean':None,'ci95':None}
 rng=np.random.default_rng(seed);bs=v[rng.integers(0,len(v),(reps,len(v)))].mean(1)
 return {'n':len(v),'mean':float(v.mean()),'ci95':np.quantile(bs,[.025,.975]).tolist()}
def interaction(a,b,seed=1106,reps=4000):
 a,b=np.asarray(a,float),np.asarray(b,float)
 if not len(a) or not len(b):return {'n_high':len(a),'n_low':len(b),'mean':None,'ci95':None,'p_permutation':None}
 rng=np.random.default_rng(seed)
 bs=a[rng.integers(0,len(a),(reps,len(a)))].mean(1)-b[rng.integers(0,len(b),(reps,len(b)))].mean(1)
 answer={'n_high':len(a),'n_low':len(b),'mean':float(a.mean()-b.mean()),'ci95':np.quantile(bs,[.025,.975]).tolist(),'p_permutation':None}
 if min(len(a),len(b))>=4:
  # Studentized two-group association test. This does not randomize user traits.
  def statistic(x,y):return (x.mean(-1)-y.mean(-1))/np.sqrt(x.var(-1,ddof=1)/x.shape[-1]+y.var(-1,ddof=1)/y.shape[-1]+1e-20)
  obs=statistic(a,b);v=np.r_[a,b];idx=np.argsort(rng.random((reps,len(v))),axis=1)
  null=statistic(v[idx[:,:len(a)]],v[idx[:,len(a):]])
  answer['p_permutation']=float((1+np.sum(np.abs(null)>=abs(obs)-1e-12))/(reps+1))
 return answer
def cluster_ci(values,uids,reps=4000):
 groups=defaultdict(list)
 for v,u in zip(values,uids):groups[u].append(v)
 sums=np.array([sum(v) for v in groups.values()]);counts=np.array([len(v) for v in groups.values()])
 rng=np.random.default_rng(1106);ix=rng.integers(0,len(sums),(reps,len(sums)))
 bs=sums[ix].sum(1)/counts[ix].sum(1)
 return {'requests':len(values),'users':len(groups),'mean':float(np.mean(values)),'ci95':np.quantile(bs,[.025,.975]).tolist()}


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',default='reports/discovery_v3/semantic');a=p.parse_args()
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
 requests=[q for q in load('runs/study/prepared/requests_all.json') if q['setting']=='target_only']
 frozen=load('runs/attribution_v1/prepared/requests.json');frozenids={q['id'] for q in frozen}
 items=load('runs/study/prepared/items.json');train=load('runs/study/prepared/train_events.json')
 catalog=sorted({e['item_id'] for e in train});ids=sorted(items);ix={v:i for i,v in enumerate(ids)}
 vec=TfidfVectorizer(stop_words='english',sublinear_tf=True,max_features=12000)
 vec.fit([item_text(items[i]) for i in catalog]);matrix=vec.transform([item_text(items[i]) for i in ids])
 def brand(i):return ' '.join(str(items[i].get('brand','')).lower().split())
 def category(i):
  parts=[s.strip() for s in str(items[i].get('categories','')).split('>')]
  return parts[1] if len(parts)>1 else '(missing)'
 oldcases={c['request_id']:c for c in load('runs/attribution_v1/prepared/cases.json') if c['method']=='cf_minmax_none'}
 sas={r['request_id']:r for r in load('runs/mechanism_v2/backend/scores_llm64.json') if r['setting']=='target_only'}
 targetkeys={(q['user_id'],q['target_id'],q['target_timestamp']) for q in requests};ratings={}
 for domain in sorted({q['target_domain'] for q in requests}):
  source=Path('../llm4rec-bias-Integrated/data/processed/amazon14')/domain/'interactions.jsonl'
  for line in source.open():
   e=json.loads(line);key=(e['user_id'],domain+'|'+e['item_id'],e['timestamp'])
   if key in targetkeys:
    assert key not in ratings;ratings[key]=e['rating']
 assert set(ratings)==targetkeys
 covariates=[];targets=[];stale=[]
 for q in requests:
  h=q['history'];hc=[category(e['item_id']) for e in h];hb=[brand(e['item_id']) for e in h]
  positive=[i for i,e in enumerate(h) if e['rating']>=4];negative=[i for i,e in enumerate(h) if e['rating']<=2]
  pc={hc[i] for i in positive};nc={hc[i] for i in negative};pb={hb[i] for i in positive}-{''};nb={hb[i] for i in negative}-{''}
  ci=[ix[v] for v in q['candidates']];hi=[ix[e['item_id']] for e in h]
  similarity=(matrix[ci]@matrix[hi].T).toarray()
  pos=similarity[:,positive].max(1) if positive else np.zeros(len(ci));neg=similarity[:,negative].max(1) if negative else np.zeros(len(ci))
  timestamps=sorted({e['timestamp'] for e in h});boundary=timestamps[max(0,len(timestamps)-3)]
  recentcats=[hc[i] for i,e in enumerate(h) if e['timestamp']>=boundary]
  oldcats=[hc[i] for i,e in enumerate(h) if e['timestamp']<boundary]
  shown=oldcases[q['id']]['visible_ids'] if q['id'] in frozenids else q['candidates']
  sm=matrix[[ix[v] for v in shown]];pair=(sm@sm.T).toarray();np.fill_diagonal(pair,0)
  r={'request_id':q['id'],'user_id':q['user_id'],'domain':q['target_domain'],'is_llm64':q['id'] in frozenids,
     'history_length':len(h),'low_rating_events':len(negative),'positive_events':len(positive),
     'category_entropy':entropy(hc),'distinct_categories':len(set(hc)),
     'recent_three_timestamp_groups_vs_older_jsd':jsd(recentcats,oldcats),
     'latest_observed_event_age_days':(q['target_timestamp']-max(e['timestamp'] for e in h))/86400,
     'positive_low_category_conflict':bool(pc&nc),'positive_low_brand_conflict':bool(pb&nb),
     'low_categories_also_positive_fraction':len(pc&nc)/len(nc) if nc else None,
     'candidate_low_brand_fraction':sum(brand(i) in nb for i in shown)/len(shown),
     'candidate_low_category_fraction':sum(category(i) in nc for i in shown)/len(shown),
     'candidate_positive_brand_fraction':sum(brand(i) in pb for i in shown)/len(shown),
     'candidate_max_pair_tfidf':float(pair.max()),'candidate_mean_nearest_tfidf':float(pair.max(1).mean()),
     'candidate_pool_for_difficulty':'fixed_CF20' if q['id'] in frozenids else 'sampled50',
     'candidate_negative_neighbor_stronger_fraction':float(np.mean(neg>pos)) if negative else 0.,
     'all_history_before_global_training_cutoff':all(e['timestamp']<1391212800 for e in h)}
  if q['id'] in frozenids:
   arank=oldcases[q['id']]['visible_ids'];brank=sorted(arank,key=lambda item:(-sas[q['id']]['scores_by_item'][item],item));bp={v:i for i,v in enumerate(brank)}
   r['cf_sas_top10_overlap']=len(set(arank[:10])&set(brank[:10]))
   r['cf_sas_inversion_fraction']=sum(bp[arank[i]]>bp[arank[j]] for i in range(20) for j in range(i+1,20))/190
  covariates.append(r)
  for lag in [30,90,180,365]:
   retained=[e for e in h if e['timestamp']<q['target_timestamp']-lag*86400]
   stale.append({'request_id':q['id'],'user_id':q['user_id'],'is_llm64':q['id'] in frozenids,'lag_days':lag,
                 'missing_events':len(h)-len(retained),'retained_events':len(retained),'state_changed':len(h)!=len(retained),'empty_state':not retained})
  # The following diagnostics use the held-out identity/rating and must never
  # be used for evidence selection, corruption severity or request routing.
  target=q['candidates'].index(q['target_id']);others=[i for i in range(50) if i!=target]
  bp=np.array([brand(i) in pb for i in q['candidates']],float);bn=np.array([brand(i) in nb for i in q['candidates']],float)
  cp=np.array([category(i) in pc for i in q['candidates']],float);cn=np.array([category(i) in nc for i in q['candidates']],float)
  tr={'request_id':q['id'],'user_id':q['user_id'],'domain':q['target_domain'],'is_llm64':q['id'] in frozenids,
      'target_rating':ratings[(q['user_id'],q['target_id'],q['target_timestamp'])],
      'target_category_seen_positive':bool(cp[target]),'target_category_seen_low':bool(cn[target]),
      'target_brand_seen_positive':bool(bp[target]),'target_brand_seen_low':bool(bn[target]),
      'history_has_positive':bool(positive),'history_has_low':bool(negative)}
  for name,values in [('positive_similarity',pos),('low_similarity',neg),('positive_brand_repeat',bp),('low_brand_repeat',bn),('positive_category_repeat',cp),('low_category_repeat',cn)]:
   tr[name+'_target_minus_alternatives']=float(values[target]-values[others].mean())
  targets.append(tr)
 dump(out/'prequery_covariates.json',covariates);dump(out/'outcome_only_diagnostics.json',targets);dump(out/'staleness_by_request.json',stale)
 stale_summary=[]
 for cohort in ['all782','llm64']:
  for lag in [30,90,180,365]:
   part=[r for r in stale if r['lag_days']==lag and (cohort=='all782' or r['is_llm64'])]
   stale_summary.append({'cohort':cohort,'lag_days':lag,'requests':len(part),'changed':sum(r['state_changed'] for r in part),
                         'unchanged':sum(not r['state_changed'] for r in part),'empty':sum(r['empty_state'] for r in part),
                         'mean_missing_events':float(np.mean([r['missing_events'] for r in part]))})
 dump(out/'staleness_summary.json',stale_summary)
 target_summary=[]
 for group,predicate in [('all',lambda r:True),('Beauty',lambda r:r['domain']=='Beauty'),('Toys_and_Games',lambda r:r['domain']=='Toys_and_Games'),('target_ge4',lambda r:r['target_rating']>=4),('target_le3',lambda r:r['target_rating']<=3)]:
  for name in ['positive_similarity','low_similarity','positive_brand_repeat','low_brand_repeat','positive_category_repeat','low_category_repeat']:
   part=[r for r in targets if predicate(r) and r['history_has_low' if name.startswith('low_') else 'history_has_positive']]
   if part:target_summary.append({'group':group,'diagnostic':name,**cluster_ci([r[name+'_target_minus_alternatives'] for r in part],[r['user_id'] for r in part])})
 dump(out/'outcome_diagnostic_summary.json',target_summary)
 result_files=[];index={}
 for root in ['runs/attribution_v1','runs/mechanism_v2/e3','runs/mechanism_v2/backend_interface','runs/mechanism_v2/backend_followup','runs/mechanism_v2/provenance_cross']:
  for path in sorted(Path(root).glob('qwen*/shard_*/results.json')):
   assert (path.parent/'DONE.json').exists();result_files.append(path)
   for r in load(path):
    key=(r['reader'],r['request_id'],r['method']);assert key not in index;index[key]=r
 effects={'old_summary_minus_none':{'cf_minmax_correct':1,'cf_minmax_none':-1},
          'cf_facts_minus_none':{'retrieved_facts128':1,'cf_minmax_none':-1},
          'sas_facts_minus_none':{'cf_sasrec_minmax_retrieved_facts128':1,'cf_sasrec_minmax_none':-1},
          'score_source_SAS_minus_CF_at_CF_order':{'cf_sasrec_minmax_none':1,'cf_minmax_none':-1},
          'order_source_CF_minus_SAS_at_SAS_score':{'cf_sasrec_minmax_none':1,'sasrec_sasrec_minmax_none':-1},
          'provenance_interaction':{'sasrec_sasrec_minmax_none':1,'sasrec_cf_minmax_none':-1,'cf_sasrec_minmax_none':-1,'cf_minmax_none':1}}
 modifiers={'any_low_rating':lambda r:r['low_rating_events']>0,'category_entropy_gt_half':lambda r:r['category_entropy']>.5,
            'recent_category_jsd_gt_quarter':lambda r:None if r['recent_three_timestamp_groups_vs_older_jsd'] is None else r['recent_three_timestamp_groups_vs_older_jsd']>.25,
            'history_inactivity_gt180d':lambda r:r['latest_observed_event_age_days']>180,
            'CF_SAS_top10_overlap_le5':lambda r:r['cf_sas_top10_overlap']<=5,
            'candidate_near_duplicate_cosine_ge_point8':lambda r:r['candidate_max_pair_tfidf']>=.8,
            'positive_low_category_conflict':lambda r:r['positive_low_category_conflict'],
            'any_candidate_repeats_low_brand':lambda r:r['candidate_low_brand_fraction']>0}
 selected=[r for r in covariates if r['is_llm64']];assert len(selected)==64
 grid=[];interactions=[];behavior=[];per_user_effects=[]
 for reader in ['qwen3b','qwen7b']:
  for r in selected:
   uid=r['request_id'];aa=index[reader,uid,'cf_minmax_none'];ab=index[reader,uid,'cf_sasrec_minmax_none'];bb=index[reader,uid,'sasrec_sasrec_minmax_none']
   behavior.append({'reader':reader,'request_id':uid,'CF_SAS_top10_overlap':r['cf_sas_top10_overlap'],
       'rank_changed_when_score_source_changes':aa['ranking']!=ab['ranking'],
       'rank_changed_when_order_source_changes':ab['ranking']!=bb['ranking'],
       'score_change_top10_set_overlap':len(set(aa['ranking'])&set(ab['ranking']))/10,
       'order_change_top10_set_overlap':len(set(ab['ranking'])&set(bb['ranking']))/10})
  for effect,terms in effects.items():
   values={r['request_id']:sum(w*index[reader,r['request_id'],m]['ndcg_at_10'] for m,w in terms.items()) for r in selected}
   per_user_effects += [{'reader':reader,'request_id':uid,'effect':effect,'ndcg_difference':value} for uid,value in values.items()]
   for modifier,predicate in modifiers.items():
    sub=[r for r in selected if predicate(r) is not None]
    high=[values[r['request_id']] for r in sub if predicate(r)];low=[values[r['request_id']] for r in sub if not predicate(r)]
    for name,v in [('high',high),('low',low)]:grid.append({'reader':reader,'effect':effect,'modifier':modifier,'group':name,**bootstrap(v)})
    interactions.append({'reader':reader,'effect':effect,'modifier':modifier,'missing_modifier':64-len(sub),**interaction(high,low)})
 # One global family across both readers, all six effects and eight modifiers.
 eligible=sorted([r for r in interactions if r['p_permutation'] is not None],key=lambda r:r['p_permutation']);running=0.
 for i,r in enumerate(eligible):running=max(running,(len(eligible)-i)*r['p_permutation']);r['p_holm_all_modifiers']=min(1.,running)
 dump(out/'complete_effect_grid.json',grid);dump(out/'complete_modifier_interactions.json',interactions)
 dump(out/'per_user_effects.json',per_user_effects);dump(out/'ranking_changes_without_labels.json',behavior)
 descriptives=[]
 for cohort in ['all782','llm64']:
  part=[r for r in covariates if cohort=='all782' or r['is_llm64']]
  low=[r for r in part if r['low_rating_events']>0]
  descriptives.append({'cohort':cohort,'requests':len(part),'users':len({r['user_id'] for r in part}),
      'with_low_history':len(low),'low_history_with_positive_category_overlap':sum(r['positive_low_category_conflict'] for r in low),
      'low_history_with_positive_brand_overlap':sum(r['positive_low_brand_conflict'] for r in low),
      'median_inactivity_days':float(np.median([r['latest_observed_event_age_days'] for r in part])),
      'all_prefix_before_global_cutoff':sum(r['all_history_before_global_training_cutoff'] for r in part)})
 dump(out/'descriptives.json',descriptives)
 manifest={'scope':'Complete post-hoc semantic discovery; no new LLM calls, no chosen best cases or learned routing',
   'all_requests':len(requests),'llm_requests':64,'modifiers':list(modifiers),'effect_contrasts':effects,
   'thresholds':'Fixed interpretable binary cuts, not optimized on outcomes. Category drift uses last3 distinct timestamps vs older.',
   'multiplicity':'All 96 reader/effect/modifier interactions reported. Studentized permutation association p-values are Holm adjusted in one family; bootstrap intervals remain unadjusted. This is exploratory and modifiers are not randomized.',
   'semantic_limits':'Coarse category/brand/TFIDF affinity is not preference satisfaction or semantic faithfulness. Same category may contain both liked and disliked items. Sampled alternatives are not verified disliked items.',
   'separation':'prequery_covariates contains no target item identity/rating; outcome_only_diagnostics explicitly uses held-out labels and must not inform selection.',
   'metadata':'Static untimed metadata; training-catalog TFIDF fit; difficulty compares fixedCF20 for64, sampled50 for remaining requests.',
   'result_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in result_files},
   'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 dump(out/'manifest.json',manifest)
 def table(rows,keys):
  return '<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(r.get(k)))+'</td>' for k in keys)+'</tr>' for r in rows)+'</table>'
 body='<!doctype html><meta charset="utf-8"><title>Semantic discovery</title><style>body{max-width:1400px;margin:35px auto;font:15px/1.6 system-ui;padding:20px}table{border-collapse:collapse;font-size:11px}td,th{border:1px solid #ccc;padding:5px}h1,h2{line-height:1.2}</style><h1>语义与状态可靠性：完整探索性诊断</h1><p>预查询变量与目标标签诊断分文件保存。782请求为已观察开发数据；LLM效应网格仅64位用户。没有新GPU调用。所有阈值、分组、效应和交互均报告，不按最好的用户/条件挑故事。</p>'
 body+='<h2>数据模式</h2>'+table(descriptives,list(descriptives[0]))
 body+='<h2>自然时间延迟覆盖</h2><p>按query_time−lag截个人历史；这是可复现的部署快照延迟模型，不是已观察的真实系统故障。用户长期未活跃与工具漏更新是不同变量。</p>'+table(stale_summary,list(stale_summary[0]))
 body+='<h2>结果标签诊断，不能用于路由</h2><p>目标相对49个采样替代项的品牌/类别/文本亲近度。替代项没有被证明是不喜欢的商品。CI按用户聚类重采样；全部分组都是探索性。</p>'+table(target_summary,['group','diagnostic','requests','users','mean','ci95'])
 body+='<h2>预查询变量 × 完整LLM效应网格</h2><p>以下是高组效应减低组效应；不是随机化的用户特征因果效应。96个交互统一Holm校正，仍属旧样本探索；小组/单模型结果不能单独成为新论文主张。完整组内效应见JSON。</p>'+table(interactions,['reader','effect','modifier','n_high','n_low','missing_modifier','mean','ci95','p_permutation','p_holm_all_modifiers'])
 body+='<h2>可靠性方向的可识别范围</h2><p>clean/stale/wrong-user-score × none/facts/summary可识别固定候选上文字对人为分数质量变化的缓解。它不能证明正常部署优势，也不能把文字获得工具缺失的新行为解释成纯格式优势。固定fresh CF20仍携带正确用户检索先验。</p><p>必须比较零LLM修复：用同样完整可见前缀重建CF/SAS状态；核对user ID后重算正确用户分数；新旧行为分别排序后用预先固定的融合；带时间戳的确定性refresh规则。先报告缺事件/空状态与未变化病例，不能按目标收益决定是否刷新。</p><p>自然staleness优先预先规定lag天数，按query−lag建快照，文本只读其后确实可见更新；另有drop-last-k压力测试，但它不代表真实故障率。当前target-only前缀全在global cutoff前，模型训练截止不能替代用户状态延迟。</p>'
 body+='<p><a href="manifest.json">范围/完整网格/哈希</a> · <a href="prequery_covariates.json">预查询变量</a> · <a href="outcome_only_diagnostics.json">目标标签诊断</a> · <a href="complete_effect_grid.json">全部分组效应</a> · <a href="ranking_changes_without_labels.json">不依赖标签的排名变化</a></p>'
 (out/'results.html').write_text(body)
 print(json.dumps({'done':True,'output':str(out),'descriptives':descriptives,'staleness64':[r for r in stale_summary if r['cohort']=='llm64'],
                   'modifier_tests':len(interactions),'holm_below_point05':sum(r.get('p_holm_all_modifiers',1)<.05 for r in interactions)},indent=2))


if __name__=='__main__':main()
