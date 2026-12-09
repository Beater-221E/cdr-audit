#!/usr/bin/env python3
"""Assess the completed frozen experiment without changing or reselecting inputs."""
from __future__ import annotations
import argparse, csv, hashlib, html, json, math, os, sys, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from analyze_cross_domain_memory_use import paired_cluster_bootstrap,evaluate_ranking
RUN=ROOT/'runs/cross_domain_memory_use_v1'
OUT=ROOT/'reports/cross_domain_memory_use_v1'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def atomic(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
 tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
def decision(effect,margin=.01):
 lo,hi=effect['ci95'];mean=effect['estimate']
 if lo>0:label='正增益；仍需结合幅度与比较对象'
 elif hi<0:label='负增益'
 else:label='区间包含零，方向未确定'
 return dict(effect,description=label,meaningful_positive_gain_excluded=hi<margin,interval_within_plusminus_margin=lo>-margin and hi<margin)
def assess(effects,tuned,weight):
 j=effects['J'];inc=effects['LM-L0'];net=effects['LM-C'];b=effects['BM-C'];statements=[]
 if j['ci95'][0]>0:
  statements.append('唯一主比较 J 的区间高于零：同一份源域摘要在两条冻结管线中的增量不同，且 LLM 一侧的增量更大。')
 elif j['ci95'][1]<0:
  statements.append('唯一主比较 J 的区间低于零：差异方向与预期相反，融合一侧的增量更大。')
 else:statements.append('唯一主比较 J 的区间包含零：尚未证实两种使用方式的增量不同。')
 if inc['ci95'][0]>0:statements.append('LM−L0 为正：源域摘要改善了当前 LLM reader 的排序；这项分解比较是解释性证据。')
 elif inc['ci95'][1]<0:statements.append('LM−L0 为负：当前源域摘要损害了 LLM reader，不能写成“记忆帮助 LLM”。')
 else:statements.append('LM−L0 尚不确定，不能预先保留“记忆帮助 LLM”的表述。')
 if net['ci95'][0]>0:statements.append('LM−C 为正：在此固定候选任务中，摘要 reader 超过直接 CF；不能用这组结果声称没有推荐净收益。')
 elif net['ci95'][1]<0:statements.append('LM−C 为负：摘要 reader 仍低于直接 CF，reader 内部的改善不能当成对 CF 的净收益。')
 elif net['ci95'][1]<.01:statements.append('LM−C 的上界低于 +0.01：可以排除该 reader 相对 CF 达到预定幅度的收益，不能宣称精确零效应。')
 else:statements.append('LM−C 的区间仍容许至少 +0.01：相对 CF 的实质收益证据不足，尚不能排除。')
 if b['ci95'][0]>0:statements.append('BM−C 为正：固定融合也从摘要中受益，因此不能写成“另一种方式没有额外价值”。')
 elif b['ci95'][1]<.01:statements.append('BM−C 的上界低于 +0.01：在固定 0.5 RRF 下，未出现达到预定幅度的正增益；范围仅限该融合方式。')
 else:statements.append('BM−C 的区间仍容许至少 +0.01：不能把不显著解释为融合没有额外价值。')
 if weight==0:
  statements.append('开发集选出的摘要融合权重为零，竞争性结果按构造等同于 CF。这反映该开发集选择程序退回 CF，不能证明编码器或记忆普遍无效。')
 elif tuned['BM_competitive-C']['ci95'][0]>0:
  statements.append('开发集选择的非零融合在确认集产生正收益：若固定 0.5 融合表现差，结论应限定为配置依赖。')
 elif tuned['BM_competitive-C']['ci95'][1]>=.01:
  statements.append('调优融合的区间仍容许实质正增益；不能扩大“无额外价值”的结论。')
 if inc['ci95'][1]<0 or j['ci95'][1]<0:
  verdict='不支持预期论点，需按结果改写'
 elif j['ci95'][0]>0 and inc['ci95'][0]>0 and b['ci95'][0]>0:
  verdict='部分支持：两种方式均获益，只支持增量大小不同'
 elif j['ci95'][0]>0 and inc['ci95'][0]>0 and b['ci95'][1]<.01:
  verdict='支持冻结管线内的有限模式；泛化与机制主张仍需收窄'
 elif inc['ci95'][0]>0:
  verdict='部分支持：reader 获益；较强的使用方式或系统收益论点需单独判定'
 else:verdict='证据未定，不能认定原论点成立'
 return {'verdict':verdict,'statements':statements,'inference_warning':'J 是唯一预先指定的主比较，其余 95% 区间为解释性或敏感性证据；不是多个独立确证检验。'}
def audit(run,analysis):
 freeze=read(run/'EXECUTION_FREEZE.json');errors=[]
 for rel,h in freeze['source_sha256'].items():
  if sha(ROOT/rel)!=h:errors.append('冻结代码变化:'+rel)
 if sha(run/'protocol.json')!=freeze['protocol_sha256']:errors.append('协议变化')
 done=read(run/'prepared/DONE.json')
 for name,h in done['files'].items():
  if sha(run/'prepared'/name)!=h:errors.append('冻结输入变化:'+name)
 cf=read(run/'CONFIRMATION_FREEZE.json')
 if sha(run/'prepared/confirmation.json')!=cf['prepared_sha256'] or sha(run/'embeddings/competitive_freeze.json')!=cf['competitive_freeze_sha256']:errors.append('确认集或融合选择变化')
 if sha(ROOT/'scripts/analyze_cross_domain_memory_use.py')!=analysis['analysis_code_sha256']:errors.append('分析代码哈希不一致')
 rows=read(run/'prepared/confirmation.json');byid={r['request_id']:r for r in rows};development=read(run/'prepared/development.json')
 if {r['user_id'] for r in rows}&{r['user_id'] for r in development}:errors.append('开发/确认用户重叠')
 if len(rows)!=840 or analysis['users']!=840:errors.append('确认用户数不完整')
 rd=run/'reader/confirmation';writers={v['request_id']:v for p in (rd/'writers').glob('*.json') for v in [read(p)]};readers=[read(p) for p in (rd/'readers').glob('*.json')]
 manifest=read(rd/'input_manifest.json');episodes={e['episode_key']:e['request_id'] for e in manifest['episodes']};donors=read(rd/'donors.json');byrequest={episodes[k]:v for k,v in donors.items()}
 fusion={v['request_id']:v for v in read(run/'embeddings/fusion_confirmation.json')};texts={};exact_target_in_source=0
 for r in rows:
  rid=r['request_id'];w=writers[rid];dm=writers[episodes[byrequest[rid]['donor_episode_key']]]['summary']
  if w['request_payload']['messages'][1]['content']!=r['source_text']:errors.append('writer信息边界不一致:'+rid)
  if any(f['timestamp']>=r['target_timestamp'] for f in r['source_evidence']):errors.append('源事实包含目标时点或之后记录:'+rid)
  exact_target_in_source+=any(f['item_id']==r['target_item_id'] for f in r['source_evidence'])
  if w['row_hash']!=digest(r):errors.append('writer行哈希不一致:'+rid)
  expected={'F':r['source_text'],'M':w['summary'],'D':dm}
  if fusion[rid]['source_hashes']!={k:digest(v) for k,v in expected.items()}:errors.append('编码器与reader记忆不同:'+rid)
  for text in list(expected.values())+[c['text'] for c in r['candidates']]:texts[digest(text)]=text
 for x in readers:
  r=byid[x['request_id']];payload=json.loads(x['request_payload']['messages'][1]['content']);m=x['condition']
  expected={'target_domain':r['target_domain'],'candidates':[{k:c[k] for k in ('alias','cf_score','cf_rank','text')} for c in sorted(r['candidates'],key=lambda c:c['cf_rank'])]}
  if m!='L0':expected['source_evidence']=r['source_text'] if m=='LF' else writers[r['request_id']]['summary'] if m=='LM' else writers[episodes[byrequest[r['request_id']]['donor_episode_key']]]['summary']
  if payload!=expected:errors.append('实际reader输入不同于预定字段:'+x['call_id'])
  if x['row_hash']!=digest(r):errors.append('reader行哈希不一致:'+x['call_id'])
 calls=list(writers.values())+readers;ledger=[json.loads(s) for s in (rd/'requests.jsonl').read_text().splitlines() if s.strip()]
 starts={x['call_id']:x for x in ledger if x['event']=='START'};dones={x['call_id']:x for x in ledger if x['event']=='DONE'}
 if len(calls)!=4200 or len(ledger)!=8400 or len(starts)!=4200 or set(starts)!=set(dones):errors.append('确认集调用账本不闭合')
 for x in calls:
  if x['transport_error'] or not x['physical_usage_known']:errors.append('有技术错误或未知token调用:'+x['call_id'])
  if dones.get(x['call_id'],{}).get('result_hash')!=digest(x):errors.append('调用结果哈希不一致:'+x['call_id'])
  if x['usage']['total_tokens']!=x['usage']['prompt_tokens']+x['usage']['completion_tokens']:errors.append('token加和错误:'+x['call_id'])
 ta=read(run/'embeddings/token_audit_confirmation.json');docs={d['text_sha256']:d for d in ta['documents']}
 if set(docs)!=set(texts):errors.append('编码文本集合不完整')
 for d in docs.values():
  pos=0
  for start,end in d['ranges']:
   if start!=pos or end<=start or end-start>384:errors.append('编码分块空缺或重叠:'+d['text_sha256'])
   pos=end
  if pos!=d['tokens'] or d['truncated_tokens']!=0:errors.append('编码存在截断:'+d['text_sha256'])
 return {'passed':not errors,'errors':errors,'confirmed_users':len(rows),'client_calls':len(calls),'source_target_same_item_users':exact_target_in_source,'all_actual_reader_payloads_checked':True,'writer_source_and_encoder_text_equality_checked':True,'token_chunk_coverage_checked':True,'independent_server_log_reconciliation':False,'summary_factuality_manually_verified':False},rows,readers,writers,fusion
def render(report):
 esc=html.escape
 if report['state']!='complete':
  body='<h1>跨域文字记忆：论点判定</h1><p>'+esc(report['message'])+'</p><p>更新时间：'+esc(report['updated_utc'])+'</p>'
 else:
  result=report['assessment'];body='<h1>跨域文字记忆：论点判定</h1><p class="lead">'+esc(result['verdict'])+'</p><p>'+esc(result['inference_warning'])+'</p><ul>'+''.join('<li>'+esc(t)+'</li>' for t in result['statements'])+'</ul>'
  body+='<h2>确认集核心比较</h2><p>NDCG@10；数值为绝对差。J 是唯一主比较。</p><table><tr><th>比较</th><th>均值差</th><th>95% 区间</th><th>排除至少 +0.01</th></tr>'
  for name,x in report['effects'].items():body+='<tr><td>'+esc(name)+'</td><td>'+format(x['estimate'],'.4f')+'</td><td>['+format(x['ci95'][0],'.4f')+', '+format(x['ci95'][1],'.4f')+']</td><td>'+('是' if x['meaningful_positive_gain_excluded'] else '否')+'</td></tr>'
  body+='</table><h2>方法表现</h2><table><tr><th>方法</th><th>NDCG@10</th><th>HR@10</th></tr>'
  for name,x in report['method_means'].items():body+='<tr><td>'+esc(name)+'</td><td>'+format(x['ndcg10'],'.4f')+'</td><td>'+format(x['hr10'],'.4f')+'</td></tr>'
  body+='</table><h2>机制与稳健性解释</h2><ul>'+''.join('<li>'+esc(t)+'</li>' for t in report['interpretation_notes'])+'</ul>'
  body+='<h2>实验完整性</h2><p>'+esc('通过' if report['integrity']['passed'] else '未通过，不能直接用作论文证据')+'</p>'
  body+='<p>方法：C=直接 CF；L0/LF/LM/LD=无源/原文/本人摘要/错配摘要 reader；BF/BM/BD=相同文本与 CF 的固定融合。</p>'
  body+='<p>范围：两个相关 Amazon 域、一种 LLM、一种 encoder、正反馈数据、1 正例＋49 采样候选；不代表自然检索或完整推荐收益。未单独识别压缩、抽象推理或记忆模块的一般因果机制。</p>'
  body+='<p>完整数字、成本、分域、有效输出敏感性和审计见同目录 claim_assessment.json。</p>'
 return '<!doctype html><html lang="zh"><meta charset="utf-8"><title>跨域文字记忆论点判定</title><style>body{max-width:1050px;margin:40px auto;font:17px/1.75 system-ui,sans-serif;color:#182235;padding:0 24px}.lead{font-size:23px;font-weight:650}table{border-collapse:collapse;width:100%;margin:20px 0}td,th{padding:9px 14px;border-bottom:1px solid #d9e1e9;text-align:left}h2{margin-top:35px}</style>'+body+'</html>'
def write_report(report):
 atomic(OUT/'claim_assessment.json',report);p=OUT/'claim_assessment.html';tmp=p.with_suffix('.html.tmp');tmp.write_text(render(report));tmp.replace(p)
def build():
 analysis=read(RUN/'analysis/confirmation.json');integrity,rows,readers,writers,fusion=audit(RUN,analysis)
 if not integrity['passed']:raise ValueError('Data integrity failed: '+json.dumps(integrity['errors'],ensure_ascii=False))
 users=analysis['per_user'];byid={r['request_id']:r for r in rows};chosen=read(RUN/'embeddings/competitive_freeze.json');values=[]
 for u in users:
  rid=u['request_id'];r=byid[rid];c=u['methods']['C']['fallback']['ndcg10'];bf=evaluate_ranking(r,fusion[rid]['BF_competitive'])['ndcg10'];bm=evaluate_ranking(r,fusion[rid]['BM_competitive'])['ndcg10'];dl=u['methods']['LM']['fallback']['ndcg10']-u['methods']['L0']['fallback']['ndcg10']
  values.append([bm-c,bf-c,dl-(bm-c)])
 tuned=paired_cluster_bootstrap(values,[u['component'] for u in users],[u['domain'] for u in users],['BM_competitive-C','BF_competitive-C','J_competitive'])
 for x in tuned.values():x['role']='additional_competitive_explanatory'
 effects={k:decision(v) for k,v in analysis['primary_cf_fallback']['effects'].items()};assessment=assess(effects,tuned,chosen['chosen_lambda']['M']);notes=[]
 if effects['I']['ci95'][0]<=0<=effects['I']['ci95'][1]:notes.append('I 的区间包含零，尚不能把使用方式差异归因于摘要处理本身；原文也可能产生类似模式。')
 else:notes.append('I 显示摘要相对原文的优势随使用方式改变；它仍同时混合压缩和表述变化，不是纯抽象机制证据。')
 if effects['LM-LD']['ci95'][0]>0 and effects['LM-L0']['ci95'][0]>0:notes.append('本人摘要同时优于错配摘要和无源输入，符合用户匹配信息提供增量的解释。')
 else:notes.append('真实/错配记忆不足以单独证明个人偏好迁移；错配可能只是造成损害，必须同时看无源基线。')
 domain_signs={d:np.sign(x['effects']['J']['estimate']).item() for d,x in analysis['by_domain'].items()}
 if len(set(domain_signs.values()))>1:notes.append('两个迁移方向的 J 点估计符号不同，不能写成跨域普遍成立；需突出分域不确定性。')
 sensitivity={}
 for name in ['strict_zero_sensitivity','common_valid_sensitivity','no_summary_fallback_sensitivity']:
  item=analysis[name];sensitivity[name]={'users':item.get('users'),'effects':item.get('effects',{})}
  for term in ['J','LM-L0','BM-C']:
   x=item.get('effects',{}).get(term)
   if x and np.sign(x['estimate'])!=np.sign(effects[term]['estimate']):notes.append(name+' 中 '+term+' 点估计改变方向，论点对输出有效性/摘要回退敏感。')
 if analysis['summary_fallback_users']:notes.append(str(analysis['summary_fallback_users'])+' 名确认用户受本人或 donor 摘要回退影响；主结果保留，另外报告无回退子集。')
 if integrity['source_target_same_item_users']:notes.append('有 '+str(integrity['source_target_same_item_users'])+' 名用户的源事实含目标商品本身；需要区分重复商品信息与跨商品偏好迁移，不做事后删样本。')
 notes.append('服务响应中的实际 token 与客户端账本已核对；尚未独立核对服务端全局物理日志。摘要格式合格不等于事实忠实性已验证。')
 notes.append('所有分解、调优融合、分域和有效子集区间用于解释；不取代唯一主比较 J，也不通过筛选子集挑选有利结果。')
 diagnostics={'restored_cf_hits_after_l0_lost':0,'new_hits_beyond_cf_and_l0':0,'lost_l0_hits_with_memory':0}
 for u in users:
  c=u['methods']['C']['fallback']['hr10'];l0=u['methods']['L0']['fallback']['hr10'];lm=u['methods']['LM']['fallback']['hr10']
  diagnostics['restored_cf_hits_after_l0_lost']+=int(c==1 and l0==0 and lm==1);diagnostics['new_hits_beyond_cf_and_l0']+=int(c==0 and l0==0 and lm==1);diagnostics['lost_l0_hits_with_memory']+=int(l0==1 and lm==0)
 cost=analysis['cost'];by=cost['by_condition'];nt=lambda m:by[m]['prompt_tokens']+by[m]['completion_tokens']
 scenario={str(k):{'LM_reader_plus_amortized_writer_tokens_per_user':(nt('LM')+nt('M')/k)/840,'LF_reader_tokens_per_user':nt('LF')/840,'hypothetical_reuse_count':k} for k in [1,5,20]}
 return {'state':'complete','updated_utc':now(),'analysis_phase':'confirmation','users':840,'assessment':assessment,'integrity':integrity,'effects':effects,'method_means':analysis['primary_cf_fallback']['methods'],'competitive':{'dev_chosen_lambda':chosen['chosen_lambda'],'effects':tuned,'zero_weight_is_structural_identity_not_memory_test':chosen['chosen_lambda']['M']==0},'interpretation_notes':notes,'by_domain':analysis['by_domain'],'sensitivity':sensitivity,'invalid_counts':analysis['invalid_counts'],'source_summary_fallback_users':analysis['summary_fallback_users'],'llm_hit_attribution':diagnostics,'fusion_top10_changed_users':analysis['fusion_top10_changed_users'],'cost':cost,'hypothetical_token_amortization':scenario,'precision':read(RUN/'CONFIRMATION_FREEZE.json'),'natural_retrieval_coverage':analysis['natural_cf_top50_target_coverage'],'provenance':{'confirmation_analysis_sha256':sha(RUN/'analysis/confirmation.json'),'report_source_sha256':sha(__file__),'assessment_frozen_before_confirmation':read(OUT/'assessment_plan.json')}}
def main():
 p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  test={k:{'estimate':-.02,'ci95':[-.03,-.01]} for k in ['J','LM-L0','LM-C','BM-C']};test['J']={'estimate':.02,'ci95':[.01,.03]}
  value=assess(test,{'BM_competitive-C':{'estimate':0,'ci95':[0,0]}},0)
  assert '不支持' in value['verdict']
  assert not decision({'estimate':0,'ci95':[-.02,.03]})['meaningful_positive_gain_excluded']
  assert decision({'estimate':0,'ci95':[-.005,.005]})['interval_within_plusminus_margin']
  print('CLAIM_RULE_TESTS_PASS');return
 OUT.mkdir(parents=True,exist_ok=True)
 import fcntl
 with (OUT/'assessment.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if not (OUT/'assessment_plan.json').exists():
   atomic(OUT/'assessment_plan.json',{'created_utc':now(),'report_source_sha256':sha(__file__),'confirmation_results_observed':False,'primary':'J','meaningful_delta':.01,'rule':'J direction plus separate reader increment, net CF contrast, fixed and development-selected fusion; no direction-based exclusions or changes','additional_competitive_intervals':'explanatory only, no new confirmatory endpoints','expected_users':840})
  while True:
   state=read(RUN/'STATUS.json')
   if state['stage']=='complete':
    write_report(build());print('CLAIM_ASSESSMENT_COMPLETE',str(OUT/'claim_assessment.html'),flush=True);return
   if state['stage']=='halted_technical_error':
    write_report({'state':'experiment_halted','updated_utc':now(),'message':'实验因技术问题停止，不能用不完整结果判断论点。'+state.get('error','')});return
   write_report({'state':'waiting','updated_utc':now(),'message':'实验尚未完成；当前阶段：'+state['stage']+'。本报告会在全部确认结果通过审计后生成，不根据结果方向调整实验。'})
   if not a.wait:return
   time.sleep(30)
if __name__=='__main__':
 try:main()
 except Exception as e:
  write_report({'state':'assessment_failed','updated_utc':now(),'message':'论点分析未通过检查：'+type(e).__name__+': '+str(e)});raise
