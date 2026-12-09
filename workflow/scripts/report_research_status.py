#!/usr/bin/env python3
"""Assemble measured mechanism results and bounded paper claims."""
import csv,html,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from report_attribution import html_table

def main():
 out=ROOT/'reports/mechanism_v2';run=ROOT/'runs/mechanism_v2'
 e3=list(csv.DictReader((out/'e3/summary.csv').open()))
 for r in e3:
  for k in ['ndcg_at_10','recall_at_10','input_tokens','output_tokens','end_to_end_query_llm_tokens']:r[k]=float(r[k])
 interface=json.loads((run/'backend_interface/analysis.json').read_text())
 body='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Revised research scope</title><style>body{max-width:1180px;margin:40px auto;padding:0 24px;font:16px/1.65 system-ui;color:#182b35}.notice{background:#edf4f5;padding:18px;border-left:4px solid #087e8b}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:right;white-space:nowrap}img{max-width:100%}a{color:#087e8b}pre{white-space:pre-wrap;background:#f4f5f6;padding:15px}</style>
<h1>论文主张：实验裁决与范围调整</h1><div class="notice"><b>原先的普遍优势主张尚无足够证据。</b>不能宣称文字与行为记忆稳定互补、摘要丢失有用信息、Agent在同预算下提高推荐质量，或冷用户优势成立。当前适合受控归因pilot；独立创新性还需要新用户和公平融合对照支持。</div>
<h2>本轮实际完成</h2><p>原64位真实用户上新增七种证据条件和两个reader：896条E3结果，重复prompt复用缓存，实际852次生成，另有64次摘要生成。严格时间训练SASRec并对全部782开发目标评分；固定工具接口另完成384条LLM结果。后续顺序/错误记忆实验单列，属于看到初步结果后的探索性检查。没有合成质量结果。</p>
<p>使用现有GPU pod，没有新建/删除pod。3B/7B为Qwen2.5 BF16和同一合法排名协议。训练仅使用2014-02-01前的其他用户行为，个人状态只使用预测前缀；SASRec内部时间验证选9epochs后重训。48,501个严格时间窗口排除同时间组内人为先后。后端独立验证39,247项、接口14,996项、E3证据12,277项通过；报告另外复算逐调用token/排名。</p>
<h2>1. 摘要写入损失未获支持</h2><p>固定原CF20候选、顺序、分数、别名，仅改变证据。比较近期/检索片段、同事实句子改写、同事实生成摘要、冻结匹配的错用户片段。“完整事件”沿用已截断的item_text，而非完整原始元数据。64/128是payload上限，非相同总预算，事件集合也不保证严格嵌套。</p>'''
 keep=['cf_minmax_none','cf_minmax_correct','retrieved_facts128','retrieved_summary128','wrong_retrieved_facts128']
 body+=html_table([r for r in e3 if r['history_group']=='all' and r['method'] in keep],[(k,k) for k in ['reader','method','ndcg_at_10','recall_at_10','input_tokens','output_tokens','end_to_end_query_llm_tokens']])
 body+='''<p>facts相对无文字记忆：3B ΔNDCG −.0165，95%区间[−.0718,.0353]；7B +.0010，[−.0297,.0295]。同facts生成摘要相对facts，两reader点估计+.0174/+.0168，区间均跨0。原摘要差不能直接解释成抽象损失；短历史组也没有稳定增益。</p><img src="e3/figures/memory_effects.png" alt="Memory effects"><p><a href="e3/results.html">全部条件与分层</a> · <a href="e3/contrasts.json">全部比较</a> · <a href="covariates/e3_sensitivity.html">评分/负反馈敏感性</a></p>
<h2>2. 正确优于错误不等于优于没有文字记忆</h2><p>7B correct−wrong为+.0386，未校正95%区间[.0133,.0703]，九比较Holm p=.0589；可分解为correct−none的+.0010与none−wrong的+.0376。两类facts平均均约100tokens，donor历史全部早于接收者预测时间，未出现留出目标。错误记忆干扰是线索，不能替代正确个人信息的增量证据；3B未稳定复现。</p>
<h2>3. 工具质量与融合是必要解释</h2><p>613个原开发请求上，SASRec sampled NDCG .4186 vs旧SVD .2583，配对差+.1603，[.1299,.1925]。full-catalog NDCG .01625 vs .00427仍很低，SASRec全库Coverage@20仅.0620。64子样本不保证同样改善。强制注入目标的sampled pool不能代表真实检索质量。</p>
<p>只把原CF20分数替换成SASRec，保留旧CF展示顺序：7B无文字记忆.3622，加摘要.3089，加facts .3411；同CF20内SASRec直接排序.2983。LLM同时看到两套排序信号，可能存在融合，因此补固定等权分数、等权排名、RRF(k=60)，未用测试结果调参。</p>'''
 body+=html_table(interface['direct_summary']+interface['summary'],[(k,k) for k in ['reader','method','memory','ndcg_at_10','recall_at_10','input_tokens','output_tokens']])
 body+='''<p>固定RRF NDCG .3378、Recall .4844、零LLM tokens。7B相对RRF差+.0244，95%区间[−.0186,.0673]；Recall差+.0156，[−.0313,.0625]。不能声称LLM稳定胜过融合，也不能将未显著差异解释成等效/非劣。</p><p><a href="../../runs/mechanism_v2/backend/summary.json">后端完整结果</a> · <a href="../../runs/mechanism_v2/backend_interface/analysis.json">接口统计</a> · <a href="../../runs/mechanism_v2/backend_interface/fusion_diagnostic.json">全部融合对照</a></p>'''
 body+='''<h2>4. 替代解释与完整成本</h2><p>仅1/64用户有1条OOV历史，工具覆盖约99.8%，当前无法支持“文字补齐工具不可见行为”的机制。留出目标48个≥4星、16个≤3星，预测下一评论不等于预测满意交互。限制正反馈目标后，原摘要和检索facts相对无文字记忆仍没有可靠增益；这两个对照的目标评分组交互区间也均跨0。这是使用事后目标标签的敏感性检查，不能据此重选样本、记忆或路由。其他格式对照的个别事后区间不跨0，但未在两reader一致复现，不能据此挑选新主张。原CF使用rating/5，低星也是正系数、没有显式dislike符号；这不意味着每个候选的内积贡献均为正。该建模局限尚不是新机制结论。</p>
<p>候选相关摘要属于查询时证据压缩：reader 1030.58tokens低于facts 1096.86，但writer另需180.22，合计1210.80，比facts高约10.4%。不能默认跨查询摊销；旧全历史摘要的持久构建/更新成本另行保留。未测持续更新工作负载，也未证明等总预算优势。</p>
<h2>建议的英文论文范围</h2><p><b>Working title:</b> Beyond Personal Memory: Auditing Tool Signals and LLM Reranking</p>
<p><b>Question:</b> After a recommendation tool exposes its scores and ranking, what evidence remains for a language model to use: personal history, candidate semantics, or a second ranking signal?</p>
<p><b>Provisional abstract.</b> Personal recommendation agents can access interaction histories through textual memories or recommendation tools. We study whether the apparent benefit of a language-model reranker can be attributed to personal memory once candidate membership and tool outputs are controlled. Using two Amazon domains, strict temporal prefixes, and two local readers, we separate evidence selection, factual serialization, summarization, memory identity, score provenance, and presentation order. In a repeatedly inspected 64-user development cohort, factual memories and summaries do not establish consistent gains over tool outputs alone. A larger reader improves after changing score provenance, but its advantage over simple two-ranker fusion remains uncertain. Query-conditioned summarization also increases total token cost when its writing stage is counted. These results motivate a controlled evaluation protocol and bounded hypotheses, rather than a general efficiency or personalization claim. Independent-user confirmation and realistic catalog retrieval remain necessary.</p>
<p>4–6页建议：问题/归因陷阱1页，时间切分与固定候选协议1页，记忆与工具实验1.5–2页，成本/有效性/限制0.5–1页。旧paper文件保留为早期版本，未冒称已吸收本轮结果。</p>
<h2>创新审查与停止条件</h2><p><a href="https://arxiv.org/html/2611.05319">HARP</a>已有profile检索/重排位置和预算竞争；<a href="https://arxiv.org/html/2609.27183">Production Streaming Profiling</a>已有文字/数值profile及用户群分析；<a href="https://arxiv.org/html/2607.03162">APeB</a>已有正确/错用户/无历史对照；<a href="https://aclanthology.org/2026.acl-long.656/">RecPO</a>已有评分强度及负反馈。因此上述单项不能作为原创贡献。固定数值工具通路后识别残余证据及融合混淆，是待确认的组合性贡献，不能保证新颖性。</p>
<p>下一步先冻结少量核心比较并用未观察用户：最强固定/验证集选择的非LLM融合；同信息LLM重排+正确/错误facts；顺序与分数来源正交控制。预先规定多个donor检验身份稳健性。若LLM仍不稳定胜过融合，正确文字仍不超过无文字，就停止扩摘要技巧网格，定位受控复现/负结果审计；或转向有真实当前语言约束的数据重新立题。不能从当前64人的最佳点估计选择新主张。</p>
<p>全部782目标均已用于开发，旧val/test不能改名确认集。同平台两领域应按跨域报告；本轮记忆机制主要采用目标领域历史，尚无跨域优势。全时期5-core筛选、无时间版本元数据、抽样候选、单次贪心生成和小模型规模均限制外推。</p>
<h2>复跑与审计入口</h2><pre># Rebuild reports from completed measurements
python scripts/report_mechanism.py
python scripts/report_research_status.py

# NEW E3 measurements, one existing GPU, fresh output directory
TASK_PYTHON=/home/user/.conda/envs/bias/bin/python TASK_DEVICE=cuda:0 \\
  bash scripts/reproduce_mechanism.sh runs/mechanism_replay reports/mechanism_replay
</pre><p><a href="../../scripts/reproduce_mechanism.sh">完整E3复跑脚本</a>。后端与接口脚本/配置保留在scripts与runs/mechanism_v2。SASRec原shell wrapper在Python完成后出现尾部读取异常，exit_status=127保留；独立checkpoint重载验证通过、verification_exit_status=0，见execution_note.json。</p>
<p><a href="e3/audit.json">E3运行审计</a> · <a href="covariates/e3_evidence_verification.json">证据重算</a> · <a href="claim_audit.json">文献与主张审查</a> · <a href="covariates/results.html">数据规律审计</a></p>'''
 if (out/'backend_followup/results.html').exists():
  follow=json.loads((out/'backend_followup/summary.json').read_text())
  body+='<h2>后续实验：展示顺序携带了第二套工具信号</h2><p>追加384条结果、384次实际生成全部完成。本轮共1664条新reader结果（1620次实际reader生成），另64次writer生成。顺序对照由首轮结果启发，仍为探索性。</p>'
  body+=html_table([r for r in follow if r['method'] in ['cf_sasrec_minmax_none','random_sasrec_minmax_none','sasrec_sasrec_minmax_none']],[(k,k) for k in ['reader','method','ndcg_at_10','recall_at_10','input_tokens','output_tokens']])
  body+='<p>7B自身SAS顺序减旧CF顺序ΔNDCG −.0641，95%区间[−.1106,−.0217]，六比较Holm p=.0315；随机减旧CF顺序−.1402，[−.2153,−.0653]，Holm p=.0024。3B没有稳定复现。7B自身SAS顺序.2981与SAS直接排序.2983仅是aggregate NDCG接近，不意味着逐请求复制。文字记忆未参与这一改善。</p><p>在本批固定候选/提示下，旧CF展示顺序影响7B收益。这支持“额外工具顺序信号混入Agent增益”的候选解释，不证明模型内部进行有益融合；位置偏差和候选语义仍可能贡献。随机/自身顺序仍保留CF候选筛选先验。便宜RRF很接近，尚无LLM独特收益证据。</p><p>更值得聚焦的scope：<b>个人推荐Agent的收益在控制工具顺序、分数来源和非LLM融合之后能否保留？</b>下一轮独立确认应优先检验这些因素，而不是扩摘要技巧。错facts后续也未建立正确facts超过无文字的收益。</p><p><a href="backend_followup/results.html">全部顺序/身份比较</a> · <a href="backend_followup/audit.json">逐prompt/token/grammar审计</a></p>'
 if (out/'provenance_cross/results.html').exists():
  grid=json.loads((out/'provenance_cross/summary.json').read_text())
  body+='<h2>完整来源交叉：最后的主张裁决</h2><p>补齐反向组合后，本轮总计1792条新reader结果，1748次实际reader生成，64次writer生成。四格均无个人文字，候选仍由A=SVD筛选，B=SASRec，每请求实际input/output tokens完全一致。</p>'
  body+=html_table(grid,[(k,k) for k in ['reader','order_source','score_source','ndcg_at_10','recall_at_10','input_tokens','output_tokens']])
  body+='<p>7B只有A顺序/B分数这一特定组合明显较高；反向B顺序/A分数为.2782。交叉来源减同来源的平均差+.0358，95%区间[−.0065,.0799]，Holm p=.3207；3B为−.0110，[−.0539,.0332]。因此不能概括“混合来源普遍更好”，也未建立普遍互补机制。已观测到的特定顺序干预效应保留，但不等于完整因子交互已成立。</p><p><a href="provenance_cross/results.html">四格、全部效应和审计</a>。该发现适合更窄的待验证问题：替换后端时，保留旧排序会不会混淆Agent收益的归因？现阶段尚不足以宣称已有稳健、充分独立的新方法论点。</p>'
  body+='<p>进一步原文核验：<a href="https://arxiv.org/html/2506.14086">InsertRank §5.2</a>已交叉分数与顺序；<a href="https://arxiv.org/html/2609.27953">The Recall Ceiling §4/6.5</a>已明确顺序携带CF先验，并研究分数注入和RRF。精确双后端来源交叉在所读部分未定位到，不代表首次。<a href="claim_backend_review.json">新增文献裁决</a>。</p><p><b>收窄后的候选题目：</b>Whose Ranking Does the Agent Follow? Auditing Order and Scores in Tool-Augmented Recommendation。下一轮应只在未观察用户上确认固定来源对比和公平融合，先停止扩展摘要技巧。若不复现，应坦诚定位为复现/负结果报告。</p>'
  body+='<p>新后端复跑：<code>TASK_PYTHON=python TASK_DEVICE=cuda:0 bash scripts/reproduce_backend_mechanism.sh runs/backend_mechanism_replay</code>；<a href="../../scripts/reproduce_backend_mechanism.sh">单GPU脚本</a>。已有全部结果的报告重建：<code>python scripts/report_backend_followup.py</code>、<code>python scripts/report_provenance_cross.py</code>。完整原始CLI和冻结输入路径保存在各run config/manifest中。</p>'
  body=body.replace('本轮共1664条新reader结果','前三批共1664条新reader结果')
 (out/'research_status.html').write_text(body+'</html>')
 print(str(out/'research_status.html'))
if __name__=='__main__':main()
