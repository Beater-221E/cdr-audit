#!/usr/bin/env python3
"""Assemble exploratory mechanism diagnostics without fitting or model calls."""
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/agent4rec-v9-matplotlib')
import csv, hashlib, html, importlib.util, json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/coverage_mechanism_v9'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(headers,rows):
 return '<table><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'
def main():
 if importlib.util.find_spec('matplotlib') is None:
  p=ROOT.parent/'.conda/envs/torch/bin/python'
  if not p.exists() or p.resolve()==Path(sys.executable).resolve():raise RuntimeError('Use existing matplotlib environment')
  raise SystemExit(subprocess.run([str(p),'-B',str(Path(__file__).resolve())],check=False).returncode)
 paths={name:OUT/path for name,path in [('geometry','geometry/results.json'),('gradients','gradients/results.json'),('reader','reader_uptake/results.json'),('literature','literature.json'),('gradient_scale','gradients_review/results.json'),('geometry_sensitivity','geometry/numerical_sensitivity_1e12/results.json')]}
 g,u,r,l=(read(paths[x]) for x in ['geometry','gradients','reader','literature'])
 assert g['confirmation_users']==2000 and u['evaluation']['users']==563 and r['checks']['users']==2000
 assert g['verification']['frozen_scores_states_rankings_display_all_passed']
 assert not u['label_access'] and u['cost']['LLM_calls']==r['new_model_calls']==g['model_calls']==0
 original={ROOT/'reports/evidence_coverage_v7/local_qwen7b_v1_epoch2/results.json':'6e6b4827fd4aded977ba1dbc431b361dcc30440a489d6bc2d2e5b6bf238c4020',ROOT/'runs/evidence_complement_v8/local_qwen7b_v1/report/results.json':'c284545f50f4feffd2be582a676ef794713d46872287c1f527e75c570dc230aa'}
 for p,h in original.items():assert sha(p)==h
 p1=[a for a in g['associations'] if a['scope']=='all_confirmation' and a['outcome']=='P1']
 assert len(p1)==10
 p2=[a for a in g['associations'] if a['scope']=='all_confirmation' and a['outcome']=='P2']
 selected=[x for x in r['summaries'] if x['domain']=='ALL' and x['population']=='common_valid']
 summary=dict(status='completed_posthoc_mechanism_diagnostics',created_utc=datetime.now(timezone.utc).isoformat(),new_LLM_calls=0,
  provenance={k:dict(path=str(p),sha256=sha(p)) for k,p in paths.items()},script_sha256=sha(Path(__file__)),
  frozen_main_results_unchanged=True,geometry_users=2000,gradient_users=563,
  interpretation='State membership, ranking influence and reader response are distinct. Current diagnostics do not establish coverage-dependent textual benefit.',
  p1_geometry_associations=p1,p2_geometry_associations=p2,reader_common_valid=selected,
  main_geometry=g['geometry_summary'],ranking_invariance=g['ranking_invariance'],score_visibility=r['visibility'],
  gradient_methods=u['evaluation']['methods'],gradient_selection=u['selection'],
  gradient_scale_audit=read(paths['gradient_scale']),geometry_sensitivity=read(paths['geometry_sensitivity']),
  boundaries=['All v9 analyses are exploratory and use previously evaluated cohorts.',
   'Geometric orthogonality and reconstruction error do not quantify semantic or task-relevant information.',
   'State and score recovery are not recommendation accuracy. No future labels were used by the gradient or reader-response diagnostics.',
   'BPR/ridge update a hypothetical user state with frozen item vectors; original v7/v8 inference had no parameter gradient updates.',
   'The arbitrary small optimizer grid and norm-matched historical oracle controls do not establish a competitive trained recommender.',
   'Reader response is output sensitivity, not proof of comprehension or a causal mediation estimate.'])
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
 # Scientific figure: observed output changes and all ten geometric association tests.
 import numpy as np
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 rows=list(csv.DictReader((OUT/'reader_uptake/per_user.csv').open()))
 fig,axes=plt.subplots(1,2,figsize=(13,5.4),gridspec_kw={'width_ratios':[1,1.35]})
 for method,label,color in [('direct_cf','Direct CF','#2463a5'),('reader_none','Reader, no text','#ab6c0b'),('reader_facts','Reader + same facts','#218866')]:
  vals=[int(x['overlap']) for x in rows if x['method']==method]
  axes[0].hist(vals,bins=np.arange(-.5,11,.999999999),histtype='step',linewidth=2,density=True,label=label,color=color)
 axes[0].set(xlabel='Full vs. masked top-10 overlap (out of 10)',ylabel='Fraction of users',xticks=[0,2,4,6,8,10],title='Output sensitivity, not relevance (n=2,000)')
 axes[0].legend(fontsize=9);axes[0].grid(alpha=.15)
 labels=['ID projection energy','State contribution / retained state','State orthogonal fraction','Retained-span residual','Nonnegative-span residual','Candidate shift / retained scores','Candidate orthogonal fraction','Orthogonal shift / retained scores','Candidate parallel coefficient','Direct top-10 overlap']
 yy=np.arange(len(p1));means=np.array([a['spearman'] for a in p1]);ci=np.array([a['ci95'] for a in p1])
 axes[1].errorbar(means,yy,xerr=[means-ci[:,0],ci[:,1]-means],fmt='o',color='#533e80',capsize=3)
 axes[1].axvline(0,color='gray',linestyle='--');axes[1].set_yticks(yy,labels,fontsize=9);axes[1].invert_yaxis()
 axes[1].set(xlabel='Spearman correlation with coverage interaction P1',title='Exploratory 95% intervals; no multiple-test adjustment')
 axes[1].grid(axis='x',alpha=.15)
 fig.tight_layout();fig.savefig(OUT/'mechanism_diagnostics.png',dpi=180);fig.savefig(OUT/'mechanism_diagnostics.pdf');plt.close(fig)
 geomrows=[['删除行为中不能由剩余历史向量线性重构的能量比例（中位数）',f"{g['geometry_summary']['retained_span_residual_energy_fraction']['median']:.1%}",'说明几何方向有差异，不等于语义信息缺失'],['直接 CF 的 top-10 集合完全不变',f"{g['ranking_invariance']['top10_set_unchanged']}/2000 = {g['ranking_invariance']['top10_set_unchanged']/2000:.2%}",'状态改变不必改变选出的候选'],['直接 CF 的有序 top-10 完全不变',f"{g['ranking_invariance']['ordered_top10_unchanged']}/2000",'集合不变也可能内部重排'],['显示分数完全相同',f"{r['visibility']['all_scores_unchanged']}/2000",'仅两例贡献近零；其余变化进入了文本接口'],['几何特征对 P1 的相关范围',f"{min(a['spearman'] for a in p1):.4f} 到 {max(a['spearman'] for a in p1):.4f}",'全部十项原始95%区间跨零']]
 readerrows=[]
 for s in selected:
  f=s['fields'];cc=s['changed_counts'];cv=f['cosine'].get('mean')
  readerrows.append([s['method'],s['n'],f"{f['overlap']['mean']:.3f}",f"{cv:.3f}" if cv is not None else 'NA',f"{cc['negative']}/{cc['n']} ({cc['negative']/cc['n']:.1%})"])
 gradrows=[]
 for method in ['partial','exact_restore','mean_encoder_gradient_step','bpr_1','bpr_1_norm_matched','bpr_5_norm_matched','ridge_norm_matched','random_norm_matched']:
  d=u['evaluation']['methods'][method]
  gradrows.append([method,f"{d['full_tool_top10_overlap']['mean']*10:.3f}/10",f"{d['latent_restoration']['median']:.3f}",f"{d['score_restoration']['median']:.3f}",f"{d['score_restoration']['mean']:.3f}"])
 doc='<!doctype html><html lang="zh"><meta charset="utf-8"><title>覆盖缺口机制 v9</title><style>body{max-width:1100px;margin:40px auto;padding:0 18px;font:16px/1.65 system-ui;color:#182636}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #d2dbe4;text-align:left}pre{white-space:pre-wrap;background:#f0f4f8;padding:16px}img{width:100%}a{color:#155a93}.note{background:#f4f7fa;padding:16px}</style>'
 doc+='<h1>覆盖缺口机制：表征、工具得分与 Agent 响应</h1><p><b>判断：存在可测量的表征与决策差异，但本轮未证明这些差异解释了文字的额外推荐收益。</b>v9 是真实数据上的事后机制诊断，新增 LLM 调用为零；v7/v8 已完成的主检验和论文正文保持不变。</p>'
 doc+='<p>分析使用原 v7 的 96 个开发请求与 2,000 个确认请求，以及 v8 的 563 个保留请求。后者已经做过原实验，因此这里仍是探索性分析，不能称为新的盲测确认。两领域都是同一平台 Amazon，当前只使用目标领域历史与固定 50 候选池。</p>'
 doc+='<h2>1. 一个行为如何影响推荐</h2><pre>历史记录 x → 用户状态 u = Vᵀx → 候选得分 s = V_C u → 显示分数 → LLM 排序\n\n删除行为块 B 的贡献 b = (1/n) Σ_B (rating/5) v_item\nu_full = u_masked + b\ns_full − s_masked = V_C b\n候选 i 与 j 的分差变化 = (v_i − v_j)ᵀb</pre>'
 doc+='<p>这条链上有三个不同问题：行为是否参与状态计算；它是否改变当前候选的证据；读者是否采用这些证据。当前 CF 是冻结的 SVD32；预测时对历史物品向量求和，没有 CF、投影器或 LLM 参数更新。时间和来源被保存，但该打分公式不使用它们加权。</p>'
 doc+='<h2>2. 表征诊断的实际结果</h2>'+table(['观察','结果','可以说明什么'],geomrows)
 doc+='<p>删除贡献相对剩余状态的正交能量比例中位数为 82.1%，映射到候选中心化分数后对应比例为 27.2%。这两个比例使用不同空间的分母，不能相减当作“丢失的信息量”。SVD 物品矩阵的列近似正交，但物品 ID 投影能量也不能当作语义保留率。</p>'
 doc+='<p>P1 =（masked + facts − masked 无文字）−（full + facts − full 无文字）；它检验相同文字在删除对应行为后是否更有用。十项几何指标都未给出稳定的全体 P1 关联，控制领域和历史长度后也一样。P2 是 masked 中添加 facts 的收益：仅 top-10 重合度呈很弱的未校正相关（ρ = −0.0457），调整领域和历史长度后区间跨零。不能用多重探索中的这一项证明机制。另将贡献范数小于 1e−12 的两人从数值敏感性分析中排除后，十项 P1 相关的最大变化仅 0.000038；原全体主表保持不变。</p>'
 doc+='<h2>3. LLM 如何响应分数变化</h2><p>固定同一批候选与相同文字，比较 full/masked 输出。每个位置给 1/log2(rank+1) 的曝光权重；将曝光变化与中心化分数变化做余弦。直接排序的点积必然非负，是数学校验。负余弦表示曝光变化整体逆着工具分数变化，<b>不等于推荐质量下降</b>。</p>'+table(['方法','共同有效输出请求数','top-10 平均交集','改变输出的平均余弦','负余弦 / 方向可定义且输出改变'],readerrows)
 doc+='<p>观察到 LLM 的平均正方向响应，这与使用工具分数一致，但单次生成尚不能排除输出波动或数值阅读的影响。约三分之一有效的变化方向与工具相反。其 top-10 平均交集低于直接 CF，显示更大的输出变化，不能据此单独归因为证据整合。表中是条件描述，各文字组有效用户集合不同；完整 2,000 用户流水线结果另见子报告。单次生成仍不能分离推理波动、数值阅读和内容判断。</p>'
 doc+='<p>六位小数显示几乎不改变干预方向：1,998 个非零方向的 raw/display 余弦中位数接近 1，没有检测到非零方向被舍入完全抹去。因此这批数据不支持“主要是分数显示精度导致缺口”的解释。工具在此条件显示所有 50 个候选，不是 top-k 候选压缩实验。</p>'
 doc+='<img src="mechanism_diagnostics.png" alt="候选变化分布与覆盖交互的几何关联"><h2>4. 梯度更新诊断</h2><p>只更新用户状态，冻结物品向量。分别测试历史 B 上的一步/五步 BPR 和带近端项的 ridge 更新；每个正向历史物品取 20 个确定性同域负例，排除已观察历史，不读取未来标签或按测试候选选负例。负例可能是未来正例。96 个开发用户仅按历史贡献恢复误差选参；563 个用户做标签无关的几何评价。</p>'+table(['更新','与完整 CF 的 top-10 平均交集','状态恢复率中位数','分数恢复率中位数','分数恢复率均值'],gradrows)
 doc+='<p>恢复率定义为 1 − ||更新误差||² / ||被删除贡献||²；零表示不优于不更新，1 表示精确恢复。比例指标有 1/563 近零贡献未定义，top-10 统计保留全部用户。小分母造成重尾，故同时列中位数与均值，不能只选漂亮统计。norm-matched 使用已知历史贡献范数，是诊断控制。选参均在小网格边界，不能声称训练已优化充分；这些数值也不是 NDCG 或 Recall。</p>'
 doc+='<pre>可验证的代数解释：\nz_e = (rating_e/5) v_item(e)，L(u) = (1/2n) Σ_H ||u − z_e||²\n∇L(u_masked) = u_masked − u_full = −b\n一步 η=1：u_masked − ∇L(u_masked) = u_full</pre><p>此处 n 始终是完整历史长度，OOV 项的 z_e 设为零。该式只是原加权平均编码器的等价写法，不是发现了新的学习机制。BPR 的目标则是提高正例对负例的分差，因此其更新方向与“精确加回 b”不必相同。相同状态范数也不保证候选得分变化范数相同。</p><p>额外审计给出了具体解释：分数恢复率 = 2qc − q²，其中 q 是候选空间的更新与原贡献范数比，c 是两者余弦。范数匹配后的 58/562 人仍有 q &gt; 2；最差十人贡献了负恢复总量的 68.38%。分数恢复中位数 +0.673、58.90% 用户为正，不能把负均值解释为普遍失败。另一方面，历史 pair 的绝对 logit 中位数仅 1.07e−6；BPR 梯度几乎等于正例减负例的均值方向。BPR1、BPR5 与 ridge 方向余弦接近 1，因此它们不是三项独立的机制证据。详情见<a href="gradients_review/results.json">尺度与方向审计</a>。</p>'
 doc+='<h2>5. 创新性边界与下一步</h2><p><a href="https://arxiv.org/html/2608.16075v1">TRACER</a> 已定量研究推荐中的语义/协同梯度冲突与门控；<a href="https://arxiv.org/html/2608.26895v1">CoVeMem</a> 已训练投影器和 LoRA 来读取冻结协同记忆。我们不能把一般的对齐、梯度冲突或训练记忆接口作为新贡献。</p><p>更具体、仍待验证的方向是：<b>同一条历史记录经过状态和得分接口之后，还留下哪些可用于当前决策的证据？</b>本轮结果支持将“是否写入状态”与“是否被有效使用”分开测量，但没有确认文字价值由覆盖程度决定。</p>'
 doc+='<ol><li>先用完全相同提示重复生成建立响应噪声基线，并固定分数、文字和顺序的交叉干预，分离数值格式敏感性和实际证据利用。</li><li>冻结同一文字块，测试行为贡献强度 λ = 0 / 0.5 / 1 × 无文字 / 有文字六组。以同一用户的文字收益随 λ 的变化为主指标；保持工具校准、候选与读者不变，另加同强度非语义扰动控制。</li><li>先用开发数据训练小型条件预测 probe：CF 得分 vs CF 得分加语义残差；加入打乱语义和同维随机特征控制。只在它确实提供留出预测价值后，再做 reader 的擦除/恢复实验。线性残差不等于独有信息。</li><li>若目标变成训练更新机制，另建可微模型/适配器实验，记录同参数上的实际梯度、步长和更新前后损失。它是新系统的实验，不能倒推解释原 v7/v8。</li></ol>'
 doc+='<p>论文当前应保留“文字对该读者有帮助，但未证明专门填补行为覆盖缺口，也未超过直接工具/强融合基线”的主张。此轮机制分析适合作为探索性附录，不宜改写为已证实的因果结论。</p>'
 commands='cd '+str(ROOT)+'\nexport OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1\n'+ '\n'.join(str(ROOT.parent/'.conda/envs/bias/bin/python')+' -B scripts/'+s+'.py' for s in ['analyze_coverage_geometry_v9','analyze_coverage_geometry_v9_sensitivity','analyze_coverage_gradients_v9','review_coverage_gradients_v9','analyze_coverage_reader_uptake_v9','assemble_coverage_mechanism_v9'])
 doc+='<h2>复跑与完整输出</h2><pre>'+html.escape(commands)+'</pre><p><a href="geometry/index.html">几何与关联</a> · <a href="gradients/index.html">更新诊断</a> · <a href="reader_uptake/report.html">读者响应</a> · <a href="literature.html">八篇原始文献核查</a> · <a href="summary.json">汇总与来源哈希</a></p></html>'
 (OUT/'index.html').write_text(doc)
 (OUT/'reproduce.sh').write_text('#!/usr/bin/env bash\nset -euo pipefail\n'+commands+'\n')
 print(json.dumps(dict(status=summary['status'],report=str(OUT/'index.html'),figure=str(OUT/'mechanism_diagnostics.png'),all_ten_p1_ci_include_zero=all(a['ci95'][0]<=0<=a['ci95'][1] for a in p1)),indent=2))
if __name__=='__main__':main()
